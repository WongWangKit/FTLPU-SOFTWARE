// One issue of a mirrored VXM head adds two independent N words. Each
// operand is a native FP32 MXM (or VXM) hemisphere pair, in physical order.
// The caller accounts for the cross-hemisphere drain in the next W8 page.
using PairedSumInputs=std::array<mlir::DictionaryAttr,2>;
std::map<I,std::vector<PairedSumInputs>> pairedSumInputs;

// Place the later page's writeback on queues that its binary VXM reader
// can issue together with the earlier page, even when the SRAM rows differ.
void reservePairedSumPeers(Key producer,llvm::ArrayRef<I> consumers,
                          std::vector<mlir::DictionaryAttr> &busy) {
  const I pair=2*s.target.memory().bytes_per_word;
  for (I user:consumers) {
    const auto &consumer=planner.nodes[user];
    if (!consumer.pairedPageSum) continue;
    for (I col=0;col<consumer.inputs[0].shape[1];col+=pair) {
      for (I arg=0;arg<2;++arg) {
        const auto ref=consumer.inputs[arg].refs[col];
        if (Key{ref.node,ref.output}!=producer) continue;
        const auto peer=consumer.inputs[1-arg].refs[col];
        auto found=cache.find({peer.node,peer.output});
        if (found!=cache.end() && !llvm::is_contained(busy,found->second)) busy.push_back(found->second);
      }
    }
  }
}

mlir::DictionaryAttr pairedSumView(const Tensor &v,I col) {
  const I rows=v.shape[0], width=v.shape[1], pair=2*s.target.memory().bytes_per_word;
  const auto first=v.refs[col];
  const auto &part=planner.nodes[first.node].outputs[first.output];
  auto p=cache.at({first.node,first.output});
  if (text(p,"kind")!="fp32_hemisphere_pair_planar" || text(p,"hemisphere")!="both" ||
      part.shape.size()!=2 || part.shape[1]%pair || first.index<0 ||
      first.index%part.shape[1]%pair || slices(p).size()!=4 || field(p,"address_stride")!=1 ||
      field(p,"bank_tile_rows") || p.get("storage_shape") || p.get("storage_offset"))
    throw GraphPairedSumRetry("paired sum needs two native FP32 words");
  const I row=first.index/part.shape[1], block=(first.index%part.shape[1])/pair;
  if (row+rows>part.shape[0] || block*part.shape[0]+row+rows>field(p,"instruction_count"))
    throw GraphPairedSumRetry("paired sum crosses a producer allocation");
  for (I r=0;r<rows;++r) for (I c=0;c<pair;++c) {
    const auto ref=v.refs[r*width+col+c];
    if (ref.node!=first.node || ref.output!=first.output || ref.index!=first.index+r*part.shape[1]+c)
      throw GraphPairedSumRetry("paired sum requires consecutive native token rows");
  }
  return s.change(p,J{{"base_row",field(p,"base_row")+block*part.shape[0]+row},{"instruction_count",rows}});
}

void planPairedProjectionSum(I ni) {
  auto &node=planner.nodes[ni];
  auto &pairs=pairedSumInputs[ni];
  std::vector<mlir::DictionaryAttr> busy;
  const auto &out=node.outputs.front();
  const I pair=2*s.target.memory().bytes_per_word, rows=out.shape[0];
  for (I col=0;col<node.inputs[0].shape[1];col+=pair) {
    PairedSumInputs inputs{pairedSumView(node.inputs[0],col),pairedSumView(node.inputs[1],col)};
    if (overlap(inputs[0],inputs[1])) throw GraphPairedSumRetry("paired sum operands share a MEM ICU");
    pairs.push_back(inputs);
    busy.insert(busy.end(),inputs.begin(),inputs.end());
  }
  auto prototype=s.placement("fp32_hemisphere_pair_planar",slices(busy.front()),"both",
                             field(busy.front(),"bank"),0,rows*(out.shape[1]/pair));
  for (I i=0;i<I(node.outputs.size());++i)
    node.out.push_back(allocate({ni,i},node.outputs[i],"both",1,prototype,busy));
}

void emitPairedProjectionSum(I ni) {
  auto &node=planner.nodes[ni];
  const auto &pairs=pairedSumInputs.at(ni);
  const I rows=node.outputs.front().shape[0], total=I(pairs.size())*rows;
  I lead=0;
  for (const auto &p:pairs) for (auto h:p) for (I slice:slices(h)) lead=std::max(lead,slice/s.group);
  const I start=s.cursor+lead+1;
  for (I group=0;group<I(pairs.size());++group) for (I side=0;side<2;++side) {
    for (I operand=0;operand<2;++operand) {
      // A shared VXM issue needs both physical heads to have valid bytes.
      // For an odd final N word, its unused head reads a prior live word.
      // The valid head performs the tail add; the unused result is discarded.
      const bool unused=group+1==I(pairs.size()) && side==node.inactiveSumSide;
      auto src=s.change(pairs[unused?0:group][operand],J{{"hemisphere",side?"west":"east"}});
      const auto planes=slices(src);
      for (I byte=0;byte<4;++byte)
        s.mem(start+group*rows-planes[byte]/s.group,src,byte,"read",field(src,"base_row"),
              s.target.streams().streams_per_direction+side*16+operand*4+byte,{rows,1,1},{1,0,0});
    }
  }
  for (I col=0;col<8;++col)
    s.vxm(start,col,col?"bypass":"add",col?"previous":"stream_f32",0,col?"immediate":"stream_f32",
          col?0:4,"local","local","west","fp32",col==7?6:-1,total);
  I offset=0;
  for (I i=0;i<I(node.out.size());++i) {
    const I count=rows*(node.outputs[i].shape[1]/(2*s.target.memory().bytes_per_word));
    for (I side=0;side<2;++side) {
      auto home=s.change(node.out[i],J{{"hemisphere",side?"west":"east"}});
      const I live=(offset+count==total && 1-side==node.inactiveSumSide)?count-rows:count;
      for (I byte=0;byte<4;++byte) {
        const I write=start+offset+9+slices(home)[byte]/s.group;
        if (live) s.mem(write,home,byte,"write",field(home,"base_row"),(1-side)*8+6+byte,{live,1,1},{1,0,0});
        s.cursor=std::max(s.cursor,write+count+s.target.throughput().tile_rows);
      }
    }
    offset+=count;
  }
  s.emit("timeline",J{{"name",node.name},{"start",start},{"end",s.cursor}});
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"paired_fp32_sum",true},
                         {"add_cycles",total},{"column_pairs",I(pairs.size())},{"nominal_start",start},{"nominal_end",s.cursor}});
}
