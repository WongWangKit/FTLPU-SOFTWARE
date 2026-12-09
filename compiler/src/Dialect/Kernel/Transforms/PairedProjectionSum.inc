// One issue of a mirrored VXM head adds two independent N words. Each
// operand is a native FP32 MXM (or VXM) hemisphere pair, in physical order.
// The caller accounts for the cross-hemisphere drain in the next W8 page.
using PairedSumInputs=std::array<mlir::DictionaryAttr,2>;
std::map<I,std::vector<PairedSumInputs>> pairedSumInputs;
mlir::Operation *lastSumIssue=nullptr;
I lastSumNode=-1, priorSumWorkEnd=0;

// A pair names two adjacent logical N words on the two local MEM heads.
// Keep producer coordinates in the Plan until planMemory has allocated it.
using PageSumRegion=fc::plan::PageSumRegion;
using PageSumPort = std::tuple<I,I,I>; // consumer, operand, column pair
std::map<PageSumPort,PageSumRegion> pageSumReads;
std::set<Key> stripedPageSumSources;
std::set<I> independentProjectionScales;

PageSumRegion pageSumRegion(const Tensor &operand,I pairIndex) const {
  const I word=s.target.memory().bytes_per_word;
  const auto element=[&](I index) {
    const auto r=operand.refs[index];
    return fc::plan::PageSumElement{{r.node,r.output},r.index};
  };
  const auto first=element(pairIndex*2*word);
  const auto &source=planner.nodes.at(first.source.first).outputs.at(first.source.second);
  if (source.dtype=="f32")
    if (auto region=fc::plan::planPageSumRegion(operand.shape,source.shape,word,pairIndex,first,element))
      return *region;
  throw GraphPairedSumRetry("partial sum crosses a producer or changes native FP32 word order");
}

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
        if (pageSumReads.at({user,arg,col/pair}).source!=producer) continue;
        const auto &peer=pageSumReads.at({user,1-arg,col/pair});
        auto found=cache.find(peer.source);
        if (found!=cache.end() && !llvm::is_contained(busy,found->second)) busy.push_back(found->second);
      }
    }
  }
}

mlir::DictionaryAttr pairedSumView(const PageSumRegion &region) {
  const I pair=2*s.target.memory().bytes_per_word;
  const auto &part=planner.nodes[region.source.first].outputs[region.source.second];
  auto p=cache.at(region.source);
  if (text(p,"kind")!="fp32_hemisphere_pair_planar" || text(p,"hemisphere")!="both" ||
      slices(p).size()!=4 || field(p,"address_stride")!=1 ||
      p.get("storage_shape") || p.get("storage_offset"))
    throw GraphPairedSumRetry("paired sum needs two native FP32 words");
  const I offset=(region.column/pair)*part.shape[0]+region.row;
  if (offset+region.rows>field(p,"instruction_count"))
    throw GraphPairedSumRetry("paired sum crosses a producer allocation");
  const I stripe=field(p,"bank_tile_rows");
  if (stripe && (stripe!=part.shape[0] || offset/stripe!=(offset+region.rows-1)/stripe))
    throw GraphPairedSumRetry("partial-sum view crosses a result bank stripe");
  // The MXM writes a whole same-side column group at base + group*M.
  // Resolve its bank once; downstream reads and port checks use just that bank.
  return s.change(p,J{{"base_row",field(p,"base_row")+offset},{"instruction_count",region.rows},
                      {"bank",field(p,"bank")^(stripe?(offset/stripe)%2:0)},{"bank_tile_rows",0}});
}

void planPairedProjectionSum(I ni) {
  auto &node=planner.nodes[ni];
  auto &pairs=pairedSumInputs[ni];
  std::vector<mlir::DictionaryAttr> busy;
  const auto &out=node.outputs.front();
  const I pair=2*s.target.memory().bytes_per_word, rows=out.shape[0];
  for (I col=0;col<node.inputs[0].shape[1];col+=pair) {
    PairedSumInputs inputs{pairedSumView(pageSumReads.at({ni,0,col/pair})),
                           pairedSumView(pageSumReads.at({ni,1,col/pair}))};
    if (overlap(inputs[0],inputs[1])) throw GraphPairedSumRetry("paired sum operands share a MEM ICU");
    pairs.push_back(inputs);
    busy.insert(busy.end(),inputs.begin(),inputs.end());
  }
  auto planes=slices(busy.front());
  planes.resize(out.bytes());
  auto prototype=s.placement(out.dtype=="bf16"?"fp16_hemisphere_pair_planar":"fp32_hemisphere_pair_planar",
                             planes,"both",field(busy.front(),"bank"),0,rows*(out.shape[1]/pair));
  for (I i=0;i<I(node.outputs.size());++i) {
    const Key key{ni,i};
    auto occupied=busy;
    if (auto it=consumersByValue.find(key);it!=consumersByValue.end())
      reservePairedSumPeers(key,it->second,occupied);
    node.out.push_back(allocate(key,node.outputs[i],"both",1,prototype,occupied));
  }
}

void emitPairedProjectionSum(I ni) {
  auto &node=planner.nodes[ni];
  const auto &pairs=pairedSumInputs.at(ni);
  const I rows=node.outputs.front().shape[0], total=I(pairs.size())*rows;
  I lead=0;
  for (const auto &p:pairs) for (auto h:p) for (I slice:slices(h)) lead=std::max(lead,slice/s.group);
  I start=s.cursor+lead+1;
  if(graphScheduleEnabled && graphScheduleBoundary.empty() && ni>lastPrefetchConsumer &&
     lastSumIssue && lastSumNode==ni-1 && node.activationWindow<0 &&
     planner.nodes[lastSumNode].activationWindow<0) {
    // Identical mirrored add chains accept a new row every cycle. The old
    // result may still be travelling to MEM when the new operands enter.
    const I candidate=integer(lastSumIssue,"cycle")+integer(lastSumIssue,"repeat_count");
    std::set<I> draining;
    for(auto home:planner.nodes[lastSumNode].out)
      for(I slice:slices(home))draining.insert(slice);
    const bool separate=llvm::all_of(pairs,[&](const PairedSumInputs &p){
      return llvm::all_of(p,[&](auto home){
        return llvm::none_of(slices(home),[&](I slice){return draining.count(slice);});
      });
    });
    if(separate && candidate-lead>=std::max({producerReady[ni],graphScheduleFloor,priorSumWorkEnd}))
      start=std::min(start,candidate);
  }
  priorSumWorkEnd=latestPhysicalIssueEnd;
  lastSumNode=ni;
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
  for (I col=0;col<8;++col) {
    s.vxm(start,col,col?"bypass":"add",col?"previous":"stream_f32",0,col?"immediate":"stream_f32",
          col?0:4,"local","local","west",col==7 && node.outputs[0].dtype=="bf16"?"bf16":"fp32",
          col==7?6:-1,total);
    if(!col)lastSumIssue=&s.function.front().back();
  }
  I offset=0;
  for (I i=0;i<I(node.out.size());++i) {
    const I count=rows*(node.outputs[i].shape[1]/(2*s.target.memory().bytes_per_word));
    for (I side=0;side<2;++side) {
      auto home=s.change(node.out[i],J{{"hemisphere",side?"west":"east"}});
      const I live=(offset+count==total && 1-side==node.inactiveSumSide)?count-rows:count;
      for (I byte=0;byte<node.outputs[i].bytes();++byte) {
        const I write=start+offset+9+slices(home)[byte]/s.group;
        if (live) s.mem(write,home,byte,"write",field(home,"base_row"),(1-side)*8+6+byte,{live,1,1},{1,0,0});
        s.cursor=std::max(s.cursor,write+count+s.target.throughput().tile_rows);
      }
    }
    offset+=count;
  }
  s.emit("timeline",J{{"name",node.name},{"start",start},{"end",s.cursor}});
  nodeRanges.push_back(J{{"node",ni},{"name",node.name},{"paired_fp32_sum",true},
                         {"output_dtype",node.outputs[0].dtype},{"add_cycles",total},{"column_pairs",I(pairs.size())},
                         {"nominal_start",start},{"nominal_end",s.cursor}});
}
