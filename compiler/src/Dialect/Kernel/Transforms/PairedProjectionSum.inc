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
// A later reduction can have a complete ordinary FP32 accumulator on the
// left and two native MXM words on the right. Only the latter needs a view.
std::map<I,PageSumRegion> localSumRhs;
std::set<Key> stripedPageSumSources;
std::set<I> independentProjectionScales;

PageSumRegion pageSumRegion(const Tensor &operand,I pairIndex,bool opposite=false) const {
  const I word=s.target.memory().bytes_per_word;
  if(opposite && (pairIndex || operand.shape!=V{word,2*word}))
    throw GraphPairedSumRetry("opposite local sum requires exactly one word pair");
  const auto element=[&](I index) {
    // Prove physical E/W order by visiting the logical high word first.
    if(opposite)index=((index/word)^1)*word+index%word;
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
    if (!consumer.pairedPageSum && !pageSumReads.count({user,0,0})) continue;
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

// A resident binary row chain can consume a whole pair without staging:
// E already owns the low word and W owns the high word. Later sums can
// invert their reader, so prove both region maps and the local parity.
bool localRowSum(I ni,bool rhsOnly=false) const {
  auto &node=planner.nodes.at(ni);
  const I word=s.target.memory().bytes_per_word;
  const bool opposite=rhsOnly && planner.alternateSumPages && node.pairedColumnReader==1;
  if (planner.pageSumPlacement==PageSumPlacement::Independent ||
      !node.projectionPageSum || node.pairedPageSum || node.pairedColumnReader!=(opposite?1:0) ||
      node.inputs.size()!=2 || node.outputs.size()!=1 || node.outputs[0].dtype!="f32" ||
      node.outputs[0].shape!=V{word,2*word} || node.inactiveSumSide>=0 ||
      residentRowChainPlanes(planner,node).empty()) return false;
  if (rhsOnly && specializedTilePort(ni,0)!="read_fp32_matrix") return false;
  std::set<Key> owners;
  for (auto [arg,operand]:llvm::enumerate(node.inputs)) {
    if (operand.external() || operand.dtype!="f32" || operand.shape!=node.outputs[0].shape ||
        operand.refs.empty()) return false;
    const auto r=operand.refs.front();
    const Key key{r.node,r.output};
    if (key.first<0 || key.first>=ni || !owners.insert(key).second ||
        retainsMxmAccumulator(key) || !fixedNativeDrain(key)) return false;
    const auto &writer=planner.nodes.at(key.first);
    if (rhsOnly && arg==0) {
      if (!writer.projectionPageSum || writer.pairedPageSum ||
          writer.pairedColumnReader!=(opposite?0:1) || (opposite && writer.replicateColumns) ||
          r.index || !operand.refs.isWholeProducer(r,operand.size()) ||
          writer.outputs.at(key.second).shape!=operand.shape ||
          text(writer.out.at(key.second),"kind")!="fp32_quad_planar" ||
          text(writer.out.at(key.second),"hemisphere")!="both") return false;
      continue;
    }
    if (writer.projectionPageFamily<0 || writer.outputs.at(key.second).dtype!="f32" ||
        text(writer.out.at(key.second),"kind")!="fp32_hemisphere_pair_planar" ||
        text(writer.out.at(key.second),"hemisphere")!="both" ||
        !llvm::isa<fc::tensor::ProjectionTaskOp>(writer.outputSlots.at(key.second).op)) return false;
    try { (void)pageSumRegion(operand,0,opposite); }
    catch (const GraphPairedSumRetry &) { return false; }
  }
  return true;
}

mlir::DictionaryAttr localRowSumView(I ni,I arg) {
  const auto &region=arg==1 && localSumRhs.count(ni) ?
      localSumRhs.at(ni) : pageSumReads.at({ni,arg,0});
  if (localSumRhs.count(ni) && field(cache.at(region.source),"bank_tile_rows"))
    throw GraphSramAllocationFailure("return to planning: local RHS needs an unstriped projection");
  auto home=pairedSumView(region);
  const auto ids=slices(home);
  if (home.get("planar_read") || home.get("native_read_home") ||
      std::adjacent_find(ids.begin(),ids.end(),[](I a,I b){return b!=a+1;})!=ids.end())
    throw GraphSramAllocationFailure("return to planning: local sum needs four consecutive FP32 planes");
  // Both local words begin at the same physical row on opposite sides.
  // A resolved local view addresses one bank. Even an explicit zero
  // stripe attribute denotes a striped ABI binding to CommandBinary.
  mlir::NamedAttrList unstriped(home);
  unstriped.erase("bank_tile_rows");
  return withPlanarRead(unstriped.getDictionary(&s.context),ReadPlan{region.rows,2,0,region.rows,1,0,0});
}

void bindLocalRowSum(I ni) {
  auto &node=planner.nodes.at(ni);
  const bool mixed=localSumRhs.count(ni);
  if (node.pairedPageSum || (!mixed && !pageSumReads.count({ni,0,0}))) return;
  if (!node.function->hasAttr("ftlpu.row_chain_planes") || node.in.size()!=2)
    throw GraphSramAllocationFailure("return to planning: missing split row chain at "+node.name);
  auto lhs=[&]() {
    if (!mixed) return localRowSumView(ni,0);
    const auto r=node.inputs[0].refs.front();
    const Key key{r.node,r.output};
    auto a=cache.at(key);
    if (a!=planner.nodes[key.first].out[key.second] || retainedOutputHomes.count(key) ||
        text(a,"kind")!="fp32_quad_planar" || text(a,"hemisphere")!="both" ||
        a.get("storage_shape") || a.get("storage_offset") || a.get("planar_read") ||
        a.get("native_read_home") || field(a,"bank_tile_rows") || field(a,"address_stride")!=1)
      throw GraphSramAllocationFailure("return to planning: local sum needs an intact FP32 accumulator");
    return a;
  };
  PairedSumInputs homes{lhs(),localRowSumView(ni,1)};
  if (overlap(homes[0],homes[1]))
    throw GraphSramAllocationFailure("return to planning: local sum operands share a MEM ICU at "+node.name);
  for (I i=0;i<2;++i) {
    node.in[i]=homes[i];
    for (auto &slot:node.inputSlots.at(i)) slot.set(homes[i]);
    node.stagedInputs[i]=true;
  }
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
