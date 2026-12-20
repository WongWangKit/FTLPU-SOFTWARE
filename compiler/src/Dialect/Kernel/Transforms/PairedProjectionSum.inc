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
  return checkedPageSumRegion(planner,operand,word,pairIndex,opposite);
}

// Place the later page's writeback on queues that its binary VXM reader
// can issue together with the earlier page, even when the SRAM rows differ.
void reservePairedSumPeers(Key producer,llvm::ArrayRef<I> consumers,
                          std::vector<mlir::DictionaryAttr> &busy) {
  const I pair=2*s.target.memory().bytes_per_word;
  for (I user:consumers) {
    const auto &consumer=planner.nodes[user];
    if (!consumer.pairedPageSum && !pageSumReads.count({user,0,0})) continue;
    // The peer's auxiliary queues are read by the very same add.
    excludeProjectionBands(user,busy);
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

// Keep the first quarter in the native result. Each additional home holds
// the same quarter of both consecutive column pairs, at offsets 0 and M/4.
// Only two complete private views of the same input port can consume
// this split result. The first add may take two such projections. Later
// adds have an already resident left operand and take one projection.
bool tryProjectionBands=false, usedProjectionBands=false;
bool tryFirstAddBands=false, usedFirstAddBands=false;
std::map<I,std::vector<mlir::DictionaryAttr>> projectedLeft, projectedRight;
void planProjectionBands(Key key,llvm::ArrayRef<I> users,
                         std::vector<mlir::DictionaryAttr> busy,mlir::DictionaryAttr &dest) {
  const I word=s.target.memory().bytes_per_word;
  if(!tryProjectionBands || !weightPingPong || word<=0 || word%4 ||
     word!=s.target.throughput().mxm_rows || key.second!=0 || users.size()!=2 ||
     users[0]<=key.first || users[0]>=users[1] || last.at(key)!=users[1] ||
     retainedOutputHomes.count(key) || !fixedNativeDrain(key) ||
     text(dest,"kind")!="fp32_hemisphere_pair_planar" || text(dest,"hemisphere")!="both" ||
     field(dest,"bank_tile_rows") || field(dest,"address_stride")!=1 ||
     field(dest,"instruction_count")!=2*word || dest.get("storage_shape") ||
     dest.get("storage_offset") || slices(dest).size()!=4)return;
  auto &n=planner.nodes.at(key.first);
  if(n.outputs.size()!=1 || n.outputs.front().shape!=V{word,4*word} ||
     n.outputs.front().dtype!="f32" || n.projectionPageFamily<0 || n.deviceTaskDrain ||
     n.projectionVectorMember || n.projectionConvGroup>=0 || n.activationWindow>=0 ||
     n.parallel>=0 || !n.function || n.function->hasAttr("ftlpu.imem_drain_after"))return;
  auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(n.outputSlots[0].op);
  if(!task || task.getKind()!="linear" || !task.getConfig().contains("acc_reduction") ||
     !task.getConfig().contains("paired_w8_stripes") || s.group<=0 ||
     !llvm::cast<mlir::RankedTensorType>(task.getWeight().getType()).getElementType().isInteger(8) ||
     !llvm::cast<mlir::RankedTensorType>(task.getInput().getType()).getElementType().isBF16() || retainsMxmAccumulator(key))return;
  auto config=task.getConfig();
  auto stripes=config.getAs<mlir::IntegerAttr>("resident_token_stripes");
  if(!config.contains("rhs_block_scales") || config.contains("linear_tiling") ||
     config.contains("yield_before_final_compute") || (stripes && stripes.getInt()!=1) ||
     !fc::target::NativeProjectionTiming::fits(s.target) ||
     n.in.size()<2 || text(n.in[1],"kind")!="w8a16_mxm_weight_striped")return;
  const bool firstAdd=!localSumRhs.count(users.front());
  if(firstAdd && !tryFirstAddBands)return;
  I operand=1;
  for(I j=0;j<2;++j) {
    const I user=users[j];
    auto &u=planner.nodes.at(user);
    if(!u.function || u.deviceTaskDrain || !u.projectionPageSum || u.parallel>=0 ||
       u.function->hasAttr("ftlpu.imem_drain_after") || u.inputs.size()!=2 ||
       u.inputs.front().refs.empty() || u.outputs.size()!=1 ||
       u.outputs[0].shape!=V{word,2*word} || u.outputs[0].dtype!="f32")return;
    auto prev=u.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
    const PageSumRegion *view=nullptr;
    if(firstAdd) {
      if(prev || localSumRhs.count(user) || u.pairedPageSum ||
         !u.function->hasAttr("ftlpu.row_chain_planes"))return;
      auto left=pageSumReads.find({user,0,0}), right=pageSumReads.find({user,1,0});
      if(left==pageSumReads.end() || right==pageSumReads.end() ||
         left->second.source==right->second.source)return;
      if(!j)operand=left->second.source==key?0:1;
      view=operand?&right->second:&left->second;
    } else {
      auto it=localSumRhs.find(user);
      if(it==localSumRhs.end() || !prev || prev.getInt()!=0 ||
         u.inputs.front().refs.front().node!=user-1)return;
      view=&it->second;
    }
    if(view->source!=key || view->row || view->rows!=word || view->column!=2*word*j)return;
  }
  for(I k=key.first+1;k<users.back();++k)
    if(planner.nodes[k].deviceTaskDrain)return;
  if(suppliedOutputBindings) {
    if(nextOutputBinding>=suppliedOutputBindings.size())return;
    auto next=llvm::dyn_cast<mlir::DictionaryAttr>(suppliedOutputBindings[nextOutputBinding]);
    if(!next || next.get("name")!=s.b.getStringAttr("graph."+std::to_string(key.first)+":-760"))return;
  }
  usedProjectionBands=true;
  if(firstAdd)usedFirstAddBands=true;
  auto &readers=operand?projectedRight:projectedLeft;
  busy.push_back(dest);
  Tensor tile;
  tile.dtype="f32";
  tile.shape={word/2,word};
  llvm::SmallVector<mlir::Attribute> bands;
  for(I k=0;k<3;++k) {
    Key aux{key.first,-760-k};
    last[aux]=users.back();
    consumersByValue[aux]={users[0],users[1]};
    auto p=allocate(aux,tile,"both",1,{},busy);
    bands.push_back(p);
    busy.push_back(p);
    for(I j=0;j<2;++j)
      readers[users[j]].push_back(s.change(p,J{{"base_row",field(p,"base_row")+j*(word/4)},
                                                    {"instruction_count",word/4}}));
  }
  mlir::NamedAttrList result(dest);
  result.set("projection_row_bands",s.b.getArrayAttr(bands));
  dest=result.getDictionary(&s.context);
  cache[key]=live[key]=dest;
}

void excludeProjectionBands(I user,std::vector<mlir::DictionaryAttr> &busy) const {
  if(auto it=projectedLeft.find(user);it!=projectedLeft.end())
    busy.insert(busy.end(),it->second.begin(),it->second.end());
  if(auto it=projectedRight.find(user);it!=projectedRight.end())
    busy.insert(busy.end(),it->second.begin(),it->second.end());
}
