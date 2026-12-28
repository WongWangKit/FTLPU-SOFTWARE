PageSumRegion pageSumRegion(const Tensor &operand,I pairIndex,bool opposite=false) const {
  const I word=s.target.memory().bytes_per_word;
  return checkedPageSumRegion(planner,operand,word,pairIndex,opposite);
}

// Width is a MEM word, while the row domain is the active ACC sweep.
I pageSumRows() const {
  const I word=s.target.memory().bytes_per_word;
  return planner.columnPipeline && planner.independentHalfScales &&
         fc::target::NativeProjectionTiming::supportsLongSweep(s.target,planner.columnRows())
      ? planner.columnRows() : word;
}

// A four-way add whose only reader keeps the scratch bands consumes
// and emits h0 at offsets 0 and M, each for M/4 rows. Preserve both
// offsets and reserve the intervening gap, but leave the unused final
// three quarters available to the next add. An assembled result still
// owns the full 2*M rows.
void sizeRetainedPageSum(Key key,llvm::ArrayRef<I> consumers,mlir::DictionaryAttr &home) {
  const I i=key.first, rows=pageSumRows();
  if(!planner.directColumnRows || rows!=planner.directColumnRows || key.second ||
     consumers.size()!=1 || consumers.front()!=i+1 || last.at(key)!=i+1 ||
     i+1>=I(planner.nodes.size()) || retainedOutputHomes.count(key) ||
     // The final cast validates its full affine FP32 source. Only a
     // direct paired add has the separate retained-quarters contract.
     !projectedRight.count(i) || !localSumRhs.count(i+1))return;
  auto &sum=planner.nodes[i], &reader=planner.nodes[i+1];
  if(!sum.projectionPageSum || sum.pairedPageSum || sum.replicateColumns ||
     sum.pairedColumnReader<0 || reader.pairedColumnReader!=(sum.pairedColumnReader^1) ||
     sum.outputs.size()!=1 || sum.outputs.front().dtype!="f32" ||
     sum.outputs.front().shape!=V{rows,2*s.target.memory().bytes_per_word} ||
     !sum.function || !reader.function || sum.deviceTaskDrain ||
     !sum.function->hasAttr("ftlpu.keep_row_chain_output") ||
     sum.function->hasAttr("ftlpu.share_row_chain_output") ||
     text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
     field(home,"instruction_count")!=2*rows || field(home,"bank_tile_rows") ||
     field(home,"address_stride",1)!=1 || home.get("storage_shape") ||
     home.get("storage_offset") || home.get("planar_read"))return;
  auto prev=reader.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
  auto planes=sum.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
  if(!prev || prev.getInt() || !planes || planes.size()!=9 ||
     reader.inputs.empty() || reader.inputs.front().refs.empty())return;
  const auto &lhs=reader.inputs.front();
  auto ref=lhs.refs.front();
  if(ref.node!=i || ref.output || ref.index || lhs.shape!=sum.outputs.front().shape ||
     !lhs.refs.isWholeProducer(ref,lhs.size()))return;
  home=s.change(home,J{{"instruction_count",rows+rows/4}});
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
  const bool compact=p.contains("compact_projection_bands");
  if(compact && (!p.getAs<mlir::UnitAttr>("compact_projection_bands") ||
      !p.getAs<mlir::ArrayAttr>("projection_row_bands") ||
      part.shape!=V{pageSumRows(),2*pair} || region.rows!=part.shape[0] || region.row ||
      (region.column!=0 && region.column!=pair) || field(p,"bank_tile_rows") ||
      field(p,"instruction_count")!=part.shape[0]/2))
    throw GraphPairedSumRetry("invalid compact FP32 page sum");
  // Only the first quarter of each same-side column lives in the main
  // allocation. The other three are read from their own reserved queues.
  const I stride=compact ? part.shape[0]/4 : part.shape[0];
  const I size=compact ? stride : region.rows;
  const I offset=(region.column/pair)*stride+region.row;
  if (offset+size>field(p,"instruction_count"))
    throw GraphPairedSumRetry("paired sum crosses a producer allocation");
  const I stripe=field(p,"bank_tile_rows");
  if (stripe && (stripe!=part.shape[0] || offset/stripe!=(offset+region.rows-1)/stripe))
    throw GraphPairedSumRetry("partial-sum view crosses a result bank stripe");
  // The MXM writes a whole same-side column group at base + group*M.
  // Resolve its bank once; downstream reads and port checks use just that bank.
  return s.change(p,J{{"base_row",field(p,"base_row")+offset},{"instruction_count",size},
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
      node.outputs[0].shape!=V{pageSumRows(),2*word} || node.inactiveSumSide>=0 ||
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
  // The second simultaneous MXM return starts two quarters away from
  // the first.  Keep logical heads and the column owner unchanged.
  if(home.contains("parallel_band_drain") && region.column==2*s.target.memory().bytes_per_word)
    unstriped.set("rotate_read_bands",s.b.getUnitAttr());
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
// Prove the two sole readers before shrinking the primary allocation.
// Failure must leave the ordinary full-row placement intact.
bool planProjectionBands(Key key,llvm::ArrayRef<I> users,
                         std::vector<mlir::DictionaryAttr> busy,mlir::DictionaryAttr &dest) {
  const I word=s.target.memory().bytes_per_word;
  const I rows=pageSumRows();
  auto &n=planner.nodes.at(key.first);
  auto prototype=n.out.at(key.second);
  if(!tryProjectionBands || !weightPingPong || word<=0 || word%4 ||
     word!=s.target.throughput().mxm_rows || key.second!=0 || users.size()!=2 ||
     users[0]<=key.first || users[0]>=users[1] || last.at(key)!=users[1] ||
     retainedOutputHomes.count(key) || !fixedNativeDrain(key) ||
     text(prototype,"kind")!="fp32_hemisphere_pair_planar" || text(prototype,"hemisphere")!="both" ||
     field(prototype,"bank_tile_rows") || field(prototype,"address_stride",1)!=1 ||
     field(prototype,"instruction_count")!=2*rows || prototype.get("storage_shape") ||
     prototype.get("storage_offset") || slices(prototype).size()!=4)return false;
  if(n.outputs.size()!=1 || n.outputs.front().shape!=V{rows,4*word} ||
     n.outputs.front().dtype!="f32" || n.projectionPageFamily<0 || n.deviceTaskDrain ||
     n.projectionVectorMember || n.projectionConvGroup>=0 || n.activationWindow>=0 ||
     n.parallel>=0 || !n.function || n.function->hasAttr("ftlpu.imem_drain_after"))return false;
  auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(n.outputSlots[0].op);
  if(!task || task.getKind()!="linear" || !task.getConfig().contains("acc_reduction") ||
     !task.getConfig().contains("paired_w8_stripes") || s.group<=0 ||
     !llvm::cast<mlir::RankedTensorType>(task.getWeight().getType()).getElementType().isInteger(8) ||
     !llvm::cast<mlir::RankedTensorType>(task.getInput().getType()).getElementType().isBF16() || retainsMxmAccumulator(key))return false;
  auto config=task.getConfig();
  auto stripes=config.getAs<mlir::IntegerAttr>("resident_token_stripes");
  if(!config.contains("rhs_block_scales") || config.contains("linear_tiling") ||
     config.contains("yield_before_final_compute") || (stripes && stripes.getInt()!=1) ||
     !fc::target::NativeProjectionTiming::fits(s.target) ||
     n.in.size()<2 || text(n.in[1],"kind")!="w8a16_mxm_weight_striped")return false;
  const bool firstAdd=!localSumRhs.count(users.front());
  if(firstAdd && !tryFirstAddBands)return false;
  I operand=1;
  for(I j=0;j<2;++j) {
    const I user=users[j];
    auto &u=planner.nodes.at(user);
    if(!u.function || u.deviceTaskDrain || !u.projectionPageSum || u.parallel>=0 ||
       u.function->hasAttr("ftlpu.imem_drain_after") || u.inputs.size()!=2 ||
       u.inputs.front().refs.empty() || u.outputs.size()!=1 ||
       u.outputs[0].shape!=V{rows,2*word} || u.outputs[0].dtype!="f32")return false;
    auto prev=u.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
    const PageSumRegion *view=nullptr;
    if(firstAdd) {
      if(prev || localSumRhs.count(user) || u.pairedPageSum ||
         !u.function->hasAttr("ftlpu.row_chain_planes"))return false;
      auto left=pageSumReads.find({user,0,0}), right=pageSumReads.find({user,1,0});
      if(left==pageSumReads.end() || right==pageSumReads.end() ||
         left->second.source==right->second.source)return false;
      if(!j)operand=left->second.source==key?0:1;
      view=operand?&right->second:&left->second;
    } else {
      auto it=localSumRhs.find(user);
      if(it==localSumRhs.end() || !prev || prev.getInt()!=0 ||
         u.inputs.front().refs.front().node!=user-1)return false;
      view=&it->second;
    }
    if(view->source!=key || view->row || view->rows!=rows || view->column!=2*word*j)return false;
  }
  for(I k=key.first+1;k<users.back();++k)
    if(planner.nodes[k].deviceTaskDrain)return false;

  if(rows!=word)prototype=s.change(prototype,J{{"instruction_count",rows/2}});
  dest=allocate(key,n.outputs.front(),"both",1,prototype,busy);
  usedProjectionBands=true;
  if(firstAdd)usedFirstAddBands=true;
  auto &readers=operand?projectedRight:projectedLeft;
  busy.push_back(dest);
  Tensor tile;
  tile.dtype="f32";
  tile.shape={rows/2,word};
  llvm::SmallVector<mlir::Attribute> bands;
  for(I k=0;k<3;++k) {
    Key aux{key.first,-760-k};
    last[aux]=users.back();
    consumersByValue[aux]={users[0],users[1]};
    auto p=allocate(aux,tile,"both",1,{},busy);
    bands.push_back(p);
    busy.push_back(p);
    for(I j=0;j<2;++j)
      readers[users[j]].push_back(s.change(p,J{{"base_row",field(p,"base_row")+j*(rows/4)},
                                                    {"instruction_count",rows/4}}));
  }
  mlir::NamedAttrList result(dest);
  result.set("projection_row_bands",s.b.getArrayAttr(bands));
  if(rows!=word)result.set("compact_projection_bands",s.b.getUnitAttr());
  // planProjectionBands has proved that the two readers are the only
  // consumers and that all four ranges have disjoint SRAM queues.
  // The ordinary bank-striped BF16 drain is a separate layout.
  if(planner.pipelinedColumns && planner.independentHalfScales &&
     planner.splitMxmResults && config.contains("split_mxm_results") &&
     config.contains("resident_product_overlap") &&
     config.contains("resident_activation_overlap") &&
     !config.contains("paired_planar_drain") && !config.contains("paired_activation_ports") &&
     rows/4>=ftlpu::hw::kIcuFetchLatencyCycles+ftlpu::hw::kIcuMacroAdmissionLookahead+
                ftlpu::hw::kIcuMacroReservoirWords*ftlpu::hw::kIcuMacroImemRequestInitiationIntervalCycles)
    result.set("parallel_band_drain",s.b.getUnitAttr());
  dest=result.getDictionary(&s.context);
  cache[key]=live[key]=dest;
  return true;
}

void excludeProjectionBands(I user,std::vector<mlir::DictionaryAttr> &busy) const {
  if(auto it=projectedLeft.find(user);it!=projectedLeft.end())
    busy.insert(busy.end(),it->second.begin(),it->second.end());
  if(auto it=projectedRight.find(user);it!=projectedRight.end())
    busy.insert(busy.end(),it->second.begin(),it->second.end());
}
