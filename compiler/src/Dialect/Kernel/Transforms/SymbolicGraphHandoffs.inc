ElementRuns elementRuns(const Tensor &t) const {
  ElementRuns bySource;
  if (t.refs.empty()) return bySource;
  const auto first=t.refs.front();
  if (t.refs.isWholeProducer(first,t.size())) {
    bySource[{first.node,first.output}]={0,0,t.size(),1};
    return bySource;
  }
  for (I i=0;i<t.size();++i) {
    auto r=t.refs[i];
    auto &runs=bySource[{r.node,r.output}];
    if (!runs.empty()) {
      const size_t at=runs.size()-4;
      const I n=runs[at+2];
      if (i==runs[at]+n && (n==1 || r.index-runs[at+1]==n*runs[at+3])) {
        if (n==1) runs[at+3]=r.index-runs[at+1];
        ++runs[at+2];continue;
      }
    }
    runs.insert(runs.end(),{i,r.index,1,1});
  }
  return bySource;
}

bool stateFeedbackPort(I n,I input) const {
  const auto &node=planner.nodes[n];
  if (input!=0 || node.inputSlots.empty() || node.inputSlots[0].size()!=1 ||
      !llvm::isa<fc::kernel::ScaledMatvecOp>(node.inputSlots[0][0].op)) return false;
  const auto &v=node.inputs[input];
  if (v.external() || v.refs.empty() || v.dtype!="f32") return false;
  const auto r=v.refs.front();
  if (r.output!=3 || r.index!=0 || !v.refs.isWholeProducer(r,v.size())) return false;
  const auto &src=planner.nodes[r.node];
  return src.outputSlots.size()>3 && llvm::isa<fc::kernel::ScaledMatvecOp>(src.outputSlots[3].op) &&
      src.outputs[3].shape==v.shape && text(src.out[3],"kind")==text(node.in[0],"kind") &&
      text(src.out[3],"hemisphere")==text(node.in[0],"hemisphere");
}
// A token-major normalization can drain independent BF16 channel words.
bool tokenWordWriter(const Node &node) const {
  return node.planarNormEpsilon>0 && !node.normFeaturesInRows && !node.rotaryEpilogueHeadDim &&
      node.outputs.size()>1 && node.outputs.front().dtype=="bf16";
}
// A native BF16 pointwise drain already materializes identical planar words
// on both sides. Unlike a one-sided norm output it needs no peer fill.
bool mirroredActivationWord(Key key) const {
  const auto &node=planner.nodes.at(key.first);
  return node.residentActivationTileCommands && key.second==0 &&
      node.outputs[0].dtype=="bf16" && fixedNativeDrain(key) &&
      fixedDrainLayout(key)==std::make_pair(std::string("fp16_pair_planar"),std::string("both"));
}
// A paired planar writer materializes columns in consecutive row
// ranges on both sides. Prove the complete logical view, including the
// row-to-column permutation, before permitting the MXM to read it.
bool splitRowProjectionSource(Key key) const {
  const auto &src=planner.nodes.at(key.first);
  const I word=s.target.memory().bytes_per_word;
  return !key.second && src.outputs.size()==1 && src.pairedColumnReader>=0 &&
      src.replicateColumns && word>0 && word%2==0 &&
      src.outputs[0].dtype=="bf16" && src.outputs[0].shape.size()==2 &&
      src.outputs[0].shape[0]>0 && src.outputs[0].shape[0]<=planner.columnRows()/2 && src.outputs[0].shape[1]==2*word &&
      fixedNativeDrain(key) &&
      fixedDrainLayout(key)==std::make_pair(std::string("fp16_pair_planar"),std::string("both"));
}
bool matchesProjectionWord(const Tensor &value,I col,bool split) const {
  const I word=s.target.memory().bytes_per_word;
  const auto first=value.refs[col];
  const I rows=value.shape[0],half=rows/2;
  if (split && (!half || rows%2 ||
      planner.nodes[first.node].outputs[first.output].shape!=V{half,2*word})) return false;
  for(I row=0;row<rows;++row) for(I lane=0;lane<word;++lane) {
    const auto r=value.refs[row*value.shape[1]+col+lane];
    const I index=split?(row%half)*(2*word)+(row/half)*word+lane:row*word+lane;
    if(r.node!=first.node || r.output!=first.output || r.index!=index)return false;
  }
  return true;
}
bool readsProjectionWords(I n, I i) const {
  const auto &node=planner.nodes[n];
  const I word=s.target.memory().bytes_per_word;
  if (i!=0 || node.projectionPageFamily<0 || node.parallel>=0 || node.projectionSolvePeer>=0 ||
      node.projectionConvGroup>=0 || node.inputSlots.empty() ||
      node.inputSlots[0].size()!=1 || word!=s.target.throughput().mxm_rows) return false;
  const auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[0][0].op);
  const auto &x=node.inputs[0];
  if (!op || op->getAttrOfType<mlir::StringAttr>("kind").getValue()!="linear" ||
      !op->getAttrOfType<mlir::DictionaryAttr>("config").get("rhs_block_scales") ||
      op->getAttrOfType<mlir::DictionaryAttr>("config").get("linear_tiling") ||
      node.inputs.size()<2 || node.inputs[1].dtype!="i8" || node.inputs[1].shape.size()!=2 ||
      x.shape.size()!=2 || x.shape[0]<=0 || x.shape[0]>planner.columnRows() || x.shape[1]%word || x.shape[1]%64 ||
      x.dtype!="bf16" || I(x.refs.size())!=x.size()) return false;
  if (x.shape[0]>word && (x.shape[0]!=planner.directColumnRows ||
      !op->getAttrOfType<mlir::DictionaryAttr>("config").get("acc_reduction"))) return false;
  auto policy=fc::target::mxm_execution_policy_from_operation(node.inputSlots[0][0].op);
  if (mlir::failed(policy)) return false;
  const I sideK=node.independentActivationSides?node.inputs[1].shape[0]:x.shape[1];
  auto strategy=fc::target::plan_mxm_execution_strategy(
      {x.shape[0],node.inputs[1].shape[1],sideK,
       true,true,true,true},s.target,*policy);
  if(node.independentActivationSides &&
     (sideK<=0 || sideK%word || x.shape[1]<=sideK || x.shape[1]>2*sideK ||
      (x.shape[1]!=2*sideK && !planner.usedUnequalTails) ||
      node.inputs[1].shape[1]!=2*word ||
      !op->getAttrOfType<mlir::DictionaryAttr>("config").get("acc_reduction"))) return false;
  if (mlir::failed(strategy) || !strategy->uses_local_dequant()) return false;
  for(I col=0; col<x.shape[1]; col+=word) {
    const auto ref=x.refs[col];
    if(ref.node<0 || ref.index!=0) return false;
    const auto &producer=planner.nodes.at(ref.node);
    // A completed FIFO transpose with local tap and peer write has the
    // same two-sided BF16 word ABI, including an explicitly padded tail.
    const bool mirroredFifo=producer.gatheredFifo && producer.mirroredJoin &&
        producer.outputs.at(ref.output).dtype=="bf16";
    const Key key{ref.node,ref.output};
    const bool split=splitRowProjectionSource(key);
    if(x.shape[0]<word && !split)return false;
    const bool ingress=planner.directColumnRows && !producer.module && producer.mirroredJoin &&
        !ref.output && producer.outputs.size()==1 && producer.inputs.size()==1 &&
        producer.inputs[0].external() && producer.inputs[0].dtype=="bf16" &&
        producer.inputs[0].shape==V{x.shape[0],word} && producer.outputs[0].dtype=="bf16";
    if(!split && ((!tokenWordWriter(producer) && !mirroredFifo && !ingress && !mirroredActivationWord(key)) ||
       producer.outputs.at(ref.output).shape!=V{x.shape[0],word})) return false;
    if(!matchesProjectionWord(x,col,split))return false;
  }
  return true;
}
// Repeating an M=1 activation across an entire MXM tile is an address view.
bool canRepeatPackedProjectionRow(const Node &node,I input) const {
  const I lanes=s.target.throughput().mxm_rows;
  if (input!=0 || lanes!=32 || node.projectionPageFamily<0 || node.parallel>=0 ||
      node.projectionSolvePeer>=0 || node.projectionConvGroup>=0 || node.inputSlots[0].size()!=1)
    return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[0][0].op);
  const auto &x=node.inputs[0];
  if (!op || op.getKind()!="linear" || x.dtype!="bf16" || x.shape.size()!=2 ||
      x.shape[0]!=lanes || x.shape[1]<=0 || x.shape[1]%(2*lanes) ||
      I(x.refs.size())!=x.size() ||
      !llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType())) return false;
  auto cfg=op.getConfig();
  if (cfg.get("linear_tiling") || field(cfg,"output_groups_per_tile",1)!=1 ||
      (cfg.getAs<mlir::BoolAttr>("overlap_weights") && cfg.getAs<mlir::BoolAttr>("overlap_weights").getValue()))
    return false;
  const auto first=x.refs.front();
  const auto &writer=planner.nodes.at(first.node);
  if (writer.outputs.at(first.output).shape!=V{1,x.shape[1]} || first.index!=0 ||
      !writer.module || !writer.function->hasAttr("ftlpu.vector_packed_update")) return false;
  for (I j=0;j<x.size();++j) {
    auto r=x.refs[j];
    if (r.node!=first.node || r.output!=first.output || r.index!=j%x.shape[1]) return false;
  }
  return true;
}

mlir::DictionaryAttr projectionWordOwner(Key source) const {
  const auto &writer=planner.nodes.at(source.first);
  const auto &v=writer.outputs.at(source.second);
  const I word=s.target.memory().bytes_per_word;
  if (v.dtype!="bf16" || v.shape.size()!=2 || v.shape[1]<=0 || v.shape[1]%word) return {};
  mlir::Builder b(&s.context);
  mlir::NamedAttrList rule;
  if (rotaryResult(source) && v.shape==V{word,word}) {
    rule.set("kind",b.getStringAttr("rotary_result_side"));
  } else if (auto ingress=symbolicIngress(source); ingress &&
             text(ingress,"layout")=="fp16_pair_planar" && text(ingress,"hemisphere")=="both" &&
             field(ingress,"word_groups")==1) {
    rule.set("kind",b.getStringAttr("mirrored_channel_words"));
  } else {
    if (!fixedNativeDrain(source)) return {};
    const auto home=writer.out[source.second];
    const auto &slot=writer.outputSlots[source.second];
    const auto [layout,side]=fixedDrainLayout(source);
    if (side!="both") return {};
    if (llvm::isa<fc::tensor::ProjectionTaskOp>(slot.op) && layout=="fp16_hemisphere_pair_planar" &&
        v.shape[1]%(2*word)==0) {
      rule.set("kind",b.getStringAttr("alternating_channel_words"));
    } else if (llvm::isa<fc::kernel::AttentionCoreOp>(slot.op) && text(home,"dense_attention_role")=="flash_context") {
      const I dim=field(home,"head_dim"), group=field(home,"query_heads_per_kv");
      auto headMajor=home.getAs<mlir::BoolAttr>("query_head_major");
      if (dim<=0 || dim%word || group<=0 || (group!=1 && (!headMajor || !headMajor.getValue()))) return {};
      rule.set("kind",b.getStringAttr("flash_kv_head_parity"));
      rule.set("head_dim",b.getI64IntegerAttr(dim));
      rule.set("query_heads_per_kv",b.getI64IntegerAttr(group));
    } else return {};
  }
  return rule.getDictionary(&s.context);
}

// A full-K page family can concatenate native projection drains along K.
// The writer-side MXM reads its word in place. Its peer needs one replica
// for the entire family, independent of where the allocator puts it.
bool usesStripedProjectionWords(const Node &node,I input) const {
  const I word=s.target.memory().bytes_per_word;
  if (input!=0 || word!=32 || word!=s.target.throughput().mxm_rows ||
      node.projectionPageFamily<0 || node.parallel>=0 || node.projectionSolvePeer>=0 ||
      node.projectionConvGroup>=0 || node.inputSlots.empty() || node.inputSlots[0].size()!=1)
    return false;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[0][0].op);
  const auto &x=node.inputs[0];
  if (!op || op.getKind()!="linear" || !llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType()) ||
      x.dtype!="bf16" || x.shape.size()!=2 || x.shape[0]!=word || x.shape[1]<=0 ||
      x.shape[1]%(2*word) || I(x.refs.size())!=x.size()) return false;
  const auto sources=x.refs.producers();
  if (sources.size()<2) return false;
  for (Key source:sources) if (!projectionWordOwner(source)) return false;
  return fc::plan::hasProjectionWordTiles(x.shape,word,x.refs,[&](Ref first)->llvm::ArrayRef<I> {
    return planner.nodes[first.node].outputs[first.output].shape;
  });
}

// Each full converted matrix can remain at its producer if the two result
// buffers use independent MEM ICUs for the contraction.
bool independentMatrixInputs(const Node &node) const {
  if (!node.module || node.inputs.size()!=2 || node.inputSlots.size()!=2 ||
      node.inputSlots[0].empty() || node.inputSlots[1].empty()) return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[0][0].op);
  if (!op || op.getKind()!="head_matmul" || node.inputSlots[1][0].op!=op.getOperation()) return false;
  auto matrixSource=[&](const Tensor &input)->std::optional<Key> {
    if (input.refs.empty() || input.dtype!="f32") return std::nullopt;
    const auto r=input.refs.front();
    const auto &writer=planner.nodes[r.node];
    if (r.index || !writer.module || writer.outputs[r.output].shape!=input.shape ||
        !input.refs.isWholeProducer(r,input.size()) || !writer.out[r.output]) return std::nullopt;
    auto cast=llvm::dyn_cast_or_null<fc::kernel::VectorAluOp>(writer.outputSlots[r.output].op);
    auto p=writer.out[r.output];
    if (!cast || cast.getKind()!="multiply" || !cast.getUseImmediate() ||
        !cast.getLhs().getType().getElementType().isBF16() || text(p,"kind")!="fp32_quad_planar" ||
        text(p,"hemisphere")!="both" || wordPlaneCount(p)!=4 || p.get("storage_shape"))
      return std::nullopt;
    return Key{r.node,r.output};
  };
  auto lhs=matrixSource(node.inputs[0]),rhs=matrixSource(node.inputs[1]);
  return lhs && rhs && *lhs!=*rhs;
}

// When both FP32 matrices are replicated, the two MXMs read local heads and
// drain the result to opposite sides. This partition follows from the two
// symbolic input contracts, before a queue is chosen for either matrix.
bool writesPartitionedMatrix(Key key) const {
  const auto &n=planner.nodes.at(key.first);
  return key.second==0 && independentMatrixInputs(n) && n.outputs[0].dtype=="f32" &&
      !n.outputSlots.empty() && n.outputSlots[0].op==n.inputSlots[0][0].op;
}

// In a two-head BF16 contraction each MXM computes one head. Its FP32
// drain crosses the bridge. A fused add follows the previous sum's owner,
// so each further full K tile flips the result ownership.
llvm::StringRef kTileDrain(Key key) const {
  bool flipped=false;
  while (key.first>=0 && key.second==0) {
    const auto &n=planner.nodes.at(key.first);
    if (!n.module || n.outputs.size()!=1 ||
        n.inputs.size()<2 || n.outputSlots.empty() || n.inputSlots[0].size()!=1) return {};
    auto drain=llvm::dyn_cast<fc::kernel::VectorAluOp>(n.outputSlots[0].op);
    if (n.outputs[0].dtype!="f32" && !(drain && drain.getKind()=="head_matmul" &&
        n.outputs[0].dtype=="bf16" && n.inputs.size()==2)) {
      if (!drain || n.outputs[0].dtype!="bf16") return {};
      auto sum=drain.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
      if (!isNativeMatmulCast(sum,drain)) return {};
      drain=sum;
    }
    auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(n.inputSlots[0][0].op);
    if (!op || op.getKind()!="head_matmul" || n.inputSlots[1].size()!=1 ||
        n.inputSlots[1][0].op!=op.getOperation()) return {};
    auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
    const I lanes=s.target.memory().bytes_per_word, k=op.getLhs().getType().getDimSize(1);
    const I width=op.getRhs().getType().getDimSize(1);
    if (lanes!=32 || k<lanes || k%lanes || (width!=lanes && !(k==lanes && width==2*lanes)) ||
        !precision || precision.getValue()!="bf16" ||
        n.inputs[0].shape!=V{2*lanes,k} || n.inputs[1].shape!=V{2*k,width} ||
        n.inputs[0].dtype!="bf16" || n.inputs[1].dtype!="bf16" ||
        n.outputs[0].shape!=V{2*lanes,width} || n.inputs[0].refs.empty() ||
        n.inputs[1].refs.empty()) return {};
    const auto &lhs=n.inputs[0];
    const auto r=lhs.refs.front();
    if (r.node<0 || !planner.nodes[r.node].mirroredJoin || r.index!=0 ||
        planner.nodes[r.node].outputs[r.output].shape!=lhs.shape || !lhs.refs.isWholeProducer(r,lhs.size()))
      return {};
    for (auto src:n.inputs[1].refs.producers())
      if (src.first<0 || !planner.nodes[src.first].mirroredJoin) return {};
    if (k==lanes) {
      const auto &rhs=n.inputs[1];
      const auto first=rhs.refs.front();
      if (first.index || planner.nodes[first.node].outputs[first.output].shape!=rhs.shape ||
          (!rhs.refs.isWholeProducer(first,rhs.size()) && !serialMxmColumns(rhs,k))) return {};
    }
    if (n.inputs.size()==2 && n.outputSlots[0].op==op.getOperation())
      return flipped?"token_partition_east_first_planar":"token_partition_planar";
    auto add=drain;
    if (n.inputs.size()!=3 || !isNativeMatmulAdd(op,add) || n.inputs[2].refs.empty()) return {};
    auto argument=llvm::dyn_cast<mlir::BlockArgument>(add.getRhs());
    if (!argument || argument.getArgNumber()!=2) return {};
    const auto &prior=n.inputs[2];
    const auto p=prior.refs.front();
    if (p.node<0 || p.node>=key.first || p.index || prior.shape!=n.outputs[0].shape ||
        !prior.refs.isWholeProducer(p,prior.size())) return {};
    key={p.node,p.output}; flipped=!flipped;
  }
  return {};
}

// A complete K32 PV product reads the two mirrored BF16 operands and
// drains its two FP32 head groups across the bridge.
bool shortPairedProduct(const Node &node) const {
  if (!node.module || node.inputs.size()!=2 || node.outputs.size()!=1 ||
      node.inputSlots[0].size()!=1 || node.inputSlots[1].size()!=1 ||
      node.inputs[0].shape!=V{64,32} || node.inputs[1].shape!=V{64,64} ||
      node.outputs[0].shape!=V{64,64} || !node.function->hasAttr("ftlpu.tight_serial_schedule")) return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[0][0].op);
  if (!op || op.getKind()!="head_matmul" || op!=node.inputSlots[1][0].op ||
      node.outputs[0].dtype!="f32" || node.inputs[0].dtype!="bf16" || node.inputs[1].dtype!="bf16") return false;
  for (auto &input:node.inputs) {
    if (input.refs.empty()) return false;
    const auto r=input.refs.front();
    if (r.node<0 || r.index || !input.refs.isWholeProducer(r,input.size()) ||
        !planner.nodes[r.node].mirroredJoin || planner.nodes[r.node].outputs[r.output].shape!=input.shape) return false;
  }
  return true;
}
// A single MXM product with two mirrored native matrix ports assigns the
// low head to East; its result crosses to West even if either input needs
// gathering from several source regions.
bool mirroredProductDrain(const Node &node) const {
  if (!node.module || node.outputs.size()!=1 || node.in.size()!=2 || node.outputSlots.size()!=1 ||
      node.inputSlots[0].size()!=1 || node.inputSlots[1].size()!=1) return false;
  auto op=llvm::dyn_cast_or_null<fc::kernel::VectorAluOp>(node.outputSlots[0].op);
  return op && op.getKind()=="head_matmul" && op==node.inputSlots[0][0].op && op==node.inputSlots[1][0].op &&
      node.outputs[0].dtype=="f32" && llvm::all_of(node.in,[](auto p) {
        return text(p,"kind")=="fp16_pair_planar" && text(p,"hemisphere")=="both";
      });
}

void indexPackedUpdate(I n) {
  // Tight-fit allocation can rebind individual VXM ports against private
  // workspaces. A per-word multi-home read cannot use that fallback.
  if (tightFitMemory) return;
  auto &node=planner.nodes[n];
  if (!node.module || !node.function->hasAttr("ftlpu.tight_serial_schedule") ||
      !node.function->hasAttr("ftlpu.vector_packed_update") || node.inputs.size()!=2 ||
      node.outputs.size()!=1 || node.inputSlots[0].size()!=1 || node.inputSlots[1].size()!=1) return;
  auto fp32=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[0][0].op);
  const auto &x=node.inputs[0], &y=node.inputs[1], &out=node.outputs[0];
  if (!fp32 || !fp32.getValue() || !op || op!=node.inputSlots[1][0].op ||
      op.getReduce() || op.getUseImmediate() || op.getLhs()!=node.function.getArgument(0) ||
      op.getRhs()!=node.function.getArgument(1) || x.shape.size()!=2 || x.shape[0]<=0 ||
      x.shape[0]%2 || x.shape[1]<=0 || x.shape[1]%32 || x.dtype!="f32" || y.dtype!="f32" ||
      out.shape!=x.shape || (out.dtype!="f32" && out.dtype!="bf16") ||
      I(x.refs.size())!=x.size() || I(y.refs.size())!=y.size()) return;
  const bool scale=op.getKind()=="multiply" && y.shape==V{x.shape[0],1};
  if (!scale && !(op.getKind()=="add" && y.shape==x.shape)) return;
  auto wordOwner=[&](const Tensor &v,I at,bool scalar)->std::optional<I> {
    const auto r=v.refs[at];
    const Key key{r.node,r.output};
    if (r.node<0 || r.node>=n || !fixedNativeDrain(key)) return {};
    const auto &source=planner.nodes[r.node].outputs[r.output];
    const auto [layout,side]=fixedDrainLayout(key);
    if (side!="both" || source.dtype!="f32" || r.index<0 || r.index>=source.size()) return {};
    if (scalar) return layout=="fp32_scalar_broadcast_planar"?std::optional<I>(-1):std::nullopt;
    if (source.shape.size()!=2 || source.shape[1]%32 || r.index+32>source.size() ||
        !fc::plan::isAlignedChannelWord(v.refs,at,32)) return {};
    if (layout=="fp32_quad_planar") return -1;
    if ((layout!="token_partition_planar" && layout!="token_partition_east_first_planar") ||
        source.shape[0]%2) return {};
    const I row=r.index/source.shape[1];
    if (auto earlier=packedResultSides.find(r.node);earlier!=packedResultSides.end())
      return earlier->second[row];
    return I((row<source.shape[0]/2)!=(layout=="token_partition_east_first_planar"));
  };
  if (auto sides=fc::plan::packedUpdateDrainSides(x.shape[0],x.shape[1],32,scale,
      [&](I port,I at,bool scalar){return wordOwner(node.inputs[port],at,scalar);})) {
    if (out.dtype=="bf16" && planner.policies.get("ftlpu.vxm_rne_boundaries"))
      for (auto &side:*sides) side=1-side;
    packedResultSides.emplace(n,std::move(*sides));
  }
}

bool retainsMxmAccumulator(Key key) const {
  const auto &n=planner.nodes.at(key.first);
  if (key.second!=0 || n.outputSlots.empty() || !n.outputSlots[0].op) return false;
  auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(n.outputSlots[0].op);
  if (!task) return false;
  auto cfg=task.getConfig();
  auto reduction=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
  return reduction && field(reduction,"first_k")+field(cfg,"k")<field(reduction,"total_k");
}

// Projection bias consumes one [rows, word] accumulator stripe per result.
// After the FP32 add and the explicit RNE conversion, the two BF16 planes
// return to the input hemisphere. Resolve the column in its producer page.
std::string projectionBiasDrain(Key key) const {
  const auto &node=planner.nodes.at(key.first);
  const auto &x=node.inputs.at(0), &y=node.outputs.at(key.second);
  const I word=s.target.memory().bytes_per_word;
  if (x.dtype!="f32" || x.shape.size()!=2 || x.shape[0]<=0 ||
      y.dtype!="bf16" || y.shape!=V{x.shape[0],word} || key.second*word>=x.shape[1])
    throw std::runtime_error("invalid projection bias word result");
  const auto ref=x.refs.at(key.second*word);
  const auto &source=planner.nodes.at(ref.node).outputs.at(ref.output);
  if (source.dtype!="f32" || source.shape.size()!=2 || source.shape[1]<=0 ||
      source.shape[1]%(2*word) || ref.index%word)
    throw std::runtime_error("invalid projection bias accumulator stripe");
  return ref.index/word%2 ? "west" : "east";
}
// Plan the same wave before physical allocation and on replay. Only
// independent, full-word readers may participate in a native two-side wave.
I nativeWideSlot(I ni) const {
  const auto direct=[&](I index) {
    const auto &n=planner.nodes[index];
    if (!n.planarBf16Product || n.inputs.size()!=planner.nodes[ni].inputs.size()) return false;
    for (I i=0;i<I(n.inputs.size());++i) {
      if (graphNativeReadPort(n,i)!="read_mxm_fifo_words") return false;
      if (n.inputs.size()>2)
        for (const auto &src:n.inputs[i].refs.producers())
          if (!planner.nodes.at(src.first).mirroredJoin) return false;
    }
    return !n.inputs.empty();
  };
  if (!direct(ni)) return 0;
  I first=ni;
  while (first && direct(first-1)) --first;
  I begin=first;
  for (I i=first+1;i<=ni;++i) {
    if (i-begin>=wideWaveCapacity()) begin=i;
    for (const auto &in:planner.nodes[i].inputs)
      for (const auto &src:in.refs.producers()) if (src.first>=begin) begin=i;
  }
  return ni-begin;
}
std::pair<std::string,std::string> fixedDrainLayout(Key key) const {
  const auto &producer=planner.nodes.at(key.first);
  if (producer.projectionBias && planner.policies.get("ftlpu.vxm_rne_boundaries"))
    return {"fp16_pair_planar",projectionBiasDrain(key)};
  if (producer.planarBf16Product)
    return {producer.outputs.at(key.second).dtype=="f32"?"fp32_quad_planar":"fp16_pair_planar",
            fc::target::NativeProjectionTiming::fits(s.target) && !projectedColumnProducts() &&
            nativeWideSlot(key.first)>=std::min<I>(2,s.target.throughput().mxms_per_hemisphere)?"west":"east"};
  if (retainsMxmAccumulator(key)) return {"mxm_accumulator","both"};
  if (packedResultSides.count(key.first)) return {"token_partition_planar","both"};
  if (shortPairedProduct(planner.nodes[key.first])) return {"token_partition_planar","both"};
  if (auto layout=kTileDrain(key); !layout.empty()) return {layout.str(),"both"};
  if (mirroredProductDrain(planner.nodes[key.first])) return {"token_partition_planar","both"};
  if (writesPartitionedMatrix(key)) return {"token_partition_planar","both"};
  const auto home=planner.nodes[key.first].out[key.second];
  return {text(home,"kind"),text(home,"hemisphere")};
}

// The result of a fixed-port pointwise tile drains in complete channel words.
bool packedPointwiseDrain(const Node &n,I index) const {
  if (!n.module || n.parallel>=0 || n.pointwiseGroup>=0 ||
      n.function->hasAttr("ftlpu.vector_token_partition") || n.function->hasAttr("ftlpu.vector_native_partition_outputs"))
    return false;
  auto op=llvm::dyn_cast_or_null<fc::kernel::VectorAluOp>(n.outputSlots[index].op);
  if (!fc::plan::hasChannelWordResult(op,s.target.memory().bytes_per_word)) return false;
  auto home=n.out[index];
  const auto &type=n.outputs[index].dtype;
  return text(home,"hemisphere")=="both" &&
      ((type=="bf16" && text(home,"kind")=="fp16_pair_planar" && wordPlaneCount(home)==2) ||
       (type=="f32" && text(home,"kind")=="fp32_quad_planar" && wordPlaneCount(home)==4));
}

// The contraction writes all intermediate matrices on the same FP32 port ABI.
// They retain that ABI even when the allocator reuses dead State rows. Wide
// linear projections and streaming RMSNorm also have native fixed drains.
bool fixedNativeDrain(Key key) const {
  if (retainsMxmAccumulator(key)) return true;
  const auto &n=planner.nodes.at(key.first);
  if (n.planarBf16Product || (n.projectionBias && planner.policies.get("ftlpu.vxm_rne_boundaries"))) return true;
  const I index=key.second;
  if (!n.module || index>=I(n.out.size()) || !n.out[index] ||
      index>=I(n.outputSlots.size()) || !n.outputSlots[index].op) return false;
  auto *op=n.outputSlots[index].op;
  auto layout=text(n.out[index],"kind");
  auto side=text(n.out[index],"hemisphere");
  if (llvm::isa<fc::kernel::GatedDeltaRuleOp,fc::tensor::GatedDeltaRuleTaskOp>(op))
    return index==0 ? layout=="fp16_pair_planar" || layout=="column_partition_planar" :
           index==1 && (layout=="fp32_quad_planar" || layout=="token_partition_planar");
  if (llvm::isa<fc::kernel::DepthwiseConv1DOp,fc::tensor::DepthwiseConv1DTaskOp>(op))
    return layout=="fp16_pair_planar" && (side=="both" || side=="east" || side=="west");
  if (packedResultSides.count(key.first) || shortPairedProduct(n) || mirroredProductDrain(n) || writesPartitionedMatrix(key) || !kTileDrain(key).empty()) return true;
  // A serial vector tile owns its local scalar drain, including a row
  // reduction whose FP32 result is consumed in pieces by other regions.
  if (auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op);
      alu && n.parallel<0 && n.pointwiseGroup<0 && (side=="west" || side=="east") &&
      !n.function->hasAttr("ftlpu.vector_token_partition") &&
      !n.function->hasAttr("ftlpu.vector_native_partition_outputs")) {
    if (layout=="fp16_scalar_broadcast_planar" && n.outputs[index].dtype=="bf16" &&
        wordPlaneCount(n.out[index])==2) return true;
    if (alu.getReduce() && layout=="fp32_scalar_broadcast_planar" && n.outputs[index].dtype=="f32" &&
        n.outputs[index].shape.size()==2 && n.outputs[index].shape[1]==1 &&
        wordPlaneCount(n.out[index])==4) return true;
  }
  if (side!="both") return false;
  if (llvm::isa<fc::kernel::AttentionCoreOp>(op)) {
    auto role=n.out[index].getAs<mlir::StringAttr>("dense_attention_role");
    return role && (role.getValue()=="flash_context" || role.getValue()=="context") &&
        layout=="fp16_pair_planar";
  }
  if ((n.ffn || n.function->hasAttr("ftlpu.qdq_token_lanes")) &&
      n.outputs.at(index).dtype=="bf16" && layout=="fp16_pair_planar")
    return true;
  if (llvm::isa<fc::kernel::ScaledMatvecOp>(op)) return layout=="fp32_quad_planar";
  if (auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(op)) {
    if (s.target.throughput().native_vxm_activations && alu.getKind()=="silu" &&
        alu.getLhs().getType().getElementType().isBF16() && alu.getResult().getType().getElementType().isF32() &&
        layout=="fp32_quad_planar" && wordPlaneCount(n.out[index])==4) return true;
    // Two-plane pointwise results have no archive layout. The grouped and
    // token-partitioned kernels below have a different result-port contract.
    const auto halves=n.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
    const auto kind=alu.getKind();
    if (kind=="head_cross_product" && layout=="token_partition_planar" &&
        wordPlaneCount(n.out[index])==4 && alu.getResult().getType().getElementType().isF32()) {
      // The paired scale/product streams one half of the heads to each
      // hemisphere. This same drain feeds the public State and any K/V views.
      auto scale=alu.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
      if (scale && scale.getKind()=="head_last_row_scale_transpose" &&
          scale.getResult().hasOneUse()) return true;
    }
    if ((kind=="unit_lower_solve" || kind=="unit_lower_solve_blocked" || kind=="unit_lower_inverse" ||
         kind=="head_scale" || (kind=="head_matmul" && alu.getLhs().getType().getElementType().isF32())) &&
        (layout=="token_partition_planar" || layout=="token_partition_east_first_planar")) return true;
    if (n.parallel<0 && n.pointwiseGroup<0 && layout=="fp32_quad_planar" &&
        wordPlaneCount(n.out[index])==4 && fc::plan::reducesRowsToFp32Words(alu,s.target.memory().bytes_per_word))
      return true;
    // These serial vector kernels expose both fixed MEM ports and their
    // planar output geometry in the native Plan, before any row is bound.
    if (n.function->hasAttr("ftlpu.tight_serial_schedule") && n.parallel<0 &&
        !n.function->hasAttr("ftlpu.vector_token_partition") &&
        !n.function->hasAttr("ftlpu.vector_native_partition_outputs") &&
        (fc::native::basicVxm(kind) || fc::native::lutSuffix(kind) || kind=="cast" || kind=="rsqrt") &&
        (layout=="fp32_quad_planar" || layout=="fp16_pair_planar" ||
         layout=="fp32_scalar_broadcast_planar" || layout=="fp16_scalar_broadcast_planar")) return true;

    if (index==0 && layout=="fp32_quad_planar" && wordPlaneCount(n.out[index])==4 &&
        !alu.getReduce() && kind=="multiply" && !n.inputs.empty() &&
        n.outputs[index].dtype=="f32" && n.outputs[index].shape==n.inputs[0].shape &&
        ((alu.getUseImmediate() && n.inputs.size()==1 && packedScalarPort(n,0)) ||
         (!alu.getUseImmediate() && n.inputs.size()==2 && packedScalarPort(n,1)))) return true;
    if (packedPointwiseDrain(n,index)) return true;

    // A small FP32 pointwise control occupies a packed word per token.
    // Bind its real four-plane drain even when its consumers need broadcasts.
    if (!alu.getReduce() && (alu.getUseImmediate() ||
        fc::plan::writesShortFp32ChannelRow(alu,s.target.memory().bytes_per_word)) &&
        n.parallel<0 && n.pointwiseGroup<0 &&
        !n.function->hasAttr("ftlpu.vector_token_partition") && !n.function->hasAttr("ftlpu.vector_native_partition_outputs") &&
        layout=="fp32_quad_planar" && wordPlaneCount(n.out[index])==4 &&
        n.outputs[index].shape.size()==2 && n.outputs[index].shape[1]<s.target.memory().bytes_per_word)
      return true;
    if (layout=="fp32_quad_planar" && n.outputs[index].dtype=="f32" &&
        n.outputs[index].shape==V{1,s.target.memory().bytes_per_word} && n.parallel<0 && n.pointwiseGroup<0 &&
        !n.function->hasAttr("ftlpu.vector_token_partition") &&
        fc::plan::matchScaleAdd(alu.getLhs().getDefiningOp<fc::kernel::VectorAluOp>(),alu))
      return true;
    if (alu.getReduce() && n.parallel<0 && !n.function->hasAttr("ftlpu.vector_token_partition") &&
        n.outputs[index].shape.size()==2 && n.outputs[index].shape[1]==1 &&
        n.outputs[index].dtype=="f32" && layout=="fp32_scalar_broadcast_planar") return true;
    return !tightFitMemory && n.parallel<0 && n.pointwiseGroup<0 && !alu.getReduce() &&
           (!halves || !halves.getValue()) && !n.function->hasAttr("ftlpu.vector_token_partition") &&
           layout=="fp16_pair_planar" && wordPlaneCount(n.out[index])==2 &&
           n.outputs.at(index).dtype=="bf16" &&
           (kind=="add" || kind=="multiply" || kind=="bypass");
  }
  if (auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(op)) {
    // A W8 page exports its FP32 partial before either a cast or a
    // cross-page sum. The same four byte planes also serve public outputs.
    if (projection.getKind()=="linear" && projection.getResult().getType().getElementType().isF32() &&
        layout=="fp32_hemisphere_pair_planar" && wordPlaneCount(n.out[index])==4)
      return true;
    return projection.getKind()=="linear" && layout=="fp16_hemisphere_pair_planar" &&
           n.outputs.at(index).shape.size()==2 &&
           (projection.getConfig().contains("acc_reduction") ||
            n.outputs.at(index).shape[1]>2*s.target.memory().bytes_per_word ||
            // The proven private head FIFO reads the same native BF16
            // plane pair as a terminal public page, one word per side.
            (n.outputs[index].shape[1]==2*s.target.memory().bytes_per_word &&
             ((!tileReaders.count(key) && publicTileSources.count(key)) ||
              // A full-width W8 page writes one complete BF16 word per
              // hemisphere, independent of which pointwise op reads it.
              (projection.getConfig().contains("rhs_block_scales") &&
               projection.getWeight().getType().getElementType().isInteger(8) &&
               projection.getResult().getType().getElementType().isBF16() &&
               n.outputs[index].dtype=="bf16" && side=="both" &&
               wordPlaneCount(n.out[index])==2))) ||
            llvm::isa<mlir::Float8E4M3FNType>(projection.getWeight().getType().getElementType()));
  }
  if (llvm::isa<fc::tensor::L2NormTaskOp,fc::kernel::L2NormOp>(op))
    return !n.localNormalizationRows && !consumersByValue.count(key) && layout=="fp16_pair_planar" &&
           n.outputs[index].dtype=="bf16" && wordPlaneCount(n.out[index])==2;
  if (llvm::isa<fc::tensor::RmsNormTaskOp,fc::kernel::RmsNormOp>(op)) {
    auto config=op->getAttrOfType<mlir::DictionaryAttr>("config");
    auto planar=config?config.getAs<mlir::BoolAttr>("planar_streaming"):mlir::BoolAttr{};
    return planar && planar.getValue() && layout=="fp16_pair_planar" && !n.localNormalizationRows;
  }
  return false;
}

bool writesLocalNormRows(Key key) const {
  const auto &node=planner.nodes[key.first];
  return node.localNormalizationRows && key.second<I(node.outputSlots.size()) &&
         llvm::isa_and_nonnull<fc::tensor::L2NormTaskOp,fc::kernel::L2NormOp>(node.outputSlots[key.second].op);
}

bool materializesRegion(const Node &n) const {
  return !n.module && !n.mirroredJoin && !n.videoGather && !n.gatheredFifo && !n.planarRotaryDim &&
         !n.projectionBias && !n.pairedPageSum && !n.planarBf16Product && n.planarNormEpsilon<=0 &&
         n.inputs.size()==1 && n.outputs.size()==1 && !n.inputs.front().external();
}
// Large mirrored joins assemble independent producers. A single native
// projection also needs assembly when the consumer changes the lane axis.
bool needsMirroredAssembly(const Node &n) const {
  // A mirrored FIFO already writes both copies. Its input is governed by
  // fifoReadSide (direct or gather), even for a tight serial successor.
  if (n.gatheredFifo || n.module || !n.mirroredJoin || n.inputs.size()!=1 || n.outputs.size()!=1) return false;
  const auto &v=n.inputs.front();
  if (n.partitionQueryIngress && !v.external()) return true;
  if (!v.external() && v.dtype=="bf16" && v.shape.size()==2 &&
      v.shape[1]<=s.target.memory().bytes_per_word && !v.refs.empty() &&
      llvm::all_of(v.refs.producers(),[&](Key k) {
        return k.first>=0 && planner.nodes[k.first].gatheredFifo &&
               planner.nodes[k.first].outputs[k.second].shape[1]>=v.shape[1];
      })) return true;
  const I lanes=s.target.memory().bytes_per_word;
  // A striped projection owns each whole channel word on one hemisphere.
  // Native activations and decomposed pointwise chains both need a copy
  // when a striped projection feeds their mirrored BF16 operand.
  if (v.dtype=="bf16" &&
      v.shape.size()==2 && v.shape[1]>0 && (v.shape[1]<=lanes ||
       (v.shape[1]==2*lanes && fc::plan::selectsCompleteProducerWords(v.refs,lanes))) && !v.refs.empty() &&
      !n.outputs[0].refs.empty() && !v.external()) {
    const auto uses=tileReaders.find({n.outputs[0].refs.front().node,0});
    if (uses!=tileReaders.end() && llvm::any_of(uses->second,[&](auto use) {
          auto &reader=planner.nodes.at(use.first);
          if (!reader.module) return false;
          if (reader.function->hasAttr("ftlpu.tight_serial_schedule") &&
              reader.function->hasAttr("ftlpu.vector_bf16_spill") &&
              use.second<I(reader.in.size()) && reader.in[use.second] &&
              text(reader.in[use.second],"kind")=="fp16_pair_planar" &&
              text(reader.in[use.second],"hemisphere")=="both") return true;
          if (!s.target.throughput().native_vxm_activations) return false;
          if (reader.function->hasAttr("ftlpu.resident_narrow_product")) return true;
          // A word-aligned gate bypasses FIFO realignment. Like the product's
          // up operand, both native SiLU heads need the striped word.
          auto ops=reader.function.template getOps<fc::kernel::VectorAluOp>();
          return llvm::hasSingleElement(ops) && (*ops.begin()).getKind()=="silu" &&
              (*ops.begin()).getResult().getType().getElementType().isF32();
        }) && llvm::all_of(v.refs.producers(),[&](Key producer) {
          if(producer.first<0)return false;
          const auto &source=planner.nodes.at(producer.first);
          // A narrowed paired reduction owns alternating BF16 words
          // just like a native projection. Its MEM home is bound later.
          if(source.pairedPageSum && source.outputs.at(producer.second).dtype=="bf16")
            return true;
          return source.module && source.out.at(producer.second) &&
              text(source.out[producer.second],"kind")=="fp16_hemisphere_pair_planar";
        })) return true;
  }
  // Both MXMs consume one matrix assembled from these producer regions.
  // No single producer address describes rows selected from several buffers.
  if (n.pairedMatrixRows && v.dtype=="bf16" && v.shape.size()==2 &&
      v.shape[0]==2*s.target.throughput().mxm_rows && v.shape[1]%lanes==0 &&
      !v.refs.empty() && v.refs.producers().size()>1) return true;
  // A public single-copy KV tile feeding both batch halves also needs a
  // mirrored matrix when its next reader assembles a new matrix of rows.
  if (n.pairedMatrixRows && v.dtype=="bf16" && v.shape.size()==2 &&
      v.shape[0]==2*s.target.throughput().mxm_rows && v.shape[1]%lanes==0 &&
      !v.refs.empty() && symbolicIngress({v.refs.front().node,v.refs.front().output}) && v.refs.producers().size()==1) {
    const auto uses=tileReaders.find({n.outputs[0].refs.front().node,0});
    if (uses!=tileReaders.end() && llvm::any_of(uses->second,[&](Key use) {
          return planner.nodes[use.first].pairedMatrixRows;
        })) {
      const I half=v.size()/2;
      bool repeated=true;
      for (I i=0;repeated && i<half;++i) {
        const auto lhs=v.refs[i],rhs=v.refs[i+half];
        repeated=lhs.node==rhs.node && lhs.output==rhs.output && lhs.index==rhs.index;
      }
      if (repeated) return true;
      // Independent sequences may select different cache rows from the
      // same single-sided ingress. Assemble complete rows in request order
      // once, so every downstream column view can reuse this mirrored tile.
      const auto origin=v.refs.front();
      const auto &src=planner.nodes.at(origin.node).outputs.at(origin.output);
      auto ingress=symbolicIngress({origin.node,origin.output});
      if (text(ingress,"hemisphere")!="both" && src.shape.size()==2 && src.shape[1]==v.shape[1]) {
        for (I row=0;row<v.shape[0];++row) {
          const I width=v.shape[1],begin=v.refs[row*width].index;
          if (begin<0 || begin%width || begin+width>src.size()) return false;
          for (I col=1;col<width;++col)
            if (v.refs[row*width+col].index!=begin+col) return false;
        }
        return true;
      }
    }
  }
  // Repeating the final live row is not an affine read. A mirrored
  // activation assembled entirely from aligned producer words can use
  // the ordinary word gather, including a single striped producer.
  if (v.dtype=="bf16" && v.shape.size()==2 && v.shape[0]==lanes &&
      v.shape[1]>0 && v.shape[1]%lanes==0 && !v.external() &&
      v.refs.size()==v.size() && lanes>1) {
    const I cols=v.shape[1], last=(lanes-1)*cols;
    bool repeated=true;
    for(I col=0;col<cols && repeated;++col) {
      const auto a=v.refs[last+col],b=v.refs[last-cols+col];
      repeated=a.node==b.node && a.output==b.output && a.index==b.index;
    }
    for(I at=0;at<v.size() && repeated;at+=lanes)
      repeated=fc::plan::isAlignedChannelWord(v.refs,at,lanes);
    if(repeated)return true;
  }
  // Crossing producers along the token axis breaks an SXM rotary word.
  // Materialize the joined rows once and retain their channel-word order.
  if (v.dtype=="bf16" && v.shape.size()==2 && v.shape[1]%lanes==0 && !v.refs.empty() &&
      v.refs.producers().size()>1 && !n.outputs[0].refs.empty()) {
    auto uses=tileReaders.find({n.outputs[0].refs.front().node,0});
    if (uses!=tileReaders.end() && llvm::any_of(uses->second,[&](auto use) {
          return use.second==0 && planner.nodes[use.first].planarRotaryDim;
        })) return true;
  }
  if (v.dtype!="bf16" || v.shape.size()!=2 || v.shape[1]!=lanes ||
      v.shape[0]<=2*std::max<I>(lanes,s.target.throughput().mxm_rows) || v.refs.empty()) return false;
  if (v.refs.producers().size()>1) return true;
  const auto first=v.refs.front();
  const auto &src=planner.nodes.at(first.node);
  if (!src.module || !src.out.at(first.output) ||
      !llvm::isa_and_nonnull<fc::tensor::ProjectionTaskOp>(src.outputSlots.at(first.output).op) ||
      text(src.out[first.output],"kind")!="fp16_hemisphere_pair_planar") return false;
  return fc::plan::isTokenLaneTranspose(src.outputs.at(first.output).shape,v.shape,lanes,v.refs);
}
// A mirrored assembly from a cache with one resident copy must supply
// both MEM read ports. A sole immediate producer can instead stream the
// exact transpose to SXM. Decide this from the SSA uses, including returns.
llvm::StringRef serialMatrixJoin(const Node &node) const {
  if (!node.mirroredJoin || node.inputs.size()!=1 || node.inputs[0].refs.empty() ||
      node.outputs.size()!=1 || node.outputs[0].refs.empty() || node.inputs[0].dtype!="bf16") return {};
  auto id=node.outputs[0].refs.front().node;
  auto it=tileReaders.find({id,0});
  // A column tile of a mirrored row matrix can keep its parent's storage.
  // A returned tile or a reader without strided READ3D needs its own words.
  const auto &input=node.inputs.front();
  // A single-sided materialized matrix may be consumed as two transposed
  // tiles (e.g. a padded probability tile feeding PV). A row offset cannot
  // express this lane permutation. Select the mirrored assembly in Plan.
  const I tile=s.target.throughput().mxm_rows;
  // A time-major [K,2*M] producer supplies two [M,K] MXM operands.
  // Verify the full lane permutation, including every K tile. A plain
  // strided row view cannot express the transpose across the word lanes.
  if (node.matmulLhsJoin && node.pairedMatrixRows && tile==s.target.memory().bytes_per_word &&
      input.shape.size()==2 && input.shape[0]==2*tile && input.shape[1]>tile &&
      input.shape[1]%tile==0 && input.refs.producers().size()==1 && I(input.refs.size())==input.size()) {
    const auto first=input.refs.front();
    const I keys=input.shape[1];
    if (planner.nodes.at(first.node).outputs.at(first.output).shape==V{keys,2*tile} &&
        it!=tileReaders.end() && !it->second.empty() &&
        llvm::all_of(it->second,[&](Key port){return port.second==0 &&
            planner.nodes[port.first].function->hasAttr("ftlpu.tight_serial_schedule");})) {
      bool transpose=true;
      for(I row=0;row<2*tile && transpose;++row)
        for(I t=0;t<keys && transpose;++t)
          transpose=input.refs[row*keys+t].index==t*2*tile+row;
      if(transpose)return "gather_compact_mirrored_region";
    }
  }
  if (node.matmulLhsJoin && node.pairedMatrixRows && tile==s.target.memory().bytes_per_word &&
      input.shape==V{2*tile,tile} && input.refs.producers().size()==1) {
    const auto origin=input.refs.front();
    const auto &source=planner.nodes.at(origin.node);
    if (materializesRegion(source) && source.outputs.at(origin.output).shape==input.shape) {
      bool transposed=true;
      for (I side=0;side<2 && transposed;++side) {
        const I base=input.refs[side*tile*tile].index;
        transposed=base==0 || base==tile*tile;
        for (I row=0;row<tile && transposed;++row)
          for (I lane=0;lane<tile && transposed;++lane)
            transposed=input.refs[(side*tile+row)*tile+lane].index==base+lane*tile+row;
      }
      if (transposed) return "gather_compact_mirrored_region";
    }
  }
  if (node.pairedMatrixRows && !node.matmulLhsJoin && input.refs.producers().size()==1 &&
      input.shape.size()==2 && input.shape[0]==2*s.target.throughput().mxm_rows &&
      input.shape[1]%s.target.memory().bytes_per_word==0) {
    const auto first=input.refs.front();
    const auto &parent=planner.nodes[first.node];
    if (needsMirroredAssembly(parent) && parent.outputs[first.output].shape.size()==2 &&
        parent.outputs[first.output].shape[1]>input.shape[1]) {
      const bool direct=!publicTileSources.count({id,0}) && it!=tileReaders.end() && !it->second.empty() &&
          llvm::all_of(it->second,[&](Key port) {
            const auto &reader=planner.nodes[port.first];
            return reader.module && acceptsPlanarRead(reader,port.second);
          });
      return direct && serialWordView(input,s.target.memory().bytes_per_word) ?
          "read_mirrored_matrix_words" : "gather_compact_mirrored_region";
    }
  }
  // Decide the paired K32 join from its complete logical word view. A
  // repeated tail that cannot be issued by READ3D is assembled once.
  if (node.pairedMatrixRows && input.shape.size()==2 && input.shape[0]==64 &&
      (input.shape[1]==32 || input.shape[1]==64) && input.refs.producers().size()==1 &&
      it!=tileReaders.end() && !it->second.empty() && llvm::all_of(it->second,[&](Key use) {
        const auto &reader=planner.nodes[use.first];
        return use.second<2 && !reader.inputs.empty() && reader.inputs[0].shape==V{64,32} &&
               !kTileDrain({use.first,0}).empty();
      })) {
    const auto first=input.refs.front();
    const Key src{first.node,first.output};
    const auto &producer=planner.nodes[first.node];
    if (canStreamMatmulLhs(id)) return "stream_transpose_words";
    if (producer.module && fixedNativeDrain(src)) {
      const bool direct=node.matmulLhsJoin && !publicTileSources.count({id,0}) &&
          fixedDrainLayout(src)==std::make_pair(std::string("fp16_pair_planar"),std::string("both")) &&
          llvm::all_of(it->second,[&](Key use){return acceptsPlanarRead(planner.nodes[use.first],use.second);});
      if (direct) {
        if (serialWordView(input,32)) return "read_mirrored_matrix_words";
        if (fc::plan::compactMxmRows(input.refs)) return "gather_unique_matrix_rows";
      }
      if (direct || !node.matmulLhsJoin) return "gather_compact_mirrored_region";
    }
  }
  if (it==tileReaders.end() || it->second.empty() || !llvm::all_of(it->second,[&](auto port) {
    auto &reader=planner.nodes[port.first];
    return reader.module && reader.function->hasAttr("ftlpu.tight_serial_schedule");
  })) return {};
  if (canStreamMatmulLhs(id)) return "stream_transpose_words";
  for (auto src:node.inputs[0].refs.producers()) {
    auto ingress=symbolicIngress(src);
    if (!ingress || text(ingress,"hemisphere")=="both") return {};
  }
  return "gather_compact_mirrored_region";
}
// One FP32 factor per token. This is an exact transpose of a single
// physical row with lane replication, not a generic matrix gather.
bool factorWordExpansion(const Node &n) const {
  const I w=s.target.memory().bytes_per_word;
  if(!planner.channelAffine || !n.mirroredJoin || n.module || n.gatheredFifo ||
     n.inputs.size()!=1 || n.outputs.size()!=1 || n.inputs[0].dtype!="f32" ||
     n.inputs[0].shape!=V{w,w} || n.outputs[0].shape!=V{w,w} ||
     n.inputs[0].refs.empty() || n.inputs[0].refs.producers().size()!=1) return false;
  const auto &v=n.inputs[0];
  const auto r=v.refs.front();
  if(r.node<0 || r.output!=0 || planner.nodes.at(r.node).outputs.at(0).shape!=V{1,w})
    return false;
  for(I i=0;i<w*w;++i) if(v.refs[i].index!=i/w)return false;
  return true;
}
bool plannedMirroredMatrix(const Node &node) const {
  return needsMirroredAssembly(node) || !serialMatrixJoin(node).empty() || factorWordExpansion(node);
}
JoinHomes plannedJoinHomes() const {
  JoinHomes homes;
  size_t singleSideCount=0;
  for (I ni=0;ni<I(planner.nodes.size());++ni) {
    const auto &n=planner.nodes[ni];
    if (n.gatheredFifo) {
      for (I out=0;out<I(n.outputs.size());++out)
        homes.emplace(Key{ni,out},std::make_pair("fp16_pair_planar",n.mirroredJoin?"both":"east"));
      continue;
    }
    if (plannedMirroredMatrix(n)) {
      homes.emplace(Key{ni,0},std::make_pair(n.partitionQueryIngress ?
          "token_partition_east_first_planar":factorWordExpansion(n)?"fp32_quad_planar":"fp16_pair_planar","both"));
      continue;
    }
    if (!materializesRegion(n)) continue;
    const auto &t=n.outputs.front();
    const bool packed=t.shape.back()%s.target.memory().bytes_per_word==0;
    const auto kind=t.dtype=="f32" ? (packed?"fp32_quad_planar":"fp32_scalar_broadcast_planar") :
                                     (packed?"fp16_pair_planar":"fp16_scalar_broadcast_planar");
    const char *side=singleSideCount++%2?"east":"west";
    homes.emplace(Key{ni,0},std::make_pair(kind,side));
  }
  return homes;
}

mlir::DictionaryAttr symbolicIngress(Key key) const {
  if (key.first<0 || key.first>=I(planner.nodes.size())) return {};
  const auto &node=planner.nodes[key.first];
  if (key.second || node.module || node.videoGather || node.inputs.empty()) return {};
  const auto &value=node.inputs.front();
  const I word=s.target.memory().bytes_per_word;
  if (!value.external() || value.shape.size()!=2 ||
      (value.shape[1]%word && !(node.mirroredJoin && (value.shape[1]<word || value.dtype=="bf16")))) return {};
  // An immutable mirrored FP32 table has one four-plane word per group.
  // A one-row table can select a single-side capacity fallback.
  const bool fp32Table=value.dtype=="f32" && (value.shape[0]>1 || node.mirroredJoin) && !node.partitionQueryIngress &&
      (node.mirroredJoin || value.size()/word<=s.target.memory().sram_depth_rows/2);
  if (value.dtype!="bf16" && !fp32Table) return {};
  bool retained=false;
  auto policy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.native_output_pieces");
  if (node.headIngressArgument<0 && policy && policy.getValue())
    for (const auto &result:finals) {
      if (result.dtype!="bf16") continue;
      auto owners=result.refs.producers();
      if (owners.size()>1 && llvm::is_contained(owners,key)) { retained=true; break; }
    }
  auto shape=node.replicatedBf16Words ?
      fc::plan::PlanarIngress{"fp16_scalar_broadcast_planar","west",1,value.size()} :
      fp32Table ? fc::plan::PlanarIngress{"fp32_quad_planar",
      node.mirroredJoin?"both":node.headIngressArgument>=0 && !node.headIngressWest?"east":"west",
      1,value.shape[0]*((value.shape[1]+word-1)/word)} :
      fc::plan::planBf16Ingress(value.shape[0],((value.shape[1]+word-1)/word)*word,word,s.target.memory().sram_depth_rows,
      node.mirroredJoin,planner.eastPanelIngress.count(key.first) ||
      (node.headIngressArgument>=0 && !node.headIngressWest),node.partitionQueryIngress,retained);
  // Resolve a single physical owner before assigning addresses. The
  // external source of a direct FIFO needs one local copy even when the
  // *transposed result* has readers on both sides. K can also share its
  // word among all queries whose MXM activation port is on that side.
  // Do not feed the layout query back through fifoReadSide here.
  if(!node.replicatedBf16Words && planner.panelQueryPipeline && planner.paddedPanelKeyWords &&
     node.mirroredJoin && node.headIngressArgument<0 && !node.partitionQueryIngress &&
     !projectedColumnProducts() && !retained && !publicTileSources.count(key) &&
     fc::target::NativeProjectionTiming::fits(s.target) &&
     value.dtype=="bf16" && value.shape[1]>0 && value.shape[1]<=word && shape.wordGroups==1 && shape.rowsPerGroup==value.shape[0]) {
    const auto users=tileReaders.find(key);
    const bool fifoSource=value.shape[1]<word && value.sourceContiguous &&
        node.outputs.size()==1 && node.outputs.front().shape==value.shape;
    const bool keySource=value.shape[1]==word && !value.sourceContiguous &&
        !value.sourceView.empty();
    std::string owner;
    if(users!=tileReaders.end() && !users->second.empty() &&
       llvm::all_of(users->second,[&](Key port) {
         const auto &n=planner.nodes.at(port.first);
         if(fifoSource) {
           if(port.second!=0 || !n.gatheredFifo || n.inputs.empty() ||
              n.inputs.front().shape!=value.shape || n.inputs.front().refs.empty())return false;
           const auto &refs=n.inputs.front().refs;
           auto r=refs.front();
           if(r.node!=key.first || r.output || r.index || !refs.isWholeProducer(r,value.size()))
             return false;
           // Alternate independent complete words across local FIFO
           // engines. Tail rows and explicit padding sources keep their
           // original capture side. For a local consumer, the far-side
           // word reaches the original output through the passive SR.
           const I stride=word*value.shape[1];
           const bool second=n.inputs.size()==1 &&
               value.shape[0]==word && value.sourceOffset%stride==0 &&
               (value.sourceOffset/stride)%2==1;
           owner=second?"west":"east";
           return true;
         }
         if(!keySource || port.second || !n.planarBf16Product || n.inputs.size()!=2 ||
            n.outputs.front().dtype!="f32" || n.inputs.front().refs.producers().size()!=1 ||
            graphNativeReadPort(n,0)!="read_mxm_fifo_words" ||
            graphNativeReadPort(n,1)!="read_mxm_fifo_words")return false;
         const auto side=fixedDrainLayout({port.first,0}).second;
         if(owner.empty())owner=side;
         return owner==side && (side=="east" || side=="west");
       })) shape.hemisphere=owner=="west"?"west":"east";
  }
  mlir::Builder b(&s.context);
  return b.getDictionaryAttr({b.getNamedAttr("layout",b.getStringAttr(shape.layout)),
      b.getNamedAttr("hemisphere",b.getStringAttr(shape.hemisphere)),
      b.getNamedAttr("word_groups",b.getI64IntegerAttr(shape.wordGroups)),
      b.getNamedAttr("rows_per_group",b.getI64IntegerAttr(shape.rowsPerGroup))});
}

bool rotaryResult(Key key) const {
  const auto &node=planner.nodes[key.first];
  return node.planarRotaryDim && node.outputs.at(key.second).dtype=="bf16";
}
void indexPackedChains(I n) {
  const auto &node=planner.nodes[n];
  const auto &x=node.inputs[0],&y=node.inputs[1];
  const I w=s.target.memory().bytes_per_word, rows=x.shape[0];
  const auto stream=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
  if(!stream || !stream.getValue() || !planner.policies.get("ftlpu.vxm_rne_boundaries") ||
     w!=32 || node.outputs[0].dtype!="bf16" || y.shape!=V{rows,1} ||
     tileReaders.count({n,0}) || !publicTileSources.count({n,0}) ||
     y.refs.producers().size()!=1 || x.refs.producers().size()<2)return;
  const auto scalar=y.refs.front();
  const Key coeff{scalar.node,scalar.output};
  const auto &writer=planner.nodes.at(scalar.node);
  if(!writer.module || !writer.function->hasAttr("ftlpu.vector_scalar_layout") ||
     writer.outputs.size()!=1 || writer.outputs[0].shape!=y.shape ||
     tileReaders.at(coeff).size()!=1 || publicTileSources.count(coeff))return;
  auto func=writer.function;
  auto ops=func.getOps<fc::kernel::VectorAluOp>();
  if(!llvm::hasSingleElement(ops))return;
  auto broadcast=*ops.begin();
  if(broadcast.getReduce() || !broadcast.getUseImmediate() ||
     broadcast.getKind()!="multiply" || broadcast.getImmediate().convertToFloat()!=1.f)return;
  for(I i=0;i<rows;++i)if(y.refs[i].index!=i)return;
  const I blocks=x.shape[1]/w;
  for(I lanes:{4,2}) {
    if(blocks%lanes || rows%(2*lanes) || rows/2/lanes<4 ||
       rows/2*blocks/lanes>1023 || s.target.memory().slices_per_hemisphere<12*lanes)continue;
    PackedChains spec{lanes,coeff,{}};
    bool valid=true;
    for(I b=0;b<blocks && valid;++b)for(I r=0;r<rows;++r) {
      auto ref=x.refs[r*x.shape[1]+w*b];
      Key key{ref.node,ref.output};
      const I lane=b/(blocks/lanes);
      auto it=spec.columns.emplace(key,lane).first;
      if(it->second!=lane || tileReaders.at(key).size()!=1 || publicTileSources.count(key) ||
         planner.nodes.at(ref.node).outputs[ref.output].shape!=V{rows,w}) {valid=false;break;}
    }
    if(!valid || spec.columns.size()!=size_t(blocks))continue;
    for(auto [key,lane]:spec.columns)packedChainUsers[key]=n;
    packedChainUsers[coeff]=n;
    packedChains.emplace(n,std::move(spec));
    break;
  }
}

void indexPairedWindows() {
  auto each=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
  if(!each || !each.getValue() || !planner.policies.get("ftlpu.vxm_rne_boundaries") ||
     s.target.memory().slices_per_hemisphere<48 || s.target.throughput().vxm_alus!=16)return;
  for(I n=0;n<I(planner.nodes.size());++n) {
    auto match=fc::plan::analyzePairedWindow(planner.nodes,tileReaders,publicTileSources,n,
                                          s.target.memory().bytes_per_word);
    if(!match)continue;
    auto &p=*match;
    bool native=true;
    for(auto key:p.scores) {
      auto [layout,side]=fixedDrainLayout(key);
      native &= key.second==0 && layout=="token_partition_planar" && side=="both";
    }
    for(auto [user,port]:tileReaders.at({p.transpose,0})) {
      auto &reader=planner.nodes[user];
      if(reader.inputSlots.size()!=2 || reader.inputSlots[1].size()!=1) {native=false;break;}
      auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(reader.inputSlots[1][0].op);
      if(!op || op.getKind()!="head_matmul")native=false;
    }
    if(!native)continue;
    for(auto [i,key]:llvm::enumerate(p.scores))scoreStripe[key]=I(i);
    for(I i:{p.scale,p.maximum,p.shifted,p.sum,p.cast}) {
      auto &v=planner.nodes[i];
      // MXM deposits column zero on west. Each VXM pass crosses the centre.
      v.pairedColumnReader^=1;
      v.function->setAttr("ftlpu.paired_column_reader",s.b.getI64IntegerAttr(v.pairedColumnReader));
      windowOwner[i]=n;
    }
    planner.nodes[p.cast].replicateColumns=false;
    windowOwner[p.peak]=windowOwner[p.transpose]=n;
    for(I parent:{p.peak,p.sum})
      if(auto users=tileReaders.find({parent,0});users!=tileReaders.end())
        for(auto [reader,port]:users->second)
          if(!windowOwner.count(reader))windowAuxiliary[reader]=n;
    pairedWindows.emplace(n,std::move(p));
  }
}

mlir::DictionaryAttr windowPort(I node) {
  if(!windowOwner.count(node))return {};
  const auto &p=pairedWindows.at(windowOwner.at(node));
  mlir::NamedAttrList attrs;
  // A lookahead score group can run while the previous context still
  // drains FP32 on the upper SRs. Keep the upper VXM input ports free.
  const bool lookahead=node==p.scale && p.scores.size()==4 && p.scores.back().first+1<node;
  const I lanes=node==p.shifted || lookahead ? 2 :
      node==p.scale || node==p.cast ? I(p.scores.size()) : 1;
  if(node==p.maximum)attrs.set("max_inputs_per_issue",s.b.getI64IntegerAttr(2));
  attrs.set("stripes",s.b.getI64IntegerAttr(p.scores.size()));
  attrs.set("chains",s.b.getI64IntegerAttr(lanes));
  attrs.set("stripe_rows",s.b.getI64IntegerAttr(s.target.memory().bytes_per_word));
  attrs.set("role",s.b.getStringAttr(node==p.transpose?"local_transpose":
    node==p.peak?"broadcast_tap":node==p.shifted?"staggered_exp":
    node==p.scale?"direct_score_scale":node==p.cast?"local_rne":
    node==p.maximum?"pair_max_feedback":"ordered_reduction"));
  return attrs.getDictionary(&s.context);
}

void indexTileReaders() {
  for (I n=0;n<I(planner.nodes.size());++n) indexPackedUpdate(n);
  for (I n=0;n<I(planner.nodes.size());++n)
    for (auto [i,operand]:llvm::enumerate(planner.nodes[n].inputs))
      for (auto src:operand.refs.producers()) tileReaders[src].emplace_back(n,I(i));
  for (I i:externalOutputs)
    for (auto src:finals[i].refs.producers()) publicTileSources.insert(src);
  for(auto &[n,sides]:packedResultSides)indexPackedChains(n);
  indexPairedWindows();

  // The two independent columns leave the vector unit on opposite
  // sides. Keep them there when one full paired operand consumes the
  // same two row ranges locally. A public value, a slice or another
  // reader still requires both copies. Recheck this on Plan replay.
  std::set<Key> materializedSources;
  for (const auto &value : finals)
    for (auto source : value.refs.producers()) materializedSources.insert(source);
  for (const auto &n : planner.nodes)
    if (n.materializedView)
      for (auto source : n.materializedView->refs.producers())
        materializedSources.insert(source);
  for (const auto &[key,uses] : tileReaders) {
    if (uses.size()!=1 || key.second || publicTileSources.count(key) || materializedSources.count(key)) continue;
    auto &writer=planner.nodes.at(key.first);
    if (!writer.replicateColumns || writer.pairedColumnReader<0 ||
        writer.outputs.size()!=1 || writer.outputs.front().dtype!="bf16" ||
        writer.projectionPageSum || writer.deviceTaskDrain || !writer.function) continue;
    const auto [ni,port]=uses.front();
    const auto &consumer=planner.nodes.at(ni);
    if (ni<=key.first || port!=0 || consumer.inputs.size()!=2 ||
        consumer.pairedColumnReader!=(writer.pairedColumnReader^1) ||
        consumer.projectionPageSum || consumer.materializedView || !consumer.function ||
        !consumer.function->hasAttr("ftlpu.vector_independent_ports")) continue;
    const auto &operand=consumer.inputs.front();
    const auto &shape=writer.outputs.front().shape;
    if (operand.shape!=shape || shape.size()!=2 ||
        shape[1]!=2*s.target.memory().bytes_per_word || operand.refs.empty()) continue;
    const auto ref=operand.refs.front();
    if (ref.node!=key.first || ref.output || ref.index ||
        !operand.refs.isWholeProducer(ref,operand.size()) ||
        tilePortContract(ni,port)!="read_whole_bf16_operand") continue;
    bool drained=false;
    for (I i=key.first;i<ni;++i)
      if (planner.nodes[i].deviceTaskDrain) {drained=true;break;}
    if (!drained) {
      localColumnInputs.emplace(Key{ni,port},key);
      writer.replicateColumns=false;
    }
  }
}

llvm::StringRef mirroredIdentityContract(const Node &node) const {
  if (!node.mirroredJoin || node.inputs.size()!=1 || node.outputs.size()!=1) return {};
  const auto &v=node.inputs[0];
  const I lanes=s.target.memory().bytes_per_word;
  if (v.dtype!="bf16" || v.shape.size()!=2 || v.shape[1]!=lanes || v.shape[0]<=2*lanes ||
      v.refs.empty() || node.outputs[0].refs.empty()) return {};
  const auto r=v.refs.front();
  if (r.node<0 || r.index!=0 || !v.refs.isWholeProducer(r,v.size())) return {};
  const auto &src=planner.nodes.at(r.node);
  if (src.outputs.at(r.output).shape!=v.shape || !fixedNativeDrain({r.node,r.output}) ||
      fixedDrainLayout({r.node,r.output})!=std::make_pair(std::string("fp16_pair_planar"),std::string("both"))) return {};
  const Key self{node.outputs[0].refs.front().node,0};
  auto uses=tileReaders.find(self);
  if (uses==tileReaders.end() || publicTileSources.count(self)) return {};
  for (const auto &[user,port]:uses->second) {
    const auto &reader=planner.nodes[user];
    if (!reader.module || !acceptsPlanarRead(reader,port)) return "gather_compact_mirrored_region";
  }
  return "read_mirrored_region_view";
}

// A matrix assembled from complete transposed tiles can use one FIFO train.
// Check every logical element before asking for independent MEM queues.
// A mirrored join may omit its unused half only if every reader is the
// local IW port of a paired contraction, with identical row ownership.
bool pairedFifoRows(const Node &node) const {
  const I w=ftlpu::sxm_fifo::width;
  if(!node.pairedMatrixRows || node.matmulLhsJoin || node.outputs.size()!=1 ||
     node.outputs[0].refs.empty() || pairedWindows.empty())return false;
  const auto &shape=node.outputs[0].shape;
  const Key self{node.outputs[0].refs.front().node,0};
  auto uses=tileReaders.find(self);
  if(shape.size()!=2 || shape[0]!=2*w || shape[1]<=w || shape[1]%w ||
     uses==tileReaders.end() || uses->second.empty() || publicTileSources.count(self))return false;
  const I depth=shape[1];
  for(auto [reader,operand]:uses->second) {
    const auto &op=planner.nodes.at(reader);
    if(operand!=1 || op.inputs.size()!=2 || op.inputs[0].refs.empty() ||
       op.inputs[0].shape!=shape || op.inputs[1].shape!=V{2*depth,w} ||
       op.inputs[1].dtype!="bf16" || kTileDrain({reader,0}).empty())return false;
    auto lhs=op.inputs[0].refs.front().node;
    auto owner=windowOwner.find(lhs);
    if(owner==windowOwner.end() || pairedWindows.at(owner->second).transpose!=lhs)return false;
    const auto &rhs=op.inputs[1];
    if(!serialMxmColumns(rhs,depth))return false;
    for(I i=0;i<rhs.size();++i) {
      auto ref=rhs.refs[i];
      if(ref.node!=self.first || ref.output!=0 ||
         ref.index!=(i/(depth*w)*w+i%w)*depth+i/w%depth)return false;
    }
  }
  return true;
}

bool mirroredFifoTiles(const Tensor &v) const {
  const auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto resident=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
  const I w=ftlpu::sxm_fifo::width;
  if(!wide || !wide.getValue() || !resident || !resident.getValue() ||
     s.target.memory().bytes_per_word!=w || w!=32 || v.dtype!="bf16" ||
     v.shape.size()!=2 || v.shape[1]%w || v.shape[0]%w || v.size()<=w*w ||
     I(v.refs.size())!=v.size() || v.refs.producers().size()<2)return false;
  for(I row=0;row<v.shape[0];row+=w)for(I col=0;col<v.shape[1];col+=w) {
    const I base=row*v.shape[1]+col;
    const auto a=v.refs[base];
    if(a.node<0 || a.index<0 || a.index%w)return false;
    const auto &source=planner.nodes.at(a.node);
    const auto &x=source.outputs.at(a.output);
    if(!source.mirroredJoin || !needsMirroredAssembly(source) ||
       x.shape.size()!=2 || x.dtype!="bf16" || x.shape[1]<=0 || x.shape[1]%w ||
       x.shape[0]%w || a.index/x.shape[1]+w>x.shape[0])return false;
    for(I i=0;i<w*w;++i) {
      const auto ref=v.refs[base+(i/w)*v.shape[1]+i%w];
      if(ref.node!=a.node || ref.output!=a.output ||
         ref.index!=a.index+(i%w)*x.shape[1]+i/w)return false;
    }
  }
  return true;
}

llvm::StringRef graphNativeReadPort(const Node &node, I input) const {
  if (node.module) return {};
  if (node.gatheredFifo && input==1) return "read_fifo_padding_row";
  if (node.planarBf16Product) {
    const auto &v=node.inputs.at(input);
    const I width=s.target.memory().bytes_per_word;
    if (v.shape.size()==2 && v.shape[1]==width && v.dtype=="bf16" && !v.refs.empty() &&
        llvm::all_of(v.refs.producers(),[&](Key src) {
          if (src.first<0) return false;
          const auto &writer=planner.nodes.at(src.first);
          if (writer.gatheredFifo) return writer.outputs.at(src.second).shape[1]==width;
          // Reuse the existing complete-word MXM read contract, including
          // its physical placement and per-lane checks, only for whole
          // externally padded K panels in K * Q^T.
          if (!planner.paddedPanelKeyWords || input || node.inputs.size()!=2 ||
              node.outputs.size()!=1 || node.outputs[0].dtype!="f32" || src.second ||
              writer.module || !writer.mirroredJoin || writer.partitionQueryIngress ||
              writer.inputs.size()!=1 || writer.outputs.size()!=1 ||
              writer.outputs[0].shape!=v.shape || !v.refs.isWholeProducer({src.first,0,0},v.size()))
            return false;
          const auto &image=writer.inputs.front();
          return planner.isArgument(image) && image.dtype=="bf16" && image.shape==v.shape &&
                 !image.sourceContiguous && !image.sourceView.empty();
        }) && fc::plan::selectsCompleteProducerWords(v.refs,width))
      return "read_mxm_fifo_words";
    return "gather_mxm_operand_words";
  }
  if (auto contract=serialMatrixJoin(node); !contract.empty()) return contract;
  if (auto contract=mirroredIdentityContract(node); !contract.empty()) return contract;
  if (needsMirroredAssembly(node)) {
    if(mirroredFifoTiles(node.inputs[0]))
      return pairedFifoRows(node)?"gather_paired_fifo_rows":"gather_mirrored_fifo_tiles";
    return "gather_mirrored_word_matrix";
  }
  if (materializesRegion(node) || factorWordExpansion(node)) return "gather_logical_region";
  // The rotary kernel reads each complete BF16 word from the producer at its
  // saved relative offset. Its second port reads the shared coefficient table.
  if (node.planarRotaryDim)
    return input==0 ? "read_rotary_source_words" : "read_rotary_phase";
  if (node.projectionBias)
    return input==0 ? "read_accumulator_columns" : "read_mirrored_bias";
  if (node.planarNormEpsilon>0) {
    if (input==0) return "read_normalization_feature_words";
    if (input==I(node.inputs.size())-1) return "read_normalization_gain";
    if (node.rotaryEpilogueHeadDim && input==1) return "read_rotary_phase";
  }
  return {};
}
void requireGraphNativeReadPorts(I index) const {
  const auto &node=planner.nodes[index];
  for (I i=0; i<I(node.inputs.size()); ++i) {
    auto role=graphNativeReadPort(node,i);
    if (role.empty() || node.inputs[i].external()) continue;
    auto found=graphNativeReadPorts.find({index,i});
    if (found==graphNativeReadPorts.end() || llvm::StringRef(found->second)!=role)
      throw std::runtime_error("missing Plan read port "+role.str()+" at "+node.name);
  }
}
// Choose an operand contract from its complete producer region and consumer port.
bool consecutiveFlashKv(I n,I i) const {
  if (!n || (i!=1 && i!=2)) return false;
  const auto &before=planner.nodes[n-1], &after=planner.nodes[n];
  if (before.in.size()<=size_t(i) || before.inputSlots.size()<=size_t(i) ||
      before.inputs.size()<=size_t(i) || !before.in[i] || before.inputs[i].refs.empty() ||
      before.inputSlots[i].size()!=1 || after.inputSlots[i].size()!=1) return false;
  auto first=llvm::dyn_cast<fc::kernel::AttentionCoreOp>(before.inputSlots[i][0].op);
  auto second=llvm::dyn_cast<fc::kernel::AttentionCoreOp>(after.inputSlots[i][0].op);
  if (!first || !second || first.getConfig()!=second.getConfig() ||
      before.in[i].get("dense_attention_role")!=after.in[i].get("dense_attention_role")) return false;
  const auto &a=before.inputs[i], &b=after.inputs[i];
  return a.shape==b.shape && a.dtype==b.dtype && fc::plan::sameFlashKvView(a.refs,b.refs);
}

llvm::StringRef flashReadContract(I n,I i) const {
  const auto &node=planner.nodes[n];
  if (i>2 || node.inputSlots[i].size()!=1 || !node.in[i] ||
      !llvm::isa<fc::kernel::AttentionCoreOp>(node.inputSlots[i][0].op)) return {};
  const auto &v=node.inputs[i];
  const I word=s.target.memory().bytes_per_word;
  if (v.dtype!="bf16" || word!=32 || v.shape.size()!=2 || v.shape[0]!=word ||
      v.shape[1]%word || v.refs.size()!=size_t(v.size())) return {};
  const auto role=node.in[i].getAs<mlir::StringAttr>("dense_attention_role");
  if (!role) return {};
  if ((i==1 || i==2) && role.getValue()==fc::plan::flashKvLayout(i).role)
    return consecutiveFlashKv(n,i) ? "read_resident_flash_kv" : "gather_flash_kv_tile";
  if (i!=0 || role.getValue()!="flash_query") return {};
  // A plain ingress has no alternating Q-head owner. Prepare the native
  // Flash Q tile once from its saved element runs.
  if (llvm::all_of(v.refs.producers(),[&](Key key){return bool(symbolicIngress(key));}))
    return "gather_flash_query_tile";
  // Only these native writers prove row-major channel words with a known
  // owner before placement. Other producer layouts use their existing ABI.
  return fc::plan::planFlashQueryRead(v.refs,word,[&](Key key) {
    if (key.first<0) return false;
    auto owner=projectionWordOwner(key);
    return owner && (text(owner,"kind")=="alternating_channel_words" || text(owner,"kind")=="rotary_result_side");
  });
} // -1 prepares a tile, otherwise the previous reader holds it

bool readsMxmRhsSegments(const Node &node,I i) const {
  if (i!=1 || node.inputSlots[i].size()!=1) return false;
  auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[i][0].op);
  if (!op || op.getKind()!="head_matmul" || node.inputs.size()<2) return false;
  auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
  const I k=op.getLhs().getType().getDimSize(1), lanes=s.target.memory().bytes_per_word;
  const auto &v=node.inputs[i];
  if (!precision || precision.getValue()!="bf16" || lanes!=32 || k<=lanes || k%lanes ||
      v.shape!=V{2*k,lanes} || v.dtype!="bf16" || v.refs.size()!=size_t(v.size())) return false;
  for (const auto &[src,runs]:elementRuns(v)) {
    const auto &writer=planner.nodes.at(src.first);
    const auto &out=writer.outputs.at(src.second);
    if (!writer.mirroredJoin || out.dtype!="bf16" || out.shape.size()!=2 || out.shape[1]!=lanes)
      return false;
    for (size_t at=0;at<runs.size();at+=4)
      if (!fc::plan::isMxmRhsRun(llvm::ArrayRef<I>(runs).slice(at,4),lanes)) return false;
  }
  return true;
}

llvm::StringRef sourceReadContract(llvm::StringRef port,Key source) const {
  if (port=="gather_projection_peer_words" && text(projectionWordOwner(source),"kind")=="mirrored_channel_words")
    return "read_mirrored_projection_words";
  return port;
}
std::optional<ReadPlan> serialWordView(const Tensor &operand,I lanes) const {
  const auto first=operand.refs.front();
  const auto &source=planner.nodes[first.node].outputs[first.output];
  std::string reason;
  return planarReadForRefs(operand,lanes,source.shape[0]*((source.shape[1]+lanes-1)/lanes),
                           std::nullopt,reason);
}
std::optional<ReadPlan> partitionedMxmColumns(const Tensor &matrix,Ref first,I k,I words) const {
  const auto &producer=planner.nodes[first.node].outputs[first.output];
  if (producer.shape.size()!=2) return {};
  return fc::plan::partitionedWeightColumns(matrix.refs,k,32,producer.shape[0],producer.shape[1],words);
}
std::optional<ReadPlan> serialMxmColumns(const Tensor &rhs,I k) const {
  if (rhs.refs.producers().size()!=1) return {};
  if (k==32 && (rhs.shape==V{64,32} || rhs.shape==V{64,64}))
    return serialWordView(planner.columnWords32(rhs),32);
  if (rhs.shape!=V{2*k,32} || k<=32 || k%32) return {};
  auto matrix=planner.pairedMatrixTranspose(rhs);
  const auto first=rhs.refs.front();
  const auto &writer=planner.nodes[first.node];
  auto columns=writer.partitionQueryIngress ?
      partitionedMxmColumns(matrix,first,k,writer.outputs[first.output].size()/64) :
      serialWordView(matrix,32);
  if (!columns || !fc::analysis::slicePlanarRows(*columns,0,32) ||
      !fc::analysis::slicePlanarRows(*columns,32,32)) return {};
  return columns;
}
mlir::DictionaryAttr serialVectorQueueContract(const Node &node,I operand,llvm::StringRef contract) const {
  if (contract!="read_serial_vector_words") return {};
  mlir::Builder b(&s.context);
  const auto peers=concurrentReadPorts(node,operand);
  // The reader cannot move an immutable external operand after ingress.
  // Reserve its queue when placing the producer, even if the graph fits
  // without a tight-memory retry. Disjoint rows do not add a read port.
  if (!tightFitMemory && !llvm::any_of(peers,[&](I i){return node.inputs[i].external();}))
    return {};
  return b.getDictionaryAttr({
    b.getNamedAttr("distinct_from_inputs",b.getDenseI64ArrayAttr(peers)),
    b.getNamedAttr("exclude_chain_temporaries",b.getUnitAttr())});
}
mlir::DictionaryAttr serialReadGeometry(const Node &node,I i,llvm::StringRef contract) const {
  std::optional<ReadPlan> view;
  if (contract=="read_serial_vector_words") {
    auto layout=text(node.in[i],"kind");
    I lanes=llvm::StringRef(layout).contains("scalar_broadcast")?1:s.target.memory().bytes_per_word;
    view=serialWordView(node.inputs[i],lanes);
  } else if (contract=="read_mirrored_matrix_words")
    view=serialWordView(node.inputs[i],s.target.memory().bytes_per_word);
  else if (contract=="gather_unique_matrix_rows")
    view=fc::plan::compactMxmRows(node.inputs[i].refs);
  else if (contract=="read_mxm_weight_columns")
    view=serialMxmColumns(node.inputs[i],node.inputs.front().shape[1]);
  if (!view) return {};
  mlir::Builder b(&s.context);
  return fc::analysis::encodePlanarRead(b,*view);
}
// A capture uses one SXM for the whole rectangle. Each beat reads a
// contiguous word from one producer, with all non-mirrored words on the
// same side. Resolve the side from logical ownership before MEM placement.
int fifoReadSide(const Tensor &value, int mirroredSide=0) const {
  const I word=s.target.memory().bytes_per_word;
  if (value.shape.size()!=2 || value.dtype!="bf16" || value.refs.empty()) return -1;
  const I cols=value.shape[1];
  int side=-1;
  for (I row=0;row<value.shape[0];++row) {
    const auto first=value.refs[row*cols];
    if (first.node<0) return -1;
    const Key source{first.node,first.output};
    const auto &writer=planner.nodes.at(first.node);
    const auto &shape=writer.outputs.at(first.output).shape;
    if (shape.size()!=2) return -1;
    std::pair<std::string,std::string> home;
    if (writer.pairedPageSum) home={"fp16_hemisphere_pair_planar","both"};
    else if (writer.gatheredFifo) home={"fp16_pair_planar",writer.mirroredJoin?"both":"east"};
    else if (auto ingress=symbolicIngress(source); ingress && field(ingress,"word_groups")==1)
      home={text(ingress,"layout"),text(ingress,"hemisphere")};
    else if (fixedNativeDrain(source)) home=fixedDrainLayout(source);
    else return -1;
    if (home.first=="token_partition_planar" && packedResultSides.count(first.node)) {
      if (!fc::plan::fifoWordView(value.refs,row*cols,cols,shape[0],shape[1],word,false,-1))
        return -1;
      const I owner=packedResultSides.at(first.node).at(first.index/shape[1]);
      if (side>=0 && side!=owner) return -1;
      side=owner;
      continue;
    }
    const bool paired=home.first=="fp16_hemisphere_pair_planar";
    if ((!paired && home.first!="fp16_pair_planar") ||
        (home.second!="both" && home.second!="east" && home.second!="west")) return -1;
    auto capture=fc::plan::fifoWordView(value.refs,row*cols,cols,shape[0],shape[1],word,
        paired,home.second=="both"?-1:int(home.second=="west"));
    if (!capture || (side>=0 && capture->side>=0 && capture->side!=side)) return -1;
    if (capture->side>=0) side=capture->side;
  }
  return side<0?mirroredSide:side;
}
// The input contract depends on physical words and ownership. Scalar
// weight scales do not change the lane order of a BF16 activation.
llvm::StringRef planarOperandContract(I n,I i) const {
  const auto &node=planner.nodes[n];
  if (!node.module || node.inputSlots[i].empty() || !node.in[i]) return {};
  const auto &v=node.inputs[i];
  const I word=s.target.memory().bytes_per_word;
  if (v.external() || v.dtype!="bf16" || v.shape.size()!=2 ||
      I(v.refs.size())!=v.size()) return {};
  auto reader=node.inputSlots[i][0].op;
  bool projection=i==0 && llvm::isa<fc::tensor::ProjectionTaskOp,fc::kernel::MatmulOp>(reader);
  bool vector=llvm::all_of(node.inputSlots[i],[](const auto &slot) {
    return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
  });
  const bool conv=i==0 && llvm::isa<fc::kernel::DepthwiseConv1DOp,fc::tensor::DepthwiseConv1DTaskOp>(reader)
                  && text(node.in[i],"kind")=="fp16_pair_planar";
  if (!projection && !vector && !conv) return {};
  if (conv && node.replicatedBf16Words) {
    // A scalar ingress word already contains all copies of its BF16 lane.
    // Prove the whole word on every source edge, including history joins.
    if (word<=0 || v.shape[1]%word || wordPlaneCount(node.in[i])!=2) return {};
    for (const auto key:v.refs.producers()) {
      if (key.first<0 || key.first>=n || key.second!=0 ||
          !planner.nodes[key.first].replicatedBf16Words) return {};
      auto home=symbolicIngress(key);
      if (!home || text(home,"layout")!="fp16_scalar_broadcast_planar" ||
          field(home,"word_groups")!=1) return {};
    }
    for (I j=0;j<v.size();j+=word) {
      const auto first=v.refs[j];
      if (first.index<0 || first.index>=planner.nodes[first.node].outputs[0].size()) return {};
      for (I lane=1;lane<word;++lane) {
        const auto ref=v.refs[j+lane];
        if (ref.node!=first.node || ref.output!=first.output || ref.index!=first.index) return {};
      }
    }
    return "gather_operand_planes";
  }
  if (!conv && (word!=32 || v.shape[1]%word)) return {};
  if (conv && (v.shape[1]%word || llvm::any_of(v.refs.producers(),[&](Key src) {
        return src.first>=0 && planner.nodes[src.first].outputs[src.second].shape.back()%word;
      }))) {
    // A history concatenation can move the complete physical row
    // including its padding. Never treat a column slice as a full row.
    const I width=v.shape[1];
    for (I j=0;j<v.size();j+=width) {
      for (I c=0;c<width;c+=word) {
        auto a=v.refs[j+c];
        if (a.node<0 || a.node>=n) return {};
        const auto &owner=planner.nodes.at(a.node);
        const I span=owner.outputs.at(a.output).shape.back();
        const I valid=std::min(width-c,word);
        if ((!owner.mirroredJoin && !owner.planarBf16Product) ||
            a.index%span%word || a.index%span+valid>span) return {};
        for (I k=1;k<valid;++k) {
          const auto lane=v.refs[j+c+k];
          if (lane.node!=a.node || lane.output!=a.output || lane.index!=a.index+k) return {};
        }
      }
    }
    return "gather_operand_planes";
  }
  bool partitioned=false;
  for (auto key:v.refs.producers()) {
    if(key.first<0 || key.first>=n)return {};
    const auto &src=planner.nodes.at(key.first);
    if (src.gatheredFifo && src.mirroredJoin) continue;
    if (conv && src.planarBf16Product && src.outputs.at(key.second).shape[1]==word) continue;
    if (conv && src.inputs.size()==1 && src.inputs.front().external() && src.outputs.size()==1 &&
        src.outputs.front().dtype=="bf16" && src.outputs.front().shape.size()==2 &&
        src.outputs.front().shape.back()%word==0) continue;
    if (!src.module || key.second>=I(src.out.size()) || !src.out[key.second])return {};
    auto [layout,side]=fixedDrainLayout(key);
    if(layout=="token_partition_planar" || layout=="token_partition_east_first_planar")
      partitioned=true;
    else if(layout!="fp16_pair_planar" && layout!="fp16_hemisphere_pair_planar")return {};
  }
  for (I j=0;j<v.size();j+=word)
    if (!fc::plan::isAlignedChannelWord(v.refs,j,word)) return {};
  if (projection) return "gather_projection_activation_words";
  return partitioned ? "gather_partitioned_vector" : "gather_operand_planes";
}

llvm::StringRef tilePortContract(I n,I i,bool allowProjectionDirect=true,bool allowFifoIdentity=true,
                                 bool allowReductionDirect=true,bool mirrorKey=true) const {
  if(i==0 && pairedWindows.count(n))return "read_local_score_stripes";
  if (i==0 && planner.nodes[n].gatheredFifo) {
    const auto &capture=planner.nodes[n];
    // Each complete probability word is mirrored. Route the second
    // lane of a pair through the other FIFO, but keep a saved east
    // contract verbatim. Do not infer a second owner from shape alone.
    const bool westProbability=mirrorKey && planner.scoreLookahead && [&] {
      const I word=s.target.memory().bytes_per_word;
      auto probability=[&](I id) {
        const auto &f=planner.nodes[id];
        if(!f.gatheredFifo || !f.mirroredJoin || f.inputs.size()!=1 ||
           f.inputs[0].dtype!="bf16" || f.inputs[0].shape!=V{word,word} ||
           f.inputs[0].refs.empty())return false;
        auto ref=f.inputs[0].refs.front();
        if(ref.node<0 || ref.node!=id-1 || ref.output || ref.index ||
           !f.inputs[0].refs.isWholeProducer(ref,word*word))return false;
        const auto &producer=planner.nodes[ref.node];
        return producer.function && producer.function->hasAttr("ftlpu.column_compact_issue");
      };
      if(!probability(n))return false;
      I ordinal=0;
      for(I id=n-1;id>=0 && !planner.nodes[id].planarBf16Product;--id)
        if(probability(id))++ordinal;
      return ordinal%2==1;
    }();
    const bool otherNormSide=mirrorKey && planner.pairedNormInputs && capture.mirroredJoin &&
        (std::count_if(planner.nodes.begin(),planner.nodes.begin()+n,
                       [](const auto &entry){return entry.gatheredFifo;})%2);
    const bool west=otherNormSide || westProbability || (mirrorKey && preferWestKeyCapture(planner,n) &&
                                      fifoReadSide(capture.inputs[1],1)==1);
    const auto side=fifoReadSide(capture.inputs[i],west?1:0);
    return side<0?"gather_fifo_capture_words":side?"read_fifo_west_words":"read_fifo_east_words";
  }
  if (packedResultSides.count(n)) return "read_local_packed_update";
  const auto &reader=planner.nodes[n];
  if(allowProjectionDirect && i<2 && reader.function &&
     reader.function->hasAttr("ftlpu.column_swiglu") && reader.inputs.size()==2 &&
     planner.localColumnPair(reader.inputs[0],reader.inputs[1]))
    return "read_sibling_projection_word";
  if (i==1 && allowFifoIdentity && localRowSum(n,true)) return "read_local_sum_rhs";
  auto selected=specializedTilePort(n,i,allowProjectionDirect,allowReductionDirect);
  if (!selected.empty()) return selected;
  if (auto words=planarOperandContract(n,i); !words.empty()) return words;
  const auto &node=planner.nodes[n];
  if (!node.module || !node.function->hasAttr("ftlpu.tight_serial_schedule") || !node.in[i] ||
      node.inputs[i].external() || node.inputs[i].refs.empty() || node.inputSlots[i].empty() ||
      !llvm::all_of(node.inputSlots[i],[](auto s){return llvm::isa<fc::kernel::VectorAluOp>(s.op);})) return {};
  const auto &value=node.inputs[i];
  const auto r=value.refs.front();
  const auto &source=planner.nodes.at(r.node);
  const auto &shape=source.outputs[r.output].shape;
  if (shape.size()!=2 || value.shape.size()!=2) return {};
  const auto wanted=text(node.in[i],"kind");
  const bool scalar=wanted=="fp16_scalar_broadcast_planar" || wanted=="fp32_scalar_broadcast_planar";
  const bool packed=wanted=="fp16_pair_planar" || wanted=="fp32_quad_planar";
  if (!packed && !scalar) return {};
  // A mirrored FIFO capture or a materialized word has already written
  // both hemispheres. Exact elementwise consumers preserve even a short
  // final word: no padding lane can flow into a live result lane.
  if(node.function->hasAttr("ftlpu.channel_affine") &&
     (i==0 || i==2) && source.mirroredJoin && r.index==0 && r.output==0 &&
     value.refs.isWholeProducer(r,value.size()) && shape==value.shape &&
     text(node.in[i],"hemisphere")=="both" &&
     ((i==2 && wanted=="fp32_quad_planar" && factorWordExpansion(source)) ||
      (i==0 && wanted=="fp16_pair_planar" && !source.module && source.inputs.size()==1 &&
       source.inputs[0].external() && source.outputs[0].dtype=="bf16")))
    return "read_serial_identity";
  const bool gate=node.inputs.size()==1 &&
      llvm::cast<fc::kernel::VectorAluOp>(node.inputSlots[i].front().op).getKind()=="silu";
  const bool product=(i==1 && node.function->hasAttr("ftlpu.resident_narrow_product")) ||
      node.function->hasAttr("ftlpu.column_swiglu");
  const bool wordPair=node.pairedColumnReader>=0 && shape[1]==2*s.target.memory().bytes_per_word;
  if (allowFifoIdentity && (gate || product || wordPair) && source.mirroredJoin &&
      (source.gatheredFifo || needsMirroredAssembly(source)) &&
      wanted=="fp16_pair_planar" && text(node.in[i],"hemisphere")=="both" &&
      value.dtype=="bf16" && shape==value.shape && shape[1]>0 &&
      (wordPair || shape[1]<=s.target.memory().bytes_per_word) && r.index==0 &&
      value.refs.isWholeProducer(r,value.size()))
    return "read_serial_identity";
  // A standalone multi-panel score may land on either side of the
  // native MXM wave. Only take the identity when the producer and the
  // physical input port agree. A saved gather keeps its original copy.
  const auto panelScore=[&]() {
    if(!planner.panelSoftmaxColumns || !source.planarBf16Product || r.output ||
       source.outputs.size()!=1 || source.outputs[0].dtype!="f32" ||
       node.outputs.size()!=1 || node.outputs[0].dtype!="f32" ||
       node.outputs[0].shape!=value.shape || node.inputSlots[i].size()!=2 ||
       node.inputSlots[i][0].op!=node.inputSlots[i][1].op)return false;
    auto alu=llvm::cast<fc::kernel::VectorAluOp>(node.inputSlots[i].front().op);
    const auto owner=fixedDrainLayout({r.node,r.output}).second;
    const I word=s.target.memory().bytes_per_word;
    return (owner=="east" || owner=="west") && shape[1]==word &&
           shape[0]>0 && shape[0]<=word && s.target.streams().streams_per_direction==32 &&
           alu.getUseImmediate() && alu.getKind()=="multiply" && !alu.getReduce() &&
           alu.getLhs()==alu.getRhs();
  };
  if(allowFifoIdentity && i==0 && node.inputs.size()==1 &&
     node.function->hasAttr("ftlpu.column_rows") &&
     source.planarBf16Product && wanted=="fp32_quad_planar" && value.dtype=="f32" &&
     shape==value.shape && r.index==0 && value.refs.isWholeProducer(r,value.size()) &&
     ((planner.columnFlash && planner.columnQK && shape[0]==s.target.memory().bytes_per_word &&
       shape[1]==shape[0]) || panelScore()))
    return "read_serial_identity";
  const bool compatible=source.module ? fixedNativeDrain({r.node,r.output}) &&
      fixedDrainLayout({r.node,r.output})==std::make_pair(wanted,std::string("both")) :
      wanted=="fp16_pair_planar" && !serialMatrixJoin(source).empty();
  const I lanes=scalar?1:s.target.memory().bytes_per_word;
  // A full mirrored FIFO drain holds each token exactly once at
  // base + token on both sides. A two-column reader can take the two
  // halves in place when its affine word view preserves every lane.
  // An explicitly staged saved Plan still uses the serial gather.
  if (allowFifoIdentity && node.pairedColumnReader>=0 &&
      source.gatheredFifo && source.mirroredJoin && !r.output &&
      wanted=="fp16_pair_planar" && text(node.in[i],"hemisphere")=="both" &&
      value.dtype=="bf16" && lanes>0 && lanes%2==0 &&
      shape==V{lanes,lanes} && value.shape==V{lanes/2,2*lanes} &&
      acceptsPlanarRead(node,i)) {
    const auto view=serialWordView(value,lanes);
    if (view && !view->offset && view->columns==2 && view->rows==lanes/2 &&
        view->rowStride==1 && view->columnStride==lanes/2 &&
        view->rowChunk==lanes/2 && !view->groupStride)
      return "read_serial_vector_words";
  }
  if (compatible && acceptsPlanarRead(node,i) && serialWordView(value,lanes))
    return "read_serial_vector_words";
  if (compatible && shape==value.shape && r.index==0 && value.refs.isWholeProducer(r,value.size()))
    return "read_serial_identity";
  return "gather_serial_vector_operand";
}
std::optional<fc::plan::ScalarBroadcastRows> packedScalarPort(const Node &node,I i) const {
  const auto &v=node.inputs[i];
  if (!node.module || v.external() || v.refs.empty() || v.shape.size()!=2 || v.dtype!="f32" ||
      node.inputSlots[i].empty() || !node.function->hasAttr("ftlpu.vector_bf16_spill") ||
      !llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);}))
    return {};
  const auto wide=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
  if (!wide || !wide.getValue()) return {};
  const auto r=v.refs.front();
  const Key key{r.node,r.output};
  const auto &writer=planner.nodes[r.node];
  const auto &shape=writer.outputs[r.output].shape;
  if (shape.size()!=2 || shape[1]>=s.target.memory().bytes_per_word ||
      !fixedNativeDrain(key) || fixedDrainLayout(key)!=std::make_pair(std::string("fp32_quad_planar"),std::string("both")))
    return {};
  return fc::plan::scalarBroadcastRows(v.refs,v.shape[0],v.shape[1],shape[0],shape[1],s.target.memory().bytes_per_word);
}
mlir::DictionaryAttr scalarTableGeometry(const Node &node,I i) const {
  auto v=packedScalarPort(node,i);
  if (!v || !v->singleTable) return {};
  mlir::Builder b(node.function->getContext());
  return b.getDictionaryAttr({b.getNamedAttr("lifetime",b.getStringAttr("producer_live_range")),
      b.getNamedAttr("source_row",b.getI64IntegerAttr(v->sourceRow)),
      b.getNamedAttr("head_base",b.getI64IntegerAttr(v->headBase)),
      b.getNamedAttr("head_stride",b.getI64IntegerAttr(v->stride)),
      b.getNamedAttr("row_repeat",b.getI64IntegerAttr(v->repeat))});
}
llvm::StringRef specializedTilePort(I n,I i,bool allowProjectionDirect=true,
                                    bool allowReductionDirect=true) const {
  if (auto role=graphNativeReadPort(planner.nodes[n],i); !role.empty()) return role;
  if (sameStreamingFp32Source(planner.nodes[n],i)) return "gather_simultaneous_fp32_rows";
  if (stateFeedbackPort(n,i)) return "read_updated_state";
  if (needsPairedWordGather(planner.nodes[n],i)) return "gather_paired_projection_word";
  const auto &node=planner.nodes[n];
  const auto &v=node.inputs[i];
  if (v.external() || v.refs.empty() || !node.module || node.inputSlots[i].empty()) return {};
  if (node.in[i] && v.dtype=="f32" && v.shape.size()==2 &&
      text(node.in[i],"kind")=="fp32_quad_planar" &&
      llvm::all_of(node.inputSlots[i],[](const auto &slot) {
        auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
        if (!op || !op.getReduce()) return false;
        auto axis=op->template getAttrOfType<mlir::IntegerAttr>("reduction_axis");
        return axis && axis.getInt()==0;
      })) {
    // A complete mirrored word matrix is already in reduction order.
    // The consumer keeps its normal reduction seed and issue sequence.
    const I width=s.target.memory().bytes_per_word;
    const auto ref=v.refs.front();
    // For a panel the lanes hold independent queries. A short last
    // key panel still has full lanes, but only its exact live rows may
    // be reduced. Never infer this view from a padded shape alone.
    const bool panel=planner.panelSoftmaxColumns && v.shape[1]==width &&
        v.shape[0]>0 && v.shape[0]<=width && ref.node>=0 && ref.node==n-1 &&
        ref.output==0 && node.function->hasAttr("ftlpu.column_rows") &&
        planner.nodes.at(ref.node).function &&
        planner.nodes.at(ref.node).function->hasAttr("ftlpu.column_rows");
    const bool square=planner.residentHeadRotary && v.shape==V{width,width};
    if ((square || panel) && allowReductionDirect && i==0 &&
        node.inputs.size()==1 && node.outputs.size()==1 &&
        node.parallel<0 && node.projectionSolvePeer<0 && node.pointwiseGroup<0 &&
        node.inputSlots[i].size()==2 && node.inputSlots[i][0].op==node.inputSlots[i][1].op &&
        node.outputSlots.size()==1 && node.outputSlots[0].op==node.inputSlots[i][0].op &&
        node.outputs.front().dtype=="f32" && node.outputs.front().shape==V{1,width} &&
        text(node.in[i],"hemisphere")=="both" &&
        ref.node>=0 && ref.node<n && ref.index==0) {
      const Key key{ref.node,ref.output};
      const auto &src=planner.nodes.at(ref.node);
      auto *op=node.inputSlots[i].front().op;
      auto kind=op->getAttrOfType<mlir::StringAttr>("reduction_kind");
      auto seed=op->getAttrOfType<mlir::BoolAttr>("reduction_seed_first");
      const bool ordered=kind && ((kind.getValue()=="add" && (!seed || !seed.getValue())) ||
                                  (kind.getValue()=="max" && seed && seed.getValue()));
      auto reduce=llvm::cast<fc::kernel::VectorAluOp>(op);
      // Two mirrored columns occupy successive ranges in planar memory.
      // Only the exact inverse row fold has the same physical read order
      // as a square score page. Keep the original serial reduction.
      const auto identity=[&]() {
        const auto &shape=src.outputs[ref.output].shape;
        if (shape==v.shape) return v.refs.isWholeProducer(ref,v.size());
        const I half=width/2;
        if (!planner.pairSoftmaxRows || width%2 || !half || ref.output!=0 ||
            src.outputs.size()!=1 || shape!=V{half,2*width} ||
            src.pairedColumnReader<0 || !src.replicateColumns ||
            !kind || kind.getValue()!="add" || I(v.refs.size())!=v.size())
          return false;
        for (I j=0;j<v.size();++j) {
          const I row=j/width;
          const auto x=v.refs[j];
          const I expected=(row%half)*(2*width)+(row/half)*width+j%width;
          if (x.node!=ref.node || x.output!=ref.output || x.index!=expected)
            return false;
        }
        return true;
      };
      if (ordered && reduce.getKind()=="multiply" && reduce.getUseImmediate() &&
          reduce.getImmediate().convertToFloat()==1.f && reduce.getLhs()==reduce.getRhs() &&
          src.module && src.function->hasAttr("ftlpu.tight_serial_schedule") &&
          src.parallel<0 && ref.output>=0 && ref.output<I(src.outputs.size()) &&
          identity() &&
          src.outputs[ref.output].dtype=="f32" && fixedNativeDrain(key) &&
          fixedDrainLayout(key)==std::make_pair(std::string("fp32_quad_planar"),std::string("both")))
        return "read_serial_identity";
    }
    return "gather_fp32_reduction_rows";
  }
  if (auto rows=packedScalarPort(node,i))
    return rows->singleTable ? "gather_shared_scalar_table" : "gather_scalar_rows";
  // A scalar VXM port needs one replicated element per MEM word. If
  // packed channel words cannot provide that replication by address alone.
  if (v.dtype=="bf16" && node.in[i] && text(node.in[i],"kind")=="fp16_scalar_broadcast_planar" &&
      llvm::all_of(node.inputSlots[i],[](const auto &slot) { return llvm::isa<fc::kernel::VectorAluOp>(slot.op); })) {
    const auto sources=v.refs.producers();
    const I lanes=s.target.memory().bytes_per_word;
    if (v.shape.size()==2 && lanes>0 && v.shape[1]%lanes==0 &&
        llvm::all_of(sources,[&](Key key) {
          const auto &shape=planner.nodes[key.first].outputs[key.second].shape;
          if (shape.size()!=2 || shape[1]%lanes || !fixedNativeDrain(key)) return false;
          const auto layout=fixedDrainLayout(key).first;
          return (sources.size()>1 && layout=="fp16_pair_planar") ||
                 (layout=="fp16_hemisphere_pair_planar" && shape[1]%(2*lanes)==0);
        }) && llvm::all_of(llvm::seq<I>(0,v.size()/lanes),[&](I word) {
          return fc::plan::isAlignedChannelWord(v.refs,word*lanes,lanes);
        }))
      return "gather_scalar_vxm_channels";
  }
  // A row reduction can read scattered destinations of complete producer
  // words with its local SXM. Repeated captures keep their distinct output
  // positions. Partial words and strided lanes need a different contract.
  const auto widePort=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  if (widePort && widePort.getValue() && i<I(node.in.size()) && node.in[i] &&
      v.shape.size()==2 && node.inputSlots[i].size()==1) {
    auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[i].front().op);
    const auto side=text(node.in[i],"hemisphere");
    const auto kind=text(node.in[i],"kind");
    const bool fp32=v.dtype=="f32" && kind=="fp32_scalar_broadcast_planar";
    const bool bf16=v.dtype=="bf16" && kind=="fp16_scalar_broadcast_planar";
    const I lanes=s.target.memory().bytes_per_word;
    if (alu && alu.getReduce() && (side=="east" || side=="west") && (fp32 || bf16) &&
        lanes==32 && llvm::all_of(v.refs.producers(),[&](Key key) {
          const auto &source=planner.nodes[key.first].outputs[key.second];
          if (source.dtype!=v.dtype || source.shape.size()!=2 || source.shape[1]%lanes ||
              !fixedNativeDrain(key)) return false;
          const auto [layout,owner]=fixedDrainLayout(key);
          return owner=="both" && layout==(fp32?"fp32_quad_planar":"fp16_pair_planar");
        }) && fc::plan::selectsCompleteProducerWords(v.refs,lanes))
      return "gather_reduction_word_lanes";
  }
  // Both MXM activations and VXM channel operands can join scalar tiles
  // at word boundaries. Preserve every scalar's precision and lane order.
  if (v.shape.size()==2 && node.in[i]) {
    const auto portLayout=text(node.in[i],"kind");
    const bool projection=v.dtype=="bf16" && portLayout=="fp16_pair_planar" &&
        node.inputSlots[i].size()==1 && llvm::isa<fc::tensor::ProjectionTaskOp>(node.inputSlots[i][0].op);
    const bool vector=v.dtype=="f32" && portLayout=="fp32_quad_planar" &&
        llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);});
    if ((projection || vector) && fc::plan::joinsScalarTilesByRow(
        v.refs,v.shape[1],s.target.memory().bytes_per_word,[&](Ref r)->I {
          const Key key{r.node,r.output};
          if (!fixedNativeDrain(key)) return 0;
          const auto layout=fixedDrainLayout(key).first;
          if (layout!=(vector?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar")) return 0;
          return planner.nodes[r.node].outputs[r.output].size();
        })) return projection?"gather_scalar_projection_rows":"gather_scalar_vector_rows";
  }
  // A unary pointwise reader preserves lane order even for a short
  // final word. A unilateral drain must first be replicated by transport.
  if (v.dtype=="f32" && v.shape.size()==2 && v.shape[1]>1 && v.shape[1]<s.target.memory().bytes_per_word &&
      i==0 && node.in[i] && !node.inputSlots[i].empty() &&
      text(node.in[i],"kind")=="fp32_quad_planar" && wordPlaneCount(node.in[i])==4) {
    auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[i][0].op);
    auto r=v.refs.front();
    const Key key{r.node,r.output};
    if (alu && alu.getUseImmediate() && !alu.getReduce() && r.node>=0 && !r.index &&
        planner.nodes[r.node].outputs[r.output].shape==v.shape && v.refs.isWholeProducer(r,v.size()) &&
        fixedNativeDrain(key) && fixedDrainLayout(key).first=="fp32_quad_planar")
      return fixedDrainLayout(key).second=="both" && text(node.in[i],"hemisphere")=="both"
             ? "read_serial_identity" : "gather_serial_vector_operand";
  }
  // A scalar stored in lane 0 of a packed FP32 word does not become a
  // channel vector by repeating its MEM address. Preserve its exact source
  // row in the Plan; the transport supplies all lanes of the VXM operand.
  if (v.dtype=="f32" && v.shape.size()==2 && v.shape[1]>1 && node.in[i] &&
      text(node.in[i],"kind")=="fp32_quad_planar" && wordPlaneCount(node.in[i])==4 &&
      llvm::all_of(node.inputSlots[i],[](const auto &slot) {
        return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
      })) {
    const auto r=v.refs.front();
    const Key key{r.node,r.output};
    const auto &shape=planner.nodes[r.node].outputs[r.output].shape;
    if (shape.size()==2 && shape[1]==1 && fixedNativeDrain(key) &&
        fixedDrainLayout(key)==std::make_pair(std::string("fp32_quad_planar"),std::string("both")) &&
        fc::plan::scalarBroadcastRows(v.refs,v.shape[0],v.shape[1],shape[0],1,s.target.memory().bytes_per_word))
      return "gather_scalar_rows";
  }
  if (llvm::isa<fc::kernel::GatedDeltaRuleOp,fc::tensor::GatedDeltaRuleTaskOp>(node.inputSlots[i][0].op)) {
    auto src=v.refs.front();
    const Key key{src.node,src.output};
    // A recurrent task updates its State home in place. Preserve snapshots
    // and branched carries by staging them into a distinct State buffer.
    auto users=tileReaders.find(key);
    const bool canOverwrite=i!=5 || (src.output==1 && planner.nodes[src.node].recurrent &&
        users!=tileReaders.end() && users->second.size()==1 && !publicTileSources.count(key));
    if (canOverwrite && v.refs.isWholeProducer(src,v.size()) && src.index==0 &&
        planner.nodes[src.node].outputs[src.output].shape==v.shape && fixedNativeDrain(key) &&
        fixedDrainLayout(key)==std::make_pair(text(node.in[i],"kind"),std::string("both")) &&
        text(node.in[i],"hemisphere")=="both") return "read_serial_identity";
    return "gather_gdn_operand";
  }
  if (shortPairedProduct(node)) return "read_mirrored_product_operand";
  if (i<2 && node.inputSlots[i].size()==1 && node.in[i] && v.dtype=="f32") {
    auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[i][0].op);
    const auto r=v.refs.front();
    const Key key{r.node,r.output};
    if (alu && (alu.getKind().starts_with("unit_lower_") || alu.getKind()=="head_matmul") &&
        alu.getLhs().getType().getElementType().isF32() &&
        r.index==0 && planner.nodes[r.node].outputs[r.output].shape==v.shape &&
        v.refs.isWholeProducer(r,v.size()) && fixedNativeDrain(key)) {
      const auto [layout,side]=fixedDrainLayout(key);
      if (side=="both" && text(node.in[i],"hemisphere")=="both") {
        auto read=fc::plan::triangularMatrixRead(alu.getKind(),layout,text(node.in[i],"kind"));
        if (!read.empty()) return read;
      }
    }
  }
  if (i<2 && node.inputs[0].shape==V{64,32} && !kTileDrain({n,0}).empty()) {
    if (serialMxmColumns(node.inputs[1],32))
      return i==1 ? "read_mxm_weight_columns" : "read_mirrored_product_operand";
    if (i==1) return "read_mirrored_product_operand";
  }
  if (i==1 && !kTileDrain({n,0}).empty() && v.refs.producers().size()==1) {
    const auto r=v.refs.front();
    const auto &source=planner.nodes[r.node];
    if ((node.function->hasAttr("ftlpu.tight_serial_schedule") || source.pairedMatrixRows) &&
        source.mirroredJoin && (source.partitionQueryIngress || source.outputs[r.output].shape==node.inputs[0].shape) &&
        serialMxmColumns(v,node.inputs[0].shape[1])) return "read_mxm_weight_columns";
  }
  if (readsMxmRhsSegments(node,i)) return "read_segmented_mxm_rhs";
  if ((i==2 || (i==0 && node.inputs[0].shape!=V{64,32})) && !kTileDrain({n,0}).empty())
    return i==0 ? "read_mirrored_mxm_lhs" : "read_partitioned_k_sum";
  if (auto flash=flashReadContract(n,i); !flash.empty()) return flash;
  if (i<3 && v.dtype=="bf16" && node.inputSlots[i].size()==1 &&
      llvm::isa<fc::kernel::AttentionCoreOp>(node.inputSlots[i][0].op)) {
    // The conventional QK and PV datapaths have different native lane orders
    // even when key and value reference the same logical producer.
    const auto role=node.in[i].getAs<mlir::StringAttr>("dense_attention_role");
    if (role && ((i==0 && role.getValue()=="query") || (i==1 && role.getValue()=="key") ||
                 (i==2 && role.getValue()=="value")))
      return i==0 ? "gather_dense_query_iw" : i==1 ? "gather_dense_key_halves" : "gather_dense_value_x16";
  }
  auto keys=v.refs.producers();
  auto *reader=node.inputSlots[i][0].op;
  // A logical matrix may join columns from several final MXM K sums.
  // Each sum is partitioned across hemispheres, while the VXM consumes
  // contiguous channel words. Keep each source's element runs in the Plan.
  if (keys.size()>1 && v.dtype=="f32" && v.shape.size()==2 &&
      v.shape[1]%s.target.memory().bytes_per_word==0 &&
      text(node.in[i],"kind")=="fp32_quad_planar" && text(node.in[i],"hemisphere")=="both" &&
      llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);}) &&
      llvm::all_of(keys,[&](Key key){return !kTileDrain(key).empty();}))
    return "gather_partitioned_vector";
  // Joining independently produced FP32 row words for a streamed VXM
  // operand needs one contiguous input image. Store the contributing runs
  // on separate Plan edges, all targeting the same input port.
  if (keys.size()>1 && acceptsPackedVectorPort(node,i) && v.dtype=="f32" && v.shape.size()==2 &&
      v.shape[1]==s.target.memory().bytes_per_word && text(node.in[i],"kind")=="fp32_quad_planar") {
    const I lanes=v.shape[1];
    bool wholeRows=llvm::all_of(keys,[&](Key key) {
      const auto &source=planner.nodes[key.first];
      if (!source.module || source.outputs[key.second].shape!=V{1,lanes} ||
          !source.function->hasAttr("ftlpu.vector_bf16_spill") || !source.out[key.second] ||
          !llvm::isa_and_nonnull<fc::kernel::VectorAluOp>(source.outputSlots[key.second].op)) return false;
      return text(source.out[key.second],"kind")=="fp32_quad_planar" && wordPlaneCount(source.out[key.second])==4;
    });
    for (I row=0;wholeRows && row<v.shape[0];++row) {
      const auto first=v.refs[row*lanes];
      for (I lane=0;wholeRows && lane<lanes;++lane) {
        const auto ref=v.refs[row*lanes+lane];
        wholeRows=ref.node==first.node && ref.output==first.output && ref.index==lane;
      }
    }
    if (wholeRows) return "gather_packed_fp32_rows";
  }
  if (i<2 && independentMatrixInputs(node))
    return "read_independent_fp32_matrix";
  if (keys.size()==1 && node.in[i]) {
    const auto r=v.refs.front();
    const auto &source=planner.nodes[r.node];
    const auto &shape=source.outputs[r.output].shape;
    // Packed VXM chains can read a coefficient word directly, including
    // when several ALUs in the same chain use that argument. Determine the
    // relative row before either endpoint receives a MEM address.
    if (source.module && source.out[r.output] && v.dtype=="f32" &&
        node.function->hasAttr("ftlpu.vector_bf16_spill") &&
        source.function->hasAttr("ftlpu.vector_bf16_spill") &&
        llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);}) &&
        shape.size()==2 && v.shape.size()==2 && v.shape[0]==1 && v.shape[1]==shape[1] &&
        shape[1]==s.target.memory().bytes_per_word && r.index%shape[1]==0 &&
        text(node.in[i],"kind")=="fp32_quad_planar" && text(node.in[i],"hemisphere")=="both") {
      const auto home=source.out[r.output];
      if (text(home,"kind")=="fp32_quad_planar" && text(home,"hemisphere")=="both" &&
          !home.get("storage_shape") && !home.get("storage_offset") && wordPlaneCount(home)==4 &&
          !source.function->hasAttr("ftlpu.vector_token_partition") &&
          !source.function->hasAttr("ftlpu.vector_native_partition_outputs") &&
          !home.get("planar_read") && llvm::all_of(llvm::seq<I>(0,v.size()),[&](I j) {
            return v.refs[j].index==r.index+j;
          })) return "read_packed_coefficient_row";
    }
    const auto wanted=node.in[i];
    const bool bilateral=text(wanted,"hemisphere")=="both";
    // A fixed-width norm tile repeats the last real token to pad its read
    // window. A contiguous MEM base alone cannot represent this view.
    if (i==0 && !node.localNormalizationRows && v.dtype=="bf16" && v.shape.size()==2 &&
        v.shape[1]>0 && v.shape[1]%s.target.memory().bytes_per_word==0 &&
        llvm::isa<fc::kernel::RmsNormOp,fc::tensor::RmsNormTaskOp>(reader)) {
      const I width=v.shape[1], elements=source.outputs[r.output].size();
      if (elements>=width && elements%width==0 && elements<v.size() && r.index==0 &&
          llvm::all_of(llvm::seq<I>(0,v.size()),[&](I pos) {
            return v.refs[pos].index==std::min(pos/width,elements/width-1)*width+pos%width;
          })) return "gather_norm_rows";
    }
    if (i==0 && !node.localNormalizationRows && v.dtype=="bf16" && shape.size()==2 &&
        v.shape==V{shape[1],shape[0]} && shape[1]==s.target.memory().bytes_per_word &&
        llvm::isa<fc::kernel::RmsNormOp,fc::tensor::RmsNormTaskOp>(reader) &&
        fixedNativeDrain({r.node,r.output}) && text(source.out[r.output],"kind")=="fp16_pair_planar") {
      bool transposed=true;
      for (I row=0;transposed && row<v.shape[0];++row)
        for (I col=0;col<v.shape[1];++col)
          if (v.refs[row*v.shape[1]+col].index!=col*shape[1]+row) { transposed=false;break; }
      if (transposed) return "gather_norm_rows";
    }
    // Each branch takes a consecutive group of rows from a partitioned
    // K sum. A single packed VXM port needs these rows in its local ABI.
    if (bilateral && ((v.dtype=="f32" && text(wanted,"kind")=="fp32_quad_planar") ||
                      (v.dtype=="bf16" && text(wanted,"kind")=="fp16_pair_planar")) &&
        !kTileDrain({r.node,r.output}).empty() && v.shape.size()==2 && shape.size()==2 &&
        shape[1]==v.shape[1] && v.shape[0]<shape[0] && r.index%shape[1]==0 &&
        llvm::isa<fc::kernel::VectorAluOp>(reader) &&
        llvm::all_of(llvm::seq<I>(0,v.size()),[&](I j){return v.refs[j].index==r.index+j;}))
      return "gather_partitioned_vector";
    if (i==0 && !node.localNormalizationRows && materializesRegion(source) && bilateral &&
        llvm::isa<fc::tensor::L2NormTaskOp,fc::kernel::L2NormOp>(reader) &&
        v.dtype=="bf16" && text(wanted,"kind")=="fp16_pair_planar")
      return "gather_bilateral_reduction_rows";
    auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(reader);
    if (alu && bilateral && !source.module && source.inputs.size()==1 &&
        source.inputs[0].external() && alu.getKind()=="multiply") {
      auto ingress=symbolicIngress({r.node,r.output});
      if (ingress && text(ingress,"hemisphere")!="both" &&
          ((v.dtype=="f32" && text(wanted,"kind")=="fp32_quad_planar") ||
           (v.dtype=="bf16" && text(wanted,"kind")=="fp16_pair_planar" &&
            v.shape!=shape && !v.refs.isWholeProducer(r,v.size()))))
        return "gather_bilateral_vector_input";
    }
    if (alu && source.module && r.output<I(source.out.size()) && source.out[r.output] &&
        v.dtype=="f32" && text(wanted,"kind")=="fp32_quad_planar" && bilateral &&
        shape==v.shape && r.index==0 && v.refs.isWholeProducer(r,v.size())) {
      const auto home=source.out[r.output];
      auto writer=llvm::dyn_cast_or_null<fc::kernel::VectorAluOp>(source.outputSlots[r.output].op);
      // The post-reduction unary chain and a row-broadcast RHS both read
      // one entire channel word. The arithmetic itself handles reuse across
      // rows; the MEM port need only address the producer's single word.
      if (writer && shape==V{1,s.target.memory().bytes_per_word} && fixedNativeDrain({r.node,r.output}) &&
          fixedDrainLayout({r.node,r.output}).first=="fp32_quad_planar" && wordPlaneCount(wanted)==4 &&
          !home.get("storage_shape") && !home.get("storage_offset") &&
          (alu.getUseImmediate() || (i==1 && alu.getKind()=="multiply" &&
            alu.getRhs().getType().getDimSize(0)==1 && alu.getLhs().getType().getDimSize(0)>1)))
        return "read_fp32_matrix";
      if (writer && (text(home,"kind")=="token_partition_planar" ||
                     text(home,"kind")=="token_partition_east_first_planar") &&
          alu.getKind()=="multiply" && alu.getUseImmediate())
        return "gather_partitioned_vector";
      if (writer && (writer.getKind()=="multiply" ||
                     (fixedNativeDrain({r.node,r.output}) &&
                      fixedDrainLayout({r.node,r.output}).first=="fp32_quad_planar")) &&
          text(home,"kind")=="fp32_quad_planar" && text(home,"hemisphere")=="both" &&
          !home.get("storage_shape") && !home.get("storage_offset") && wordPlaneCount(home)==4) {
        if (alu.getKind()=="add" && !alu.getUseImmediate() && !alu.getReduce()) return "read_fp32_matrix";
        // Each lane of a row scan owns its column through the entire scan.
        // A unary reader on the same complete FP32 rows can read this drain.
        if (writer.getKind()=="cumsum_rows" && alu.getKind()=="exp" &&
            alu.getUseImmediate() && !alu.getReduce() && i==0 && wordPlaneCount(wanted)==4)
          return "read_fp32_matrix";
      }
    }
  }
  // A token-lane QDQ tile consumes the logical transpose of a feature-lane
  // producer. A whole channel across 32 different token rows cannot be
  // issued as one planar MEM word, even if both operands use BF16 storage.
  const bool tokenLaneQuantization=i==0 && node.function->hasAttr("ftlpu.qdq_token_lanes");
  const bool packedVectorInput=node.function->hasAttr("ftlpu.vector_independent_ports") &&
      v.shape.size()==2 && v.shape[1]==s.target.memory().bytes_per_word &&
      llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);});
  if ((tokenLaneQuantization || packedVectorInput) && keys.size()==1) {
    const I word=s.target.memory().bytes_per_word;
    const auto r=v.refs.front(); const auto &producer=planner.nodes.at(r.node);
    const auto &src=producer.outputs.at(r.output);
    const bool planarProducer=rotaryResult({r.node,r.output}) || (!producer.module && !producer.mirroredJoin &&
        producer.inputs.size()==1 && producer.inputs[0].external()) ||
        (producer.module && r.output<I(producer.out.size()) && producer.out[r.output] &&
         (text(producer.out[r.output],"kind")=="fp16_pair_planar" ||
          text(producer.out[r.output],"kind")=="fp16_hemisphere_pair_planar") &&
         !producer.out[r.output].get("storage_shape"));
    // A channel-major consumer can read several consecutive K32 tiles in
    // one operand. Each destination word still gathers one channel across
    // token rows. Moving its base address cannot permute these lanes.
    if (planarProducer && v.dtype=="bf16" && src.dtype==v.dtype &&
        (packedVectorInput || v.shape==V{word,word}) &&
        fc::plan::isTokenLaneTranspose(src.shape,v.shape,word,v.refs))
      return "gather_token_lane_transpose";
  }
  // The MXM activation has feature lanes. Each native QDQ output has token
  // lanes. Verify a complete transpose per channel word before staging it.
  if (i==0 && llvm::isa<fc::tensor::ProjectionTaskOp>(reader) && v.dtype=="bf16" &&
      v.shape.size()==2 && v.shape[0]==s.target.memory().bytes_per_word && v.shape[1]%v.shape[0]==0 &&
      llvm::all_of(keys,[&](Key k) {
        const auto &src=planner.nodes[k.first];
        return src.module && src.function->hasAttr("ftlpu.qdq_token_lanes") &&
            src.outputs[k.second].shape==V{v.shape[0],v.shape[0]};
      })) {
    const I word=v.shape[0]; bool transposed=word>0;
    for (I c=0;transposed && c<v.shape[1];c+=word) {
      const auto base=v.refs[c];
      for (I t=0;transposed && t<word;++t) for (I lane=0;transposed && lane<word;++lane) {
        auto ref=v.refs[t*v.shape[1]+c+lane];
        transposed=ref.node==base.node && ref.output==base.output && ref.index==lane*word+t;
      }
    }
    if (transposed) return "gather_mxm_quantized_columns";
  }
  if (auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(reader); alu && alu.getReduce() &&
      keys.size()==1 && v.dtype=="bf16" && v.shape.size()==2 && i==0 && v.refs.front().index==0) {
    const auto r=v.refs.front();
    const auto &src=planner.nodes[r.node];
    if (src.module && r.output<I(src.out.size()) && src.out[r.output] &&
        src.outputs[r.output].shape==v.shape && v.refs.isWholeProducer(r,v.size()) &&
        text(src.out[r.output],"kind")=="fp16_hemisphere_pair_planar" &&
        text(node.in[i],"kind")=="fp16_scalar_broadcast_planar") return "gather_reduction_channels";
  }
  // A materialized planar region lives on one side. A two-sided linear
  // projection needs its activation on both native input ports.
  if (i==0 && node.projectionPageFamily>=0 && v.dtype=="bf16" && keys.size()==1 &&
      node.inputSlots[i].size()==1 && llvm::isa<fc::tensor::ProjectionTaskOp>(node.inputSlots[i][0].op)) {
    const auto ref=v.refs.front();
    const auto &src=planner.nodes[ref.node];
    if (materializesRegion(src) && ref.output==0 && v.shape==src.outputs.front().shape &&
        v.shape.size()==2 && v.shape.back()%s.target.memory().bytes_per_word==0 &&
        ref.index==0 && v.refs.isWholeProducer(ref,v.size()))
      return "gather_single_side_projection_input";
  }
  if (usesStripedProjectionWords(node,i)) return "gather_projection_peer_words";
  if (allowProjectionDirect && readsProjectionWords(n,i)) return "read_projection_words";
  if(!i && node.independentActivationSides)
    throw IndependentTailRetry("independent activation operands require direct projection words");
  if (canRepeatPackedProjectionRow(node,i)) return "read_repeated_projection_row";
  // Short M is not a square direct-read tile. Keep the activation gather
  // contract and its replay checks, including the ordinary same-layout alias.
  const auto shortCapture=[&]() {
    const I word=s.target.memory().bytes_per_word;
    if (!planner.shortVideoIngress || keys.size()!=1 || v.dtype!="bf16" || v.shape.size()!=2 ||
        node.projectionPageFamily<0 ||
        node.parallel>=0 || node.projectionSolvePeer>=0 || node.projectionConvGroup>=0 ||
        i>=I(node.in.size()) || !node.in[i] || text(node.in[i],"kind")!="fp16_pair_planar" ||
        wordPlaneCount(node.in[i])!=2 ||
        v.shape[0]<=1 || v.shape[0]>=word || v.shape[1]!=word || I(v.refs.size())!=v.size())
      return false;
    const auto first=v.refs.front();
    if (first.node<0 || first.node>=n || first.output!=0 || first.index!=0) return false;
    const auto &src=planner.nodes[first.node];
    return src.gatheredFifo && src.mirroredJoin && src.outputs.size()==1 &&
        src.outputs.front().dtype=="bf16" && src.outputs.front().shape==v.shape &&
        v.refs.isWholeProducer(first,v.size());
  };
  if (auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(reader);
      projection && i==0 && projection.getKind()=="linear" &&
      (keys.size()>1 || (projection.getWeight().getType().getElementType().isInteger(8) &&
        !projection.getConfig().get("linear_tiling") && shortCapture())) &&
      v.dtype=="bf16" && v.shape.size()==2 && node.inputSlots[i].size()==1 &&
      (projection.getWeight().getType().getElementType().isInteger(8) ||
       llvm::isa<mlir::Float8E4M3FNType>(projection.getWeight().getType().getElementType())) &&
      projection.getConfig().get("rhs_block_scales") &&
      text(node.in[i],"hemisphere")=="both")
    return "gather_projection_activation_words";
  // A multi-source K tile whose producer words cannot drive the dual MXM
  // ports directly must be assembled in the projection activation layout.
  if (i==0 && keys.size()>1 && v.dtype=="bf16" && v.shape.size()==2 &&
      v.shape[0]==s.target.throughput().mxm_rows && node.projectionPageFamily>=0 &&
      node.inputSlots[i].size()==1 && node.parallel<0 && node.projectionSolvePeer<0 &&
      node.projectionConvGroup<0 && llvm::isa<fc::tensor::ProjectionTaskOp>(reader) &&
      llvm::isa<mlir::Float8E4M3FNType>(llvm::cast<fc::tensor::ProjectionTaskOp>(reader)
          .getWeight().getType().getElementType()) &&
      llvm::any_of(keys,[&](Key key){return rotaryResult(key) || planner.nodes.at(key.first).gatheredFifo;}))
    return "gather_projection_activation_words";
  if (keys.size()>1 && v.dtype=="bf16") {
    // The norm port consumes one contiguous row. A gate may consume many
    // such normalized strips in one vector domain. Save the source ranges
    // now, before the temporary row/operand is physically allocated.
    if (i==0 && !node.localNormalizationRows && llvm::isa<fc::tensor::RmsNormTaskOp,fc::kernel::RmsNormOp>(reader))
      return "gather_norm_rows";
    if (llvm::all_of(node.inputSlots[i],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);})
        && llvm::all_of(keys,[&](Key key){
          const auto &producer=planner.nodes[key.first];
          return key.second<I(producer.outputSlots.size()) &&
              llvm::isa_and_nonnull<fc::tensor::RmsNormTaskOp,fc::kernel::RmsNormOp>(producer.outputSlots[key.second].op);
        })) return "gather_normalized_strips";
  }
  const bool vectors=llvm::all_of(node.inputSlots[i],[](const auto &slot) {
    return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
  });
  // Consume a reshape directly only when its physical word order is unchanged.
  // A projection split across hemispheres or several output pages must first
  // supply the consumer's packed channel words in its saved element order.
  if (vectors && (node.function->hasAttr("ftlpu.vector_fixed_ports") ||
                  node.function->hasAttr("ftlpu.vector_bf16_spill")) && !node.localNormalizationRows &&
      v.shape.size()==2 && v.shape[1]%s.target.memory().bytes_per_word==0 &&
      (text(node.in[i],"kind")=="fp16_pair_planar" || text(node.in[i],"kind")=="fp32_quad_planar") &&
      llvm::all_of(keys,[&](Key key) {
        const auto &src=planner.nodes[key.first];
        return src.module && key.second<I(src.outputSlots.size()) &&
          llvm::isa_and_nonnull<fc::tensor::ProjectionTaskOp>(src.outputSlots[key.second].op) &&
          fixedNativeDrain(key) && text(src.out[key.second],"kind")=="fp16_hemisphere_pair_planar";
      })) return "gather_operand_planes";
  if (i==0 && llvm::isa<fc::tensor::ProjectionTaskOp>(reader) && keys.size()==1 && v.dtype=="bf16") {
    const auto key=keys.front();
    const auto &writer=planner.nodes[key.first];
    if (writer.module && key.second<I(writer.out.size()) && packedPointwiseDrain(writer,key.second) &&
        v.shape.size()==2 && writer.outputs[key.second].shape!=v.shape &&
        text(node.in[i],"kind")=="fp16_pair_planar")
      return "gather_projection_activation_words";
  }
  // A fixed-port pointwise multiply can read both full FP32 channel words
  // in place. Its two operands must be assigned distinct live read queues.
  auto pointwise=llvm::dyn_cast<fc::kernel::VectorAluOp>(reader);
  const bool packedProduct=pointwise && pointwise.getKind()=="multiply" &&
      !pointwise.getUseImmediate() && !pointwise.getReduce() &&
      pointwise.getLhs().getType()==pointwise.getRhs().getType() &&
      pointwise.getResult().getType().getShape()==pointwise.getLhs().getType().getShape() &&
      fc::plan::isPlanarArithmeticType(pointwise.getResult().getType()) &&
      node.inputs.size()==2 && node.outputs.size()==1;
  const bool packedScale=i==0 && node.function->hasAttr("ftlpu.vector_packed_update");
  if ((packedProduct || packedScale) && keys.size()==1 && vectors &&
      v.dtype=="f32" && v.shape.size()==2) {
    const auto r=v.refs.front();
    const auto &writer=planner.nodes[r.node];
    // A grouped producer can also expose this ABI. Match its full binding
    // and the complete view, including when only one consumer is grouped.
    if (writer.module && (v.shape[0]==1 ||
        (wordPlaneCount(writer.out[r.output])==4 && wordPlaneCount(node.in[i])==4)) &&
        r.index==0 && writer.outputs[r.output].shape==v.shape &&
        v.refs.isWholeProducer(r,v.size()) && text(writer.out[r.output],"kind")=="fp32_quad_planar" &&
        text(node.in[i],"kind")=="fp32_quad_planar" && text(writer.out[r.output],"hemisphere")=="both" &&
        text(node.in[i],"hemisphere")=="both")
      return tightFitMemory && packedProduct ? "gather_pointwise_operand" : "read_fp32_matrix";
  }
  if (keys.size()==1 && v.dtype=="bf16" && v.shape.size()==2 && !node.localNormalizationRows) {
    const auto r=v.refs.front();
    const auto &source=planner.nodes[r.node];
    if (source.module && r.output<I(source.out.size()) && source.out[r.output] && node.in[i]) {
      auto home=source.out[r.output];
      auto wanted=node.in[i];
      const auto &shape=source.outputs[r.output].shape;
      const bool planar=text(home,"kind")=="fp16_pair_planar";
      if (vectors && planar && !home.get("storage_shape") && text(home,"hemisphere")=="both" &&
          shape.size()==2 && shape[0]==v.shape[0] && shape[1]==64 && v.shape[1]<=32 &&
          wordPlaneCount(home)==4 && (r.index==0 || r.index==32)) {
        bool word=true;
        for (I j=0;word && j<v.size();++j)
          word=v.refs[j].index==r.index+(j/v.shape[1])*64+j%v.shape[1];
        if (word) return "read_paired_projection_word";
      }
      const bool entire=v.shape==shape && r.index==0 && v.refs.isWholeProducer(r,v.size());
      const bool norm=llvm::isa_and_nonnull<fc::tensor::RmsNormTaskOp,fc::kernel::RmsNormOp>(source.outputSlots[r.output].op);
      const bool pointwise=llvm::isa_and_nonnull<fc::kernel::VectorAluOp>(source.outputSlots[r.output].op);
      const bool projection=llvm::isa<fc::tensor::ProjectionTaskOp>(reader);
      const bool readsPlain=(i==0 && (projection || llvm::isa<fc::tensor::RmsNormTaskOp,fc::kernel::RmsNormOp>(reader))) || vectors;
      if (entire && !node.ffn && (norm || pointwise) && readsPlain && planar &&
          !home.get("storage_shape") && !wanted.get("storage_shape") &&
          text(wanted,"kind")=="fp16_pair_planar" && text(home,"hemisphere")==text(wanted,"hemisphere") &&
          wordPlaneCount(home)==2 && wordPlaneCount(wanted)==2) return "read_whole_bf16_operand";
      if (entire && ((node.ffn && norm && i==0) ||
          (vectors && (source.ffn || text(home,"kind")=="fp16_hemisphere_pair_planar") &&
           text(wanted,"kind")=="fp16_pair_planar"))) return "gather_operand_planes";
    }
  }
  // Unary vector operations can bind the same SSA value to both hardware ports.
  if (!llvm::all_of(node.inputSlots[i],[&](const auto &slot){return slot.op==reader;})) return {};
  auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(reader);
  bool contraction=llvm::isa<fc::kernel::ScaledMatvecOp>(reader);
  if (alu && i==0 && v.dtype=="bf16" && node.outputs[0].dtype=="f32" &&
      keys.size()>1 && llvm::all_of(keys,[&](auto key) {
        const auto &src=planner.nodes[key.first];
        return src.module && key.second<I(src.outputSlots.size()) &&
            llvm::isa<fc::kernel::DepthwiseConv1DOp,fc::tensor::DepthwiseConv1DTaskOp>(src.outputSlots[key.second].op);
      })) return "gather_cast_operand";
  // A vector input assembled from row shards of a wider matrix has no
  // single readable home. Stage the word on the consumer's own operand port.
  if (keys.size()>1 && alu && !alu.getUseImmediate() && alu.getLhs()!=alu.getRhs() &&
      node.function->hasAttr("ftlpu.vector_independent_ports") && v.dtype=="bf16" &&
      v.shape.size()==2 && v.shape[1]==s.target.memory().bytes_per_word &&
      text(node.in[i],"kind")=="fp16_pair_planar" && llvm::all_of(keys,[&](Key key) {
        const auto &p=planner.nodes[key.first].outputs[key.second];
        return p.shape.size()==2 && p.shape[0]<v.shape[0] && p.shape[1]>v.shape[1];
      })) return "gather_vector_row_bands";
  if (keys.size()!=1) return {};
  auto r=v.refs.front();
  const auto &src=planner.nodes[r.node];
  if (!src.module || r.output>=I(src.out.size())) return {};
  auto home=src.out[r.output];
  const auto &shape=src.outputs[r.output].shape;
  if (!home) return {};
  if (i==0 && alu && alu.getReduce() && v.dtype=="bf16" && shape.size()==2 &&
      v.shape.size()==2 && v.shape[1]>0 && v.shape[1]<s.target.memory().bytes_per_word &&
      text(home,"kind")=="fp16_hemisphere_pair_planar" && text(home,"hemisphere")=="both" &&
      llvm::isa_and_nonnull<fc::tensor::ProjectionTaskOp>(src.outputSlots[r.output].op) &&
      !home.get("storage_shape") && !home.get("storage_offset")) {
    // A MEM word preserves its lanes. In particular repeated or reordered
    // projection channels cannot be expressed by changing only its row.
    for (I row=0;row<v.shape[0];++row) {
      const I first=v.refs[row*v.shape[1]].index;
      for (I lane=1;lane<v.shape[1];++lane)
        if (v.refs[row*v.shape[1]+lane].index!=first+lane)
          return "gather_striped_lane_selection";
    }
  }
  if (i==0 && llvm::isa<fc::kernel::DepthwiseConv1DOp,fc::tensor::DepthwiseConv1DTaskOp>(reader) && v.dtype=="bf16" &&
      llvm::isa_and_nonnull<fc::tensor::ProjectionTaskOp>(src.outputSlots[r.output].op) &&
      !home.get("storage_shape") && shape.size()==2 && v.shape.size()==2 && shape[0]==v.shape[0] &&
      v.shape[1]>0 && v.shape[1]%32==0 && r.index%32==0 && r.index<shape[1]) {
    const auto kind=text(home,"kind");
    const bool striped=kind=="fp16_hemisphere_pair_planar";
    if (striped || (kind=="fp16_pair_planar" && text(home,"hemisphere")==text(node.in[i],"hemisphere"))) {
      bool fits=true;
      for (I j=0;fits && j<v.size();++j) {
        const I col=j%v.shape[1];
        fits=v.refs[j].index==r.index+j/v.shape[1]*shape[1]+(striped ? (col/32)*64+col%32 : col);
      }
      if (fits) return striped ? "read_striped_conv_window" : "read_planar_conv_window";
      // A complete row striped across E/W cannot feed the single local
      // causal window. The reader needs those words in channel order.
      if (striped && shape==v.shape && r.index==0 && v.refs.isWholeProducer(r,v.size()) &&
          (text(node.in[i],"hemisphere")=="west" || text(node.in[i],"hemisphere")=="east"))
        return "gather_striped_conv_channels";
    }
  }
  if (contraction && (i==2 || i==5) && v.dtype=="bf16" && src.localNormalizationRows &&
      llvm::isa<fc::tensor::L2NormTaskOp,fc::kernel::L2NormOp>(src.outputSlots[r.output].op))
    return "gather_partitioned_vector";
  if (home.get("storage_shape") || home.get("storage_offset")) return {};
  if (contraction && (i==2 || i==5) && v.dtype=="bf16" &&
      (text(home,"kind")=="token_partition_planar" || text(home,"kind")=="token_partition_east_first_planar"))
    return "gather_partitioned_vector";
  if (v.dtype!="f32" || text(home,"kind")!="fp32_quad_planar" ||
      text(home,"hemisphere")!="both" || wordPlaneCount(home)!=4) return {};
  if (contraction && (i==1 || i==4) && v.shape.size()==2 && v.shape[0]==1 &&
      shape.size()==2 && shape[1]==v.shape[1] && shape[1]>0 && shape[1]<=s.target.memory().bytes_per_word &&
      r.index%shape[1]==0) {
    for (I j=0;j<v.size();++j) if (v.refs[j].index!=r.index+j) return {};
    return "read_gate_row";
  }
  if (((contraction && i==3) || (alu && i==0 && node.outputs[0].dtype=="bf16" && r.output==4 &&
      llvm::isa<fc::kernel::ScaledMatvecOp>(src.outputSlots[r.output].op))) &&
      v.shape==shape && v.refs.isWholeProducer(r,v.size()) &&
      text(node.in[i],"kind")=="fp32_quad_planar" && text(node.in[i],"hemisphere")=="both")
    return "read_fp32_matrix";
  return {};
}
llvm::StringRef joinedWordContract(fc::plan::PlanHandoffOp edge,const Node &node,I i) const {
  const auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  if (!wide || !wide.getValue() || i<0 || i>=I(node.in.size()) || !node.in[i] ||
      i>=I(node.inputSlots.size()) || node.inputSlots[i].empty() ||
      !llvm::all_of(node.inputSlots[i],[&](const auto &slot) {
        return slot.op==node.inputSlots[i].front().op && llvm::isa<fc::kernel::VectorAluOp>(slot.op);
      })) return {};
  const auto &v=node.inputs[i];
  const I lanes=s.target.memory().bytes_per_word;
  if (lanes!=32 || v.shape.size()!=2 || v.shape[1]%lanes || text(node.in[i],"hemisphere")!="both") return {};
  auto owner=edge.getBuffer().getDefiningOp<fc::plan::PlanBufferOp>();
  const auto layout=text(node.in[i],"kind");
  if (v.size()>lanes) {
    auto choice=fc::plan::joinedChannelWord(owner,edge.getView(),layout,lanes);
    if (!choice.empty()) return choice;
  }
  auto choice=fc::plan::vectorRowTransfer(owner,edge.getView(),layout,lanes);
  if (choice=="read_contiguous_vector_rows") {
    const auto producers=v.refs.producers();
    if (v.shape[1]!=lanes || producers.size()!=1) return "gather_vector_row_words";
    for (I j=0;j<i;++j) {
      if (!separatePlanarPorts(node,i,j) || node.inputs[j].external()) continue;
      if (llvm::is_contained(node.inputs[j].refs.producers(),producers.front()))
        return "gather_vector_row_words";
    }
  }
  return choice;
}

// A scalar drain may exist on only one side. Select the SXM and the
// destination(s) from symbolic ports, before binding relay rows.
llvm::StringRef scalarPackRoute(Key source,const Node &reader,I operand,llvm::StringRef contract) const {
  auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  if (!wide || !wide.getValue() || !contract.starts_with("gather_") ||
      operand<0 || operand>=I(reader.in.size()) || !reader.in[operand] ||
      !fixedNativeDrain(source)) return {};
  const auto [layout,side]=fixedDrainLayout(source);
  return fc::plan::localScalarPackRoute(layout,side,text(reader.in[operand],"kind"),
                                        text(reader.in[operand],"hemisphere"));
}

bool canOverlapExternalScale(Node &node,I input) {
  if (input!=0 || !node.module || node.inputSlots.empty() ||
      node.inputSlots[0].size()!=1 || !planner.mxmBufferOverlap ||
      !s.target.supports_mxm_weight_activation_overlap()) return false;
  // At Kernel -> Plan the scale values may be unbound. The block FP8
  // projection still uses the same physical parameter route on every K32.
  if(node.inputs.size()>=2 && node.inputs[1].dtype=="f8E4M3FN" &&
     node.inputs[0].shape.size()==2 && node.inputs[0].dtype=="bf16" &&
     node.inputs[0].shape[0]>1 && node.inputs[0].shape[1]>s.target.throughput().mxm_rows)
    return true;
  auto op=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.inputSlots[0][0].op);
  return op && op.getKind()=="linear" && op.getInput()==node.function.getArgument(0) &&
      op.getConfig().get("rhs_block_scales") &&
      (op.getWeight().getType().getElementType().isInteger(8) ||
       llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType())) &&
      field(op.getConfig(),"m")>1 && field(op.getConfig(),"k")>s.target.throughput().mxm_rows;
}

bool allReadPageSumPairs(mlir::Value value) {
  return !value.use_empty() && llvm::all_of(value.getUsers(),[](mlir::Operation *user) {
    auto edge=llvm::dyn_cast<fc::plan::PlanHandoffOp>(user);
    if (!edge) return false;
    auto kind=edge.getView().getAs<mlir::StringAttr>("kind");
    return edge.getKind()=="direct_read" && kind && kind.getValue()=="fp32_page_sum_pair";
  });
}

#include "GraphOperandHandoff.inc"

mlir::OwningOpRef<mlir::ModuleOp> makeSymbolicHandoffs(Planner &source) {
  namespace plan=fc::plan;
  s.context.getOrLoadDialect<plan::PlanDialect>();
  mlir::OpBuilder b(&s.context);
  auto loc=b.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module=mlir::ModuleOp::create(loc);
  b.setInsertionPointToStart(module->getBody());
  (*module)->setAttr("ftlpu.plan.word_lanes",b.getI64IntegerAttr(s.target.memory().bytes_per_word));
  if(source.kernelHandoffPlan) {
    for (auto attr : (*source.kernelHandoffPlan)->getAttrs()) (*module)->setAttr(attr.getName(),attr.getValue());
    mlir::IRMapping remap;
    for(auto &op:*source.kernelHandoffPlan->getBody())b.clone(op,remap);
    if(auto tiling=(*source.kernelHandoffPlan)->getAttr("ftlpu.plan.tiling"))
      (*module)->setAttr("ftlpu.plan.tiling",tiling);
    if(auto reason=(*source.kernelHandoffPlan)->getAttr("ftlpu.plan.normalization_fallback"))
      (*module)->setAttr("ftlpu.plan.normalization_fallback",reason);
  }
  const auto buffer=[&](const Tensor &t,llvm::StringRef producer,Key key,llvm::StringRef layout,
                        llvm::StringRef hemisphere) {
    mlir::OperationState state(loc,plan::PlanBufferOp::getOperationName());
    state.addTypes(type(&s.context,t));
    state.addAttribute("producer",b.getStringAttr(producer));
    state.addAttribute("producer_index",b.getI64IntegerAttr(key.first));
    state.addAttribute("output",b.getI64IntegerAttr(key.second));
    state.addAttribute("layout",b.getStringAttr(layout));
    state.addAttribute("hemisphere",b.getStringAttr(hemisphere));
    return b.create(state)->getResult(0);
  };
  const auto use=[&](mlir::Value source,llvm::StringRef consumer,Key port,llvm::StringRef kind,
                     llvm::StringRef reason,mlir::DictionaryAttr view,mlir::DictionaryAttr ports) {
    mlir::OperationState state(loc,plan::PlanHandoffOp::getOperationName());
    state.addOperands(source);
    state.addAttribute("consumer",b.getStringAttr(consumer));
    state.addAttribute("consumer_index",b.getI64IntegerAttr(port.first));
    state.addAttribute("input",b.getI64IntegerAttr(port.second));
    state.addAttribute("kind",b.getStringAttr(kind));
    state.addAttribute("reason",b.getStringAttr(reason));
    state.addAttribute("view",view);
    state.addAttribute("ports",ports);
    b.create(state);
  };
  std::map<Key,mlir::Value> buffers;
  using ExternalRegion=std::tuple<I,I,std::string,V,std::string>;
  std::map<ExternalRegion,mlir::Value> externalRegions;
  std::map<I,I> nextRegion;
  const auto externalBuffer=[&](const Tensor &v) -> mlir::Value {
    ExternalRegion region{v.constant,v.sourceOffset,v.sourceView,v.shape,v.dtype};
    auto found=externalRegions.find(region);
    if (found!=externalRegions.end()) return found->second;
    auto value=buffer(v,"input."+std::to_string(v.constant),{-1,nextRegion[v.constant]++},
                      "checkpoint_region","external");
    value.getDefiningOp()->setAttr("source_offset_elements",b.getI64IntegerAttr(v.sourceOffset));
    if (!v.sourceView.empty()) value.getDefiningOp()->setAttr("source_view",b.getStringAttr(v.sourceView));
    externalRegions.emplace(std::move(region),value);
    return value;
  };
  // The owner and its handoff must agree. A mirrored product port reads
  // both physical copies, even when its logical row view is affine.
  const auto usesAffineView=[&](Key port) {
    return graphNativeReadPort(planner.nodes[port.first],port.second).empty() &&
        tilePortContract(port.first,port.second)!="read_mirrored_product_operand";
  };
  std::set<Key> affineSources;
  for (const auto &[port,edge]:planarHandoffs)
    if (usesAffineView(port))
      affineSources.insert(edge.source);
  const I pairWidth=2*s.target.memory().bytes_per_word;
  std::set<Key> pairedSources;
  std::set<I> localRowSums;
  std::set<Key> localRowSources;
  for (I i=0;i<I(planner.nodes.size());++i) {
    const auto &node=planner.nodes[i];
    const bool local=localRowSum(i);
    if (!node.pairedPageSum && !local) continue;
    if (local) localRowSums.insert(i);
    for (const auto &operand:node.inputs)
      for (Key key:operand.refs.producers()) {
        pairedSources.insert(key);
        if (local) localRowSources.insert(key);
      }
  }
  const auto empty=b.getDictionaryAttr({});
  for (I n=0;n<I(planner.nodes.size());++n) {
    const auto &node=planner.nodes[n];
    for (I o=0;o<I(node.outputs.size());++o) {
      Key key{n,o};
      const bool paired=pairedSources.count(key) || node.pairedPageSum;
      const bool quadWords=affineSources.count(key) && node.outputs[o].dtype=="f32";
      const auto layout=paired ? (node.outputs[o].dtype=="f32" ? "fp32_hemisphere_pair_planar" :
                                  "fp16_hemisphere_pair_planar") :
                        quadWords ? "fp32_quad_planar" : affineSources.count(key) ? "planar_words" : "existing_lowering";
      auto value=buffer(node.outputs[o],node.name,key,layout,(paired || quadWords)?"both":"allocator_selected");
      buffers.emplace(key,value);
    }
  }
  for (I n=0;n<I(planner.nodes.size());++n) {
    const auto &node=planner.nodes[n];
    for (I i=0;i<I(node.inputs.size());++i) {
      const auto &v=node.inputs[i];
      const Key port{n,i};
      if (v.external()) {
        auto value=externalBuffer(v);
        const bool prefetch=canOverlapExternalScale(planner.nodes[n],i);
        mlir::NamedAttrList ingressPorts;
        if (prefetch) ingressPorts.set("scale_ingress",b.getStringAttr("prefer_separate_slices"));
        if (i==0) if (auto geometry=symbolicIngress({n,0})) ingressPorts.set("c2c_ingress",geometry);
        auto ports=ingressPorts.getDictionary(&s.context);
        use(value,node.name,port,"external_load",prefetch ?
            "keep activation reads independent of the next block scale load" : "external input region",empty,ports);
      } else if (node.pairedPageSum || localRowSums.count(n)) {
        for (I group=0;group<v.shape[1]/pairWidth;++group) {
          const auto transfer=describePageSum(port,group);
          use(buffers.at(transfer.region.source),node.name,port,"direct_read",
              "each VXM head reads its native FP32 word on independent operand ports",
              transfer.view,transfer.ports);
        }
      } else if(i==0 && node.localNormalizationRows) {
        auto ports=b.getDictionaryAttr({b.getNamedAttr("contract",b.getStringAttr("local_sxm_word_input")),
            b.getNamedAttr("requires_independent_replay",b.getBoolAttr(true))});
        for(auto src:v.refs.producers())
          use(buffers.at(src),node.name,port,"direct_read","source word is local to the consuming SXM",
              normalizationWordView(b,v,src),ports);
      } else if (auto it=planarHandoffs.find(port);
                 it!=planarHandoffs.end() && usesAffineView(port)) {
        llvm::SmallVector<mlir::Attribute> independent;
        for (I other:concurrentReadPorts(node,i)) independent.push_back(b.getI64IntegerAttr(other));
        auto ports=b.getDictionaryAttr({b.getNamedAttr("distinct_from_inputs",b.getArrayAttr(independent))});
        mlir::NamedAttrList view(fc::analysis::encodePlanarRead(b,it->second.view));
        view.set("kind",b.getStringAttr("affine_word_view"));
        use(buffers.at(it->second.source),node.name,port,"direct_read","whole-word affine planar view",
            view.getDictionary(&s.context),ports);
      } else {
        const auto portContract=tilePortContract(n,i);
        if (portContract.empty() && std::getenv("FTLPU_GRAPH_PROGRESS")) {
          const auto r=v.refs.front();
          llvm::errs()<<"unmatched port "<<node.name<<" input "<<i<<" "<<v.dtype
                      <<" first="<<r.index<<" groups="<<v.refs.producers().size();
          if (node.module && node.in[i]) {
            llvm::errs()<<" target="<<node.in[i]<<" slots="<<node.inputSlots[i].size();
            for (auto slot:node.inputSlots[i]) llvm::errs()<<" "<<slot.op->getName();
          }
          llvm::errs()<<"\n";
        }
        for (const auto &[src,runs] : elementRuns(v)) {
          const auto contract=sourceReadContract(portContract,src);
          auto view=b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("element_runs")),
              b.getNamedAttr("elements",b.getI64IntegerAttr(v.size())),
              b.getNamedAttr("runs",b.getDenseI64ArrayAttr(runs))});
          const auto transfer=describeOperand(port,src,contract);
          use(buffers.at(src),node.name,port,transfer.kind(),transfer.reason(),view,transfer.ports);
        }
      }
    }
  }
  for (I i:externalOutputs) {
    const auto &result=finals[i];
    if (result.external()) {
      auto value=externalBuffer(result);
      use(value,"public_output",{-1,i},"public_output","caller-visible input region",empty,empty);
    } else for (const auto &[src,runs]:elementRuns(result)) {
      auto view=b.getDictionaryAttr({b.getNamedAttr("kind",b.getStringAttr("element_runs")),
          b.getNamedAttr("elements",b.getI64IntegerAttr(result.size())),
          b.getNamedAttr("runs",b.getDenseI64ArrayAttr(runs))});
      use(buffers.at(src),"public_output",{-1,i},"public_output","caller-visible logical result region",view,empty);
    }
  }
  // Choose replication after every reader, including caller-visible outputs,
  // is present. Writers advertise the ability to fill the peer on drain.
  for (const auto &[key,value]:buffers) {
    if (!localRowSources.count(key) && allReadPageSumPairs(value) && canWriteStripedProjection(planner.nodes[key.first],key.second))
      value.getDefiningOp()->setAttr("mxm_write_ports",b.getStringAttr("alternate_column_pair_banks"));
    const auto &writer=planner.nodes[key.first];
    if(auto port=windowPort(key.first))value.getDefiningOp()->setAttr("paired_window",port);
    if (writer.pairedColumnReader>=0) {
      value.getDefiningOp()->setAttr("paired_column_reader",b.getI64IntegerAttr(writer.pairedColumnReader));
      value.getDefiningOp()->setAttr("paired_column_drain",b.getStringAttr(
          writer.replicateColumns?"copy_missing_peer_columns":"opposite_local_reader"));
    }
    if ((!writer.normFeaturesInRows && !tokenWordWriter(writer)) || writer.planarNormEpsilon<=0) continue;
    auto owner=value.getDefiningOp<plan::PlanBufferOp>();
    auto reuse=plan::analyzePlanarPeerReuse(owner,s.target.memory().bytes_per_word);
    if (!reuse.savesTransfers()) continue;
    if (tightFitMemory) {peerFallbacks[key]="tight_fit_single_side";continue;}
    // A shared normalization word lives on both sides. Resolve its layout here so the
    // single-side normalization default below cannot overwrite that decision.
    if (tokenWordWriter(writer) && owner.getLayout()=="existing_lowering")
      owner->setAttr("layout",b.getStringAttr("fp16_pair_planar"));
    owner->setAttr("hemisphere",b.getStringAttr("both"));
    auto ports=b.getDictionaryAttr({
        b.getNamedAttr("from",b.getStringAttr("writer_side")),
        b.getNamedAttr("to",b.getStringAttr("opposite_side")),
        b.getNamedAttr("allocation_fallback",b.getStringAttr("local_read_peer_staging")),
        b.getNamedAttr("copy_once_after_producer",b.getUnitAttr()),
        b.getNamedAttr("producer_copy_words",b.getI64IntegerAttr(reuse.producerWords)),
        b.getNamedAttr("separate_reader_words",b.getI64IntegerAttr(reuse.readerWords)),
        b.getNamedAttr("reader_count",b.getI64IntegerAttr(reuse.readers)),
        b.getNamedAttr("public_uses",b.getI64IntegerAttr(reuse.publicUses))});
    use(value,writer.name+".peer_fill",{-1,key.second},"copy",
        "one producer-side peer fill transfers fewer words than staging the affine readers separately",empty,ports);
  }
  const auto joins=plannedJoinHomes();
  for (const auto &[key, value] : buffers) {
    auto owner=value.getDefiningOp<plan::PlanBufferOp>();
    if (planner.nodes[key.first].gatheredFifo || plannedMirroredMatrix(planner.nodes[key.first])) {
      const auto &home=joins.at(key);
      owner->setAttr("layout",b.getStringAttr(home.first));
      owner->setAttr("hemisphere",b.getStringAttr(home.second));
      auto mode=serialMatrixJoin(planner.nodes[key.first]);
      auto marker=mode=="stream_transpose_words"?"streamed_transpose_region":
                  mode=="read_mirrored_matrix_words"?"relative_matrix_view":"materialized_region";
      owner->setAttr(marker,b.getUnitAttr());
      continue;
    }
    if (writesLocalNormRows(key)) {
      if (owner.getLayout()=="existing_lowering")
        owner->setAttr("layout",b.getStringAttr("token_partition_planar"));
      owner->setAttr("hemisphere",b.getStringAttr("both"));
      owner->setAttr("row_ownership",b.getStringAttr("opposite_local_sxm_reader"));
      continue;
    }
    if (owner.getLayout()!="existing_lowering") continue;
    auto required=plan::fixedReaderLayout(owner);
    if (mlir::failed(required)) throw std::runtime_error("incompatible direct reader layouts at "+owner.getProducer().str());
    if (*required) {
      owner->setAttr("layout",b.getStringAttr(**required));
      owner->setAttr("hemisphere",b.getStringAttr("both"));
      owner->setAttr("reader_constrained",b.getUnitAttr());
    } else if (auto join=joins.find(key); join!=joins.end()) {
      owner->setAttr("layout",b.getStringAttr(join->second.first));
      owner->setAttr("hemisphere",b.getStringAttr(join->second.second));
      owner->setAttr("materialized_region",b.getUnitAttr());
    } else if (auto ingress=symbolicIngress(key)) {
      owner->setAttr("layout",ingress.get("layout"));
      owner->setAttr("hemisphere",ingress.get("hemisphere"));
      owner->setAttr("c2c_ingress",ingress);
    } else if (rotaryResult(key)) {
      owner->setAttr("layout",b.getStringAttr("fp16_pair_planar"));
      owner->setAttr("hemisphere",b.getStringAttr("opposite_source_word"));
      owner->setAttr("rotary_source_word",b.getI64IntegerAttr(key.second));
    } else if (tokenWordWriter(planner.nodes[key.first])) {
      owner->setAttr("layout",b.getStringAttr("fp16_pair_planar"));
      owner->setAttr("hemisphere",b.getStringAttr("opposite_source_word"));
      owner->setAttr("normalization_source_word",b.getI64IntegerAttr(key.second));
    } else if (fixedNativeDrain(key)) {
      const auto [layout,side]=fixedDrainLayout(key);
      owner->setAttr("layout",b.getStringAttr(layout));
      owner->setAttr("hemisphere",b.getStringAttr(side));
      owner->setAttr("writer_constrained",b.getUnitAttr());
      if (auto it=packedResultSides.find(key.first);it!=packedResultSides.end()) {
        owner->setAttr("packed_result_sides",b.getDenseI64ArrayAttr(it->second));
        if(auto spec=packedChains.find(key.first);spec!=packedChains.end()) {
          owner->setAttr("packed_scale_chains",b.getI64IntegerAttr(spec->second.count));
          owner->setAttr("packed_scale_layout",b.getStringAttr("independent_columns_to_row_stripes"));
        }
        const auto &result=planner.nodes[key.first].outputs[0];
        if (result.dtype=="bf16" && planner.policies.get("ftlpu.vxm_rne_boundaries"))
          owner->setAttr("packed_rne_fp32_words_per_side",b.getI64IntegerAttr(result.size()/64));
      }
    }
  }
  // Reader-constrained layouts are known only after considering all uses.
  // Now a remaining edge may be proven to supply a whole destination word.
  for (auto edge:(*module).getOps<plan::PlanHandoffOp>()) {
    if (edge.getKind()!="existing_lowering") continue;
    const I ni=field(edge->getAttrDictionary(),"consumer_index",-1);
    if (ni<0) continue;
    auto contract=joinedWordContract(edge,planner.nodes.at(ni),edge.getInputAttr().getInt());
    if (contract.empty()) continue;
    const bool direct=contract=="read_contiguous_vector_rows";
    auto owner=edge.getBuffer().getDefiningOp<plan::PlanBufferOp>();
    const Key key{integer(owner,"producer_index"),owner.getOutputAttr().getInt()};
    const auto transfer=describeOperand({ni,edge.getInputAttr().getInt()},key,contract);
    edge->setAttr("kind",b.getStringAttr(transfer.kind()));
    edge->setAttr("ports",transfer.ports);
    const auto reason=direct?"read contiguous producer rows through independent MEM queues":
        contract=="gather_scalar_columns"?"transpose packed producer columns to the scalar VXM input":
        contract=="gather_scalar_word_lanes"?"drain complete producer words to the saved scalar offsets":
        contract.contains("broadcast")?"broadcast the selected producer lanes into complete reader words":
        "assemble aligned producer words at the saved reader offsets";
    edge->setAttr("reason",b.getStringAttr(reason));
  }
  if (auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide"); wide && wide.getValue())
    (*module)->setAttr("ftlpu.plan.peer_relay",plan::peerRelayContract(b));
  if (mlir::failed(plan::verifySymbolicPlan(*module))) throw std::runtime_error("invalid symbolic graph plan");
  return module;
}

void writeSymbolicHandoffs(mlir::ModuleOp module,const fs::path &path) {
  std::error_code ec;
  if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
  llvm::raw_fd_ostream file(path.string(),ec);
  if (ec) throw std::runtime_error("cannot write graph plan: "+ec.message());
  module.print(file);
  file<<"\n";
  file.close();
  if (file.has_error()) throw std::runtime_error("failed to write graph plan");

}

// Both the one-shot pipeline and the standalone placement stage enter here.
// The latter supplies the parsed module from disk and bypasses plan selection.
// Match every tile endpoint, including caller-visible uses, to the source Kernel
// decomposition. Verify the descriptor once per source edge and pass the
// validated contracts straight to the binder. No physical layout is chosen.
using VerifiedOperands=std::map<mlir::Operation*,OperandHandoff>;
VerifiedOperands verifyTilePlanCoverage(mlir::ModuleOp module) {
  VerifiedOperands checked;
  namespace plan=fc::plan;
  std::map<Key,std::set<Key>> internal;
  std::map<Key,ElementRuns> relativeViews;
  std::map<Key,llvm::StringRef> verifiedPortContracts;
  std::map<Key,llvm::StringRef> savedFlashPorts;
  std::set<Key> external, produced, requiredLocal, local;
  const auto need=[&](Key port,const Tensor &t) {
    if (t.external()) external.insert(port);
    else for (auto source:t.refs.producers()) internal[port].insert(source);
  };
  for (I n=0;n<I(planner.nodes.size());++n) {
    const auto &node=planner.nodes[n];
    for (I o=0;o<I(node.outputs.size());++o) produced.emplace(n,o);
    for (I i=0;i<I(node.inputs.size());++i) need({n,i},node.inputs[i]);
    if (node.localNormalizationRows) requiredLocal.emplace(n,0);
  }
  for (I i:externalOutputs) need({-1,i},finals[i]);
  const auto joins=plannedJoinHomes();
  for (auto buffer:module.getOps<plan::PlanBufferOp>()) {
    if (buffer->getAttrOfType<mlir::StringAttr>("scope")) continue;
    auto index=buffer->getAttrOfType<mlir::IntegerAttr>("producer_index");
    if (!index) throw std::runtime_error("Plan buffer is missing its producer index");
    const Key key{index.getInt(),buffer.getOutputAttr().getInt()};
    if (key.first<0) {
      if (key.first!=-1 || buffer.getLayout()!="checkpoint_region" || buffer.getHemisphere()!="external")
        throw std::runtime_error("invalid external Plan buffer layout or index");
      continue;
    }
    if (!produced.erase(key) || buffer.getProducer()!=planner.nodes[key.first].name ||
        buffer.getBuffer().getType()!=type(&s.context,planner.nodes[key.first].outputs[key.second]))
      throw std::runtime_error("Plan result disagrees with the Kernel producer");
    const auto layout=buffer.getLayout();
    bool paired=planner.nodes[key.first].pairedPageSum, affine=false, peer=false;
    for (auto *use:buffer.getBuffer().getUsers()) {
      auto edge=llvm::cast<plan::PlanHandoffOp>(use);
      auto kind=edge.getView().getAs<mlir::StringAttr>("kind");
      paired|=kind && kind.getValue()=="fp32_page_sum_pair";
      affine|=kind && kind.getValue()=="affine_word_view";
      peer|=bool(edge.getPorts().get("copy_once_after_producer"));
    }
    const auto required=fc::plan::fixedReaderLayout(buffer);
    if (mlir::failed(required)) throw std::runtime_error("incompatible direct reader layouts");
    const bool localNorm=writesLocalNormRows(key);
    const auto rowRule=buffer->getAttrOfType<mlir::StringAttr>("row_ownership");
    if (bool(rowRule)!=localNorm || (rowRule && rowRule.getValue()!="opposite_local_sxm_reader"))
      throw std::runtime_error("invalid saved normalization result ownership at "+buffer.getProducer().str());
    const bool mirrored=planner.nodes[key.first].gatheredFifo || plannedMirroredMatrix(planner.nodes[key.first]);
    if (mirrored && (paired || localNorm || (required->has_value() && **required!=joins.at(key).first)))
      throw std::runtime_error("incompatible reader of a mirrored word matrix at "+buffer.getProducer().str());
    const bool pinned=!mirrored && !paired && !affine && !localNorm && required->has_value();
    if (buffer->hasAttr("reader_constrained")!=pinned)
      throw std::runtime_error("missing or unexpected reader layout constraint at "+buffer.getProducer().str());
    const bool unpinned=!paired && !affine && !localNorm && !pinned;
    const auto join=joins.find(key);
    const bool materialized=(mirrored || unpinned) && join!=joins.end();
    const auto mode=materialized?serialMatrixJoin(planner.nodes[key.first]):llvm::StringRef{};
    const bool streamed=mode=="stream_transpose_words", relative=mode=="read_mirrored_matrix_words";
    if (buffer->hasAttr("materialized_region")!=(materialized && !streamed && !relative) ||
        buffer->hasAttr("relative_matrix_view")!=relative ||
        buffer->hasAttr("streamed_transpose_region")!=streamed)
      throw std::runtime_error("missing or unexpected materialized region at "+buffer.getProducer().str());
    auto ingress=unpinned ? symbolicIngress(key) : mlir::DictionaryAttr{};
    if (buffer->getAttr("c2c_ingress")!=ingress)
      throw std::runtime_error("invalid saved C2C ingress geometry at "+buffer.getProducer().str());
    const auto &producerNode=planner.nodes.at(key.first);
    if(buffer->getAttr("paired_window")!=windowPort(key.first))
      throw std::runtime_error("Plan -> Tensor requires replanning: inconsistent paired window at "+buffer.getProducer().str());
    const auto columnReader=buffer->getAttrOfType<mlir::IntegerAttr>("paired_column_reader");
    const auto columnDrain=buffer->getAttrOfType<mlir::StringAttr>("paired_column_drain");
    if (bool(columnReader)!=(producerNode.pairedColumnReader>=0) || bool(columnDrain)!=bool(columnReader) ||
        (columnReader && (columnReader.getInt()!=producerNode.pairedColumnReader ||
         columnDrain.getValue()!=(producerNode.replicateColumns?"copy_missing_peer_columns":"opposite_local_reader"))))
      throw std::runtime_error("Plan -> Tensor requires replanning: inconsistent paired VXM columns at "+buffer.getProducer().str());
    const bool rotary=unpinned && rotaryResult(key);
    auto rotaryWord=buffer->getAttrOfType<mlir::IntegerAttr>("rotary_source_word");
    if (bool(rotaryWord)!=rotary || (rotary && rotaryWord.getInt()!=key.second))
      throw std::runtime_error("invalid saved RoPE drain word at "+buffer.getProducer().str());
    const bool normWord=unpinned && tokenWordWriter(planner.nodes[key.first]);
    auto word=buffer->getAttrOfType<mlir::IntegerAttr>("normalization_source_word");
    // The source-word side rule is exclusive to a one-sided drain. For a
    // mirrored word the validated copy edge supplies the placement contract.
    if (bool(word)!=(normWord && !peer) || (word && word.getInt()!=key.second))
      throw std::runtime_error("invalid saved RMSNorm drain word at "+buffer.getProducer().str());
    const bool writer=unpinned && fixedNativeDrain(key);
    if (buffer->hasAttr("writer_constrained")!=writer)
      throw std::runtime_error("missing or unexpected fixed writer contract at "+buffer.getProducer().str());
    auto packed=packedResultSides.find(key.first);
    const auto spec=packedChains.find(key.first);
    const auto chainCount=buffer->getAttrOfType<mlir::IntegerAttr>("packed_scale_chains");
    if(bool(chainCount)!=(spec!=packedChains.end()) || (chainCount &&
        (chainCount.getInt()!=spec->second.count ||
         buffer->getAttr("packed_scale_layout")!=s.b.getStringAttr("independent_columns_to_row_stripes"))))
      throw std::runtime_error("invalid packed scale chain layout at "+buffer.getProducer().str());
    auto sides=buffer->getAttrOfType<mlir::DenseI64ArrayAttr>("packed_result_sides");
    if (bool(sides)!=(packed!=packedResultSides.end()) ||
        (sides && !llvm::equal(sides.asArrayRef(),packed->second)))
      throw std::runtime_error("invalid packed VXM result row owners at "+buffer.getProducer().str());
    const auto writerHome=writer ? fixedDrainLayout(key) : std::pair<std::string,std::string>{};
    const llvm::StringRef expected=mirrored ? llvm::StringRef(join->second.first) : paired ? (buffer.getBuffer().getType().getElementType().isF32() ?
        "fp32_hemisphere_pair_planar" : "fp16_hemisphere_pair_planar") :
        affine ? (buffer.getBuffer().getType().getElementType().isF32() ? llvm::StringRef("fp32_quad_planar") : llvm::StringRef("planar_words")) : localNorm ? llvm::StringRef("token_partition_planar") :
        pinned ? **required : materialized ? llvm::StringRef(join->second.first) :
        ingress ? ingress.getAs<mlir::StringAttr>("layout").getValue() : rotary || normWord ? llvm::StringRef("fp16_pair_planar") : writer ? llvm::StringRef(writerHome.first) : llvm::StringRef("existing_lowering");
    const auto side=materialized ? join->second.second : ingress ? text(ingress,"hemisphere") :
                            normWord && peer ? "both" :
                            rotary || normWord ? "opposite_source_word" : writer ? writerHome.second :
                            (localNorm || pinned || paired || peer || (affine && buffer.getBuffer().getType().getElementType().isF32()) ? "both" : "allocator_selected");
    if (layout!=expected || buffer.getHemisphere()!=side)
      throw std::runtime_error("Plan layout or hemisphere disagrees with the ports of "+buffer.getProducer().str());
  }
  if (!produced.empty()) throw std::runtime_error("Plan is missing a Kernel tile result");
  std::map<Key,bool> pairedOperand;
  for (auto edge:module.getOps<plan::PlanHandoffOp>()) {
    if (edge.getPorts().getAs<mlir::StringAttr>("scope")) continue;
    auto owner=edge.getBuffer().getDefiningOp<plan::PlanBufferOp>();
    auto id=edge->getAttrOfType<mlir::IntegerAttr>("consumer_index");
    if (!id) throw std::runtime_error("Plan edge is missing its consumer index");
    Key port{id.getInt(),edge.getInputAttr().getInt()};
    Key source{integer(owner,"producer_index"),owner.getOutputAttr().getInt()};
    if (edge.getKind()=="copy" && edge.getPorts().get("copy_once_after_producer")) {
      if (source.first<0 || port!=Key{-1,source.second} ||
          edge.getConsumer()!=planner.nodes.at(source.first).name+".peer_fill" ||
          !edge.getPorts().getAs<mlir::StringAttr>("allocation_fallback"))
        throw std::runtime_error("invalid producer-side peer fill");
      continue;
    }
    const bool out=port.first==-1;
    if ((out && (!externalOutputs.count(port.second) || edge.getKind()!="public_output" ||
                 edge.getConsumer()!="public_output")) ||
        (!out && (port.first<0 || port.first>=I(planner.nodes.size()) ||
                  edge.getConsumer()!=planner.nodes[port.first].name ||
                  port.second>=I(planner.nodes[port.first].inputs.size()))))
      throw std::runtime_error("unrecognized consumer port in tile Plan");
    const Tensor &t=out ? finals.at(port.second) : planner.nodes[port.first].inputs.at(port.second);
    if (t.external()) {
      auto name=owner->getAttrOfType<mlir::StringAttr>("source_view");
      auto ingress=!out && port.second==0 ? symbolicIngress({port.first,0}) : mlir::DictionaryAttr{};
      if (edge.getPorts().get("c2c_ingress")!=ingress)
        throw std::runtime_error("invalid saved C2C input port at "+edge.getConsumer().str());
      if (!edge.getView().empty() || !external.erase(port) || source.first!=-1 || owner.getProducer()!="input."+std::to_string(t.constant) ||
          owner.getBuffer().getType()!=type(&s.context,t) ||
          integer(owner,"source_offset_elements",-1)!=t.sourceOffset ||
          (name ? name.getValue().str() : std::string{})!=t.sourceView ||
          (!out && edge.getKind()!="external_load"))
        throw std::runtime_error("Plan external region disagrees with its input tensor");
      continue;
    }
    auto variant=edge.getView().getAs<mlir::StringAttr>("kind");
    const bool elementView=variant && variant.getValue()=="element_runs";
    if(!out && !port.second && planner.nodes[port.first].independentActivationSides) {
      const auto saved=edge.getPorts().getAs<mlir::StringAttr>("contract");
      if(!elementView || edge.getKind()!="direct_read" || !saved ||
          saved.getValue()!="read_projection_words")
        throw std::runtime_error("split activation requires a direct projection word per source");
    }
    if (elementView || out || edge.getKind()=="existing_lowering") {
      if (!relativeViews.count(port)) relativeViews.emplace(port,elementRuns(t));
      const auto &views=relativeViews.at(port);
      auto runs=edge.getView().getAs<mlir::DenseI64ArrayAttr>("runs");
      if (!elementView || !runs || !views.count(source) ||
          field(edge.getView(),"elements")!=t.size() || runs.asArrayRef()!=llvm::ArrayRef<I>(views.at(source)))
        throw std::runtime_error("Plan changes relative elements at "+edge.getConsumer().str()+" input "+std::to_string(port.second));
      if (!out) {
        // All contributing edges share one reader and the same complete
        // operand. Check its geometry once, then verify every saved edge.
        auto [selected,inserted]=verifiedPortContracts.try_emplace(port);
        if (inserted) {
          // Older Plans explicitly materialize the entire activation port.
          // Recheck gather legality and bind all sources to the same choice.
          auto requested=edge.getPorts().getAs<mlir::StringAttr>("contract");
          const bool gather=requested && requested.getValue()=="gather_projection_activation_words";
          const bool staged=requested && requested.getValue()=="gather_serial_vector_operand";
          const bool reduction=requested && requested.getValue()=="gather_fp32_reduction_rows";
          // Old Plans pin mirrored exits to east. Never reinterpret a saved
          // hemisphere or override single-owner and padding restrictions.
          const bool mirrorKey=requested && requested.getValue()=="read_fifo_west_words";
          selected->second=tilePortContract(port.first,port.second,!gather,!staged,!reduction,mirrorKey);
        }
        auto contract=sourceReadContract(selected->second,source);
        if (contract.empty()) contract=joinedWordContract(edge,planner.nodes[port.first],port.second);
        auto saved=edge.getPorts().getAs<mlir::StringAttr>("contract");
        // Direct reads require a lane-preserving Q layout or a live K/V
        // predecessor. A saved Plan may choose to prepare the port instead.
        // Every source of the same port must agree on that choice.
        if ((contract=="read_flash_query_words" || contract=="gather_flash_query_tile" ||
             contract=="read_resident_flash_kv" || contract=="gather_flash_kv_tile") && saved) {
          const auto choice=saved.getValue();
          if ((contract=="read_flash_query_words" && choice=="gather_flash_query_tile") ||
              (contract=="read_resident_flash_kv" && choice=="gather_flash_kv_tile"))
            contract=choice;
          auto [prior,first]=savedFlashPorts.emplace(port,choice);
          if (!first && prior->second!=choice)
            throw std::runtime_error("mixed Flash preparations on one port at "+edge.getConsumer().str());
        }
        const auto transfer=describeOperand(port,source,contract);
        if (edge.getKind()!=transfer.kind() || edge.getPorts()!=transfer.ports)
          throw std::runtime_error("invalid saved tile operand at "+edge.getConsumer().str()+" input "+std::to_string(port.second));
        checked.emplace(edge.getOperation(),transfer);
      }
    }
    const bool group=variant && variant.getValue()=="fp32_page_sum_pair";
    // Several pair views can serve one input, but a second handoff
    // protocol on that same port could overwrite the saved mapping.
    const auto [pairIt,freshPort]=pairedOperand.emplace(port,group);
    if (!freshPort && pairIt->second!=group)
      throw std::runtime_error("mixed native-pair and ordinary reads at "+edge.getConsumer().str());
    // A page-sum operand can read several word pairs from the same result.
    if (!internal[port].count(source) && !group)
      throw std::runtime_error("wrong or duplicate symbolic producer for "+edge.getConsumer().str());
    if (!out && edge.getKind()!="direct_read" && edge.getKind()!="existing_lowering" && edge.getKind()!="sr_forward" && !(elementView && edge.getKind()=="copy"))
      throw std::runtime_error("unsupported tile port contract "+edge.getKind().str());
    if (edge.getKind()=="direct_read" && (!variant || (variant.getValue()!="source_word_runs" &&
        variant.getValue()!="affine_word_view" && !elementView && !group)))
      throw std::runtime_error("unsupported tile read mapping");
    internal[port].erase(source);
    if (auto c=edge.getPorts().getAs<mlir::StringAttr>("contract"))
      if (c.getValue()=="local_sxm_word_input") local.insert(port);
  }
  if (!external.empty() || local!=requiredLocal ||
      llvm::any_of(internal,[](const auto &entry){return !entry.second.empty();}))
    throw std::runtime_error("incomplete Plan: missing a Kernel consumer, public output or local SXM input");
  return checked;
}

void bindSymbolicHandoffs(mlir::ModuleOp module) {
  namespace plan=fc::plan;
  mlir::Builder b(&s.context);
  const I pairWidth=2*s.target.memory().bytes_per_word;
  if (mlir::failed(plan::verifySymbolicPlan(module))) throw std::runtime_error("invalid saved graph plan");
  if (module->getAttrOfType<mlir::IntegerAttr>("ftlpu.plan.word_lanes").getInt()!=s.target.memory().bytes_per_word)
    throw std::runtime_error("Plan word width differs from the physical target");
  auto relay=module->getAttrOfType<mlir::DictionaryAttr>("ftlpu.plan.peer_relay");
  auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  if (bool(relay) != bool(wide && wide.getValue()))
    throw std::runtime_error("saved graph Plan lacks the selected transport contract or selects an unavailable transport");
  if (relay) peerRelayPlanes=relay.getAs<mlir::DenseI64ArrayAttr>("word_planes");
  const auto checked=verifyTilePlanCoverage(module);
  constrainedHomes.clear();
  joinedRegions.clear();
  ingressGeometry.clear();
  for (auto edge:module.getOps<plan::PlanHandoffOp>()) {
    if (auto ingress=edge.getPorts().getAs<mlir::DictionaryAttr>("c2c_ingress"))
      ingressGeometry[{integer(edge,"consumer_index"),0}]=ingress;
  }
  oppositeRotaryDrains.clear();
  oppositeNormWordDrains.clear();
  localNormResults.clear();
  for (auto buffer:module.getOps<plan::PlanBufferOp>()) {
    if (auto ingress=buffer->getAttrOfType<mlir::DictionaryAttr>("c2c_ingress")) {
      Key key{integer(buffer,"producer_index"),buffer.getOutputAttr().getInt()};
      ingressGeometry[key]=ingress;
      constrainedHomes[key]={buffer.getLayout().str(),buffer.getHemisphere().str()};
    }
    if (buffer->hasAttr("rotary_source_word"))
      oppositeRotaryDrains.emplace(integer(buffer,"producer_index"),buffer.getOutputAttr().getInt());
    if (buffer->hasAttr("normalization_source_word"))
      oppositeNormWordDrains.emplace(integer(buffer,"producer_index"),buffer.getOutputAttr().getInt());
    if (buffer->hasAttr("materialized_region") || buffer->hasAttr("streamed_transpose_region") || buffer->hasAttr("relative_matrix_view")) {
      Key key{integer(buffer,"producer_index"),buffer.getOutputAttr().getInt()};
      joinedRegions[key]={buffer.getLayout().str(),buffer.getHemisphere().str()};
      constrainedHomes[key]=joinedRegions.at(key);
    }
    if (!buffer->hasAttr("reader_constrained") && !buffer->hasAttr("row_ownership") &&
        !buffer->hasAttr("writer_constrained")) continue;
    Key key{integer(buffer,"producer_index"),buffer.getOutputAttr().getInt()};
    if (buffer->hasAttr("row_ownership")) {
      localNormResults.insert(key);
      constrainedHomes[key]={"token_partition_planar","both"};
    } else {
      if (retainsMxmAccumulator(key)) continue;
      constrainedHomes[key]={buffer.getLayout().str(),buffer.getHemisphere().str()};
      if (!buffer->hasAttr("writer_constrained")) continue;
      auto &node=planner.nodes[key.first];
      // Graph-native units allocate their drains during physical planning.
      if (node.planarBf16Product || node.projectionBias) continue;
      auto &drain=node.out[key.second];
      drain=s.change(drain,J{{"kind",buffer.getLayout().str()},{"hemisphere",buffer.getHemisphere().str()}});
      node.outputSlots[key.second].set(drain);
    }
  }
  stateFeedbackReads.clear();
  contiguousRowReads.clear();
  graphNativeReadPorts.clear();
  selectedPackRoutes.clear();
  independentMatrixPorts.clear();
  independentMatrixPeers.clear();
  repeatedProjectionRows.clear();
  stripedProjectionPorts.clear();
  flashQueryReaders.clear();
  flashKvPreparation.clear();
  plannedScalarTables.clear();
  serialMatrixReads.clear();
  mxmRhsReads.clear();
  mxmWholeLhsReads.clear();
  mxmPartialReads.clear();
  projectionWordOwners.clear();
  convWindowReads.clear();
  pairedProjectionReads.clear();
  projectionWordReaders.clear();
  explicitGathers.clear();
  savedFifoReadSides.clear();
  scalarColumnGathers.clear();
  planarHandoffs.clear();
  sharedPlanarResults.clear();
  peerAlternatives.clear();
  competingReadPorts.clear();
  pageSumReads.clear();
  localSumRhs.clear();
  stripedPageSumSources.clear();
  independentProjectionScales.clear();
  for(auto &n:planner.nodes)n.localNormalizationRows=false;
  std::map<Key,std::vector<Ref>> normWords;
  struct RelativeRun { I offset; Ref source; I count, stride; };
  std::map<Key,std::vector<RelativeRun>> savedViews;
  for (auto edge:module.getOps<plan::PlanHandoffOp>()) {
    if(edge.getPorts().getAs<mlir::StringAttr>("scope")==b.getStringAttr("kernel_ssa"))continue;
    if(edge.getPorts().getAs<mlir::StringAttr>("contract")==b.getStringAttr("local_sxm_word_input")) {
      decodeNormalizationTileEdge(edge,normWords);continue;
    }
    auto owner=edge.getBuffer().getDefiningOp<plan::PlanBufferOp>();
    if (auto pref=edge.getPorts().get("scale_ingress")) {
      const I n=integer(edge,"consumer_index"), i=edge.getInputAttr().getInt();
      if (pref!=b.getStringAttr("prefer_separate_slices") || edge.getKind()!="external_load" ||
          n<0 || n>=I(planner.nodes.size()) || !canOverlapExternalScale(planner.nodes[n],i))
        throw std::runtime_error("invalid external projection scale ingress contract");
      independentProjectionScales.insert(n);
    }
    Key source{integer(owner,"producer_index"),owner.getOutputAttr().getInt()};
    if (edge.getView().getAs<mlir::StringAttr>("kind")==b.getStringAttr("element_runs")) {
      const Key port{integer(edge,"consumer_index"),edge.getInputAttr().getInt()};
      auto runs=edge.getView().getAs<mlir::DenseI64ArrayAttr>("runs");
      auto &mapping=savedViews[port];
      for (size_t j=0;j<runs.size();j+=4)
        mapping.push_back({runs[j],{source.first,source.second,runs[j+1]},runs[j+2],runs[j+3]});
      if (port.first>=0) bindOperandHandoff(checked.at(edge.getOperation()),runs);
      continue;
    }
    if (edge.getView().getAs<mlir::StringAttr>("kind")==b.getStringAttr("fp32_page_sum_pair")) {
      const I consumer=integer(edge,"consumer_index");
      const I arg=edge.getInputAttr().getInt(),group=field(edge.getView(),"consumer_pair",-1);
      const auto &node=planner.nodes.at(consumer);
      if ((!node.pairedPageSum && !localRowSum(consumer)) || edge.getConsumer()!=node.name ||
          owner.getProducer()!=planner.nodes.at(source.first).name)
        throw std::runtime_error("invalid partial-sum operand at "+node.name);
      const auto transfer=describePageSum({consumer,arg},group);
      if (source!=transfer.region.source || edge.getView()!=transfer.view || edge.getPorts()!=transfer.ports)
        throw std::runtime_error("stored partial-sum region does not match its Kernel operand: "+node.name);
      if (!pageSumReads.emplace(PageSumPort{consumer,arg,group},transfer.region).second)
        throw std::runtime_error("duplicate FP32 page-sum input pair");
      continue;
    }
    if (edge.getKind()=="copy" && edge.getPorts().get("copy_once_after_producer")) {
      const auto &writer=planner.nodes.at(source.first);
      if ((!(source.second==0 && writer.normFeaturesInRows) && !tokenWordWriter(writer)) || writer.planarNormEpsilon<=0 ||
          owner.getHemisphere()!="both" ||
          edge.getPorts().getAs<mlir::StringAttr>("from")!=b.getStringAttr("writer_side") ||
          edge.getPorts().getAs<mlir::StringAttr>("to")!=b.getStringAttr("opposite_side") ||
          edge.getPorts().getAs<mlir::StringAttr>("allocation_fallback")!=b.getStringAttr("local_read_peer_staging") ||
          !sharedPlanarResults.insert(source).second)
        throw std::runtime_error("unsupported or duplicate producer-side peer fill at "+writer.name);
      peerAlternatives[source]=edge.getPorts().getAs<mlir::StringAttr>("allocation_fallback").getValue().str();
    }
    if (edge.getKind()!="direct_read") continue;
    if (edge.getView().getAs<mlir::StringAttr>("kind")!=b.getStringAttr("affine_word_view")) continue;
    Key port{integer(edge,"consumer_index"),edge.getInputAttr().getInt()};
    auto wrapped=b.getDictionaryAttr({b.getNamedAttr("planar_read",edge.getView())});
    bindSymbolicWordRead(edge,source,port,*fc::analysis::decodePlanarRead(wrapped));
  }
  for (auto buffer:module.getOps<plan::PlanBufferOp>()) {
    if (auto writing=buffer->getAttr("mxm_write_ports")) {
      Key key{integer(buffer,"producer_index"),buffer.getOutputAttr().getInt()};
      if (writing!=b.getStringAttr("alternate_column_pair_banks") || key.first<0 ||
          !allReadPageSumPairs(buffer.getBuffer()) || !canWriteStripedProjection(planner.nodes.at(key.first),key.second))
        throw std::runtime_error("invalid MXM result bank contract at "+buffer.getProducer().str());
      stripedPageSumSources.insert(key);
    }
    if (buffer.getLayout()=="planar_words" && buffer.getHemisphere()=="both" &&
        !sharedPlanarResults.count({integer(buffer,"producer_index"),buffer.getOutputAttr().getInt()}))
      throw std::runtime_error("mirrored planar result lacks its producer-side peer fill at "+buffer.getProducer().str());
  }
  for (I n=0;n<I(planner.nodes.size());++n) {
    const auto &consumer=planner.nodes[n];
    if (!consumer.pairedPageSum) {
      if (!pageSumReads.count({n,0,0}) && !pageSumReads.count({n,1,0})) continue;
      for (I arg=0;arg<2;++arg) {
        auto it=pageSumReads.find({n,arg,0});
        if (it==pageSumReads.end() || stripedPageSumSources.count(it->second.source))
          throw std::runtime_error("split row sum needs two native unstriped operands at "+consumer.name);
      }
    }
    for (I arg=0;arg<2;++arg)
      for (I group=0;group<consumer.inputs[arg].shape.at(1)/pairWidth;++group)
        if (!pageSumReads.count({n,arg,group}))
          throw std::runtime_error("stored Plan is missing a partial-sum operand for "+consumer.name);
  }
  for (auto &[port,runs]:savedViews) {
    auto &operand=port.first<0 ? finals.at(port.second) : planner.nodes.at(port.first).inputs.at(port.second);
    llvm::sort(runs,[](const auto &a,const auto &b){return a.offset<b.offset;});
    TensorRefs refs;
    for (const auto &run:runs) {
      if (I(refs.size())!=run.offset) throw std::runtime_error("gap or overlap between saved producer regions");
      if (run.stride==1) refs.append(TensorRefs::contiguous(run.source,run.count),0,run.count);
      else for (I i=0;i<run.count;++i) refs.push_back({run.source.node,run.source.output,run.source.index+i*run.stride});
    }
    if (I(refs.size())!=operand.size()) throw std::runtime_error("incomplete saved operand view");
    operand.refs=std::move(refs);
  }
  // Resolve address-only joins back to their allocation owners before the
  // first address is chosen. Distinct rows on the same MEM ICU still serialize.
  const auto matrixOwner=[&](Key value) {
    while (value.first>=0 && value.second==0) {
      const auto port=graphNativeReadPorts.find({value.first,0});
      if (port==graphNativeReadPorts.end() ||
          (port->second!="stream_transpose_words" && port->second!="read_mirrored_matrix_words"))
        break;
      const auto &input=planner.nodes.at(value.first).inputs.at(0);
      const auto sources=input.refs.producers();
      if (sources.size()!=1 || sources.front().first>=value.first)
        throw std::runtime_error("saved matrix view requires one earlier storage owner");
      value=sources.front();
    }
    return value;
  };
  directReadQueuePeers.clear();
  for (const auto &[port,read]:contiguousRowReads) {
    for (auto other:competingReadPorts[read.first]) {
      auto peer=contiguousRowReads.find(other);
      if (peer==contiguousRowReads.end()) continue;
      directReadQueuePeers[read.first].insert(peer->second.first);
      directReadQueuePeers[peer->second.first].insert(read.first);
    }
  }
  for (const auto &[value,ports]:competingReadPorts) {
    for (Key port:ports) {
      auto reader=serialMatrixReads.find(port);
      const bool directVector=stateFeedbackReads.count(port);
      if (!directVector && (reader==serialMatrixReads.end() || reader->second.contract!="read_mirrored_product_operand")) continue;
      for (Key peer:planner.nodes.at(port.first).inputs.at(port.second).refs.producers()) {
        const Key lhs=matrixOwner(value),rhs=matrixOwner(peer);
        // A mirrored weight and its activation can both be loaded by
        // C2C. Even without an intervening view their ICUs must differ.
        if (!directVector && lhs==value && rhs==peer &&
            !planner.nodes[lhs.first].inputs.front().external()) continue;
        if (lhs==rhs) throw std::runtime_error("independent read ports resolve to the same saved buffer");
        directReadQueuePeers[lhs].insert(rhs);
        directReadQueuePeers[rhs].insert(lhs);
      }
    }
  }
  // A resident weight read needs disjoint queues from its activation and
  // carried sum. Either producer may receive a physical address first.
  const auto reserveWeightPeers=[&](Key port,Key weight) {
    const auto &node=planner.nodes[port.first];
    for (I i=0;i<I(node.inputs.size());++i) {
      const Key reader{port.first,i};
      const auto saved=serialMatrixReads.find(reader);
      const bool mirrored=saved!=serialMatrixReads.end() &&
                          saved->second.contract=="read_mirrored_product_operand";
      if (!mxmWholeLhsReads.count(reader) && !mxmPartialReads.count(reader) && !mirrored) continue;
      for (Key peer:node.inputs[i].refs.producers()) {
        independentMatrixPeers[weight].insert(peer);
        independentMatrixPeers[peer].insert(weight);
        if (mirrored) {
          const auto owner=matrixOwner(peer);
          directReadQueuePeers[owner].insert(weight);
          directReadQueuePeers[weight].insert(owner);
        }
      }
    }
  };
  for (const auto &[port,segments]:mxmRhsReads)
    for (const auto &segment:segments) reserveWeightPeers(port,segment.first);
  for (const auto &[port,read]:serialMatrixReads) {
    if (read.contract!="read_mxm_weight_columns") continue;
    const auto ref=planner.nodes[port.first].inputs[port.second].refs.front();
    reserveWeightPeers(port,{ref.node,ref.output});
  }
  bindNormalizationTileWords(normWords);
}
