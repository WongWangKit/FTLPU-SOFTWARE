// Matched dense attention is decomposed before physical allocation. Preserve
// the established BF16 projection/bias/RoPE boundaries, and retain KV results
// as ordinary graph values rather than host-produced intermediate tensors.
bool planarAttentionEligible(fc::kernel::AttentionGraph &a) {
  const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  const I d=a.query_rope.getHeadDim();
  const auto ordinary=[&](fc::kernel::RopeOp op) {
    const I rotary=integer(op,"rotary_dim",op.getHeadDim());
    const auto interleaved=op->getAttrOfType<mlir::BoolAttr>("interleaved");
    const auto inverse=op->getAttrOfType<mlir::BoolAttr>("inverse");
    const auto factor=op->getAttrOfType<mlir::FloatAttr>("attention_factor");
    return !(interleaved && interleaved.getValue()) && !(inverse && inverse.getValue()) &&
        (!factor || factor.getValueAsDouble()==1.) &&
        rotary>0 && rotary<=d && rotary%64==0 && integer(op,"rotary_offset",0)==0 &&
        integer(op,"position_offset",0)==0 && !op->hasAttr("inverse_frequencies");
  };
  // Preserve every observable. The initial adapter handles the O output and
  // the post-RoPE Q/K/V tensors; other diagnostic taps retain their old path.
  for(auto *op:a.operations)for(auto value:op->getResults()) {
    if(value==a.output.getResult() || value==a.query_rope.getResult() ||
       value==a.key_rope.getResult() || value==a.value_reshape.getResult())continue;
    if(llvm::any_of(value.getUsers(),[&](auto *user){return !llvm::is_contained(a.operations,user);}))return false;
  }
  // Bias with head normalization still retains its established path. Partial
  // RoPE instead materializes BF16 bias before rotating only the prefix.
  if((a.query_bias && a.query_norm) || (a.key_bias && a.key_norm))return false;
  for(auto op:{a.query,a.key,a.value,a.output})
    if(!op.getLhs().getType().getElementType().isBF16() || !op.getRhs().getType().getElementType().isInteger(8))return false;
  return wide && wide.getValue() && a.query.getM()==32 &&
      (d==64 || d==128 || d==256) && a.key_rope.getHeads()%2==0 && ordinary(a.query_rope) && ordinary(a.key_rope);
}

std::vector<Tensor> lowerPlanarAttention(const std::string &name,
    fc::kernel::AttentionGraph &a,mlir::func::FuncOp function,const std::vector<Tensor>& inputs) {
  const auto argument=[&](mlir::Value value)->const Tensor& {
    const auto arg=llvm::dyn_cast<mlir::BlockArgument>(value);
    if(!arg)throw std::runtime_error("planar attention expects graph-owned operands");
    return inputs.at(arg.getArgNumber());
  };
  const auto projection=[&](const std::string &label,fc::kernel::MatmulOp op,const Tensor& x) {
    Tensor out;out.shape={I(op.getM()),I(op.getN())};out.dtype="bf16";
    return lowerProjection(name+label,x,argument(op.getRhs()),out,op->getAttrDictionary());
  };
  const auto ty=[&](const Tensor &x){std::string value;llvm::raw_string_ostream os(value);type(&context,x).print(os);return value;};
  const I h=a.query_rope.getHeads(),kh=a.key_rope.getHeads(),d=a.query_rope.getHeadDim();
  const auto normalize=[&](const std::string &label,Tensor x,fc::kernel::RmsNormOp norm,I heads) {
    if(!norm)return x;
    const auto gamma=argument(norm.getWeight());
    std::string epsilon;llvm::raw_string_ostream os(epsilon);norm.getEpsilonAttr().print(os);
    std::vector<Tensor> parts;
    // Each semantic head owns one reduction axis. Source columns are views;
    // the common RMSNorm planner chooses its planar ingress/output homes.
    for(I head=0;head<heads;++head) {
      auto row=sliceColumns(x,head*d,d);const auto rt=ty(row),gt=ty(gamma);
      const auto source="module { func.func @head(%x: "+rt+", %g: "+gt+") -> "+rt+
          " { %o = ftlpu.kernel.rms_norm %x, %g {axis = -1 : i64, epsilon = "+epsilon+
          "} : ("+rt+", "+gt+") -> "+rt+" return %o : "+rt+" } }";
      parts.push_back(lower(J{{"name",name+label+std::to_string(head)},{"kernel",source}}, {row,gamma},{row})[0]);
    }
    return concat(parts,1);
  };
  const auto partialBias=[&](const std::string &label,Tensor x,const Tensor *&bias,I rotary) {
    if(!bias || rotary==d)return x;
    auto b=*bias;b.shape={1,x.shape.back()};
    x=deltaAlu(name+label,x,b,"add",false,"bf16",true,true);
    nodes.back().function->setAttr("ftlpu.vector_independent_ports",mlir::BoolAttr::get(&context,true));
    // The unrotated tail also owns the bias. Passing it again to the fused
    // full-width product path would introduce different rounding boundaries.
    bias=nullptr;
    return x;
  };
  const Tensor *qb=a.query_bias?&argument(a.query_bias->getOperand(1)):nullptr;
  auto q=partialBias(".query_bias",projection(".query",a.query,argument(a.query.getLhs())),qb,integer(a.query_rope,"rotary_dim",d));
  q=normalize(".query_norm.head",q,a.query_norm,h);q.shape={32,h,d};
  q=lowerHalfSplitRotary(name+".query_rope",q,integer(a.query_rope,"rotary_dim",d),0,a.query_rope.getTheta().convertToFloat(),false,0,true,qb);
  const Tensor *kb=a.key_bias?&argument(a.key_bias->getOperand(1)):nullptr;
  auto k=partialBias(".key_bias",projection(".key",a.key,argument(a.key.getLhs())),kb,integer(a.key_rope,"rotary_dim",d));
  k=normalize(".key_norm.head",k,a.key_norm,kh);k.shape={32,kh,d};
  k=lowerHalfSplitRotary(name+".key_rope",k,integer(a.key_rope,"rotary_dim",d),0,a.key_rope.getTheta().convertToFloat(),false,0,true,kb);
  auto v=projection(".value",a.value,argument(a.value.getLhs()));
  if(a.value_bias) {
    auto bias=argument(a.value_bias->getOperand(1));bias.shape={1,kh*d};
    v=deltaAlu(name+".value_bias",v,bias,"add",false,"bf16",true,true);
    nodes.back().function->setAttr("ftlpu.vector_independent_ports",mlir::BoolAttr::get(&context,true));
  }
  auto q4=q,k4=k,v4=v;q4.shape={1,32,h,d};k4.shape=v4.shape={1,32,kh,d};
  if(!nativeFlashTileEligible(q4,k4,v4,0))
    throw std::runtime_error("planar attention tile exceeds target working set");
  auto c=lowerNativeFlashTile(name+".core",q4,k4,v4,q4,a.softmax.getScale().convertToFloat(),a.softmax.getCausal(),0);
  c.shape={32,h*d};
  if(a.output_gate) {
    const auto gate=argument(a.output_gate.getGate());
    auto sigmoid=gate;sigmoid.dtype="f32";
    const auto ct=ty(c),gt=ty(gate),st=ty(sigmoid);
    const auto source="module { func.func @gate(%x: "+ct+", %g: "+gt+") -> "+ct+
        " attributes {ftlpu.vector_bf16_spill = true, ftlpu.vector_independent_ports = true} {"
        " %s = ftlpu.kernel.vector_alu %g, %g {kind = \"sigmoid\", use_immediate = true, immediate = 0.0 : f32, reduce = false} : ("+gt+", "+gt+") -> "+st+
        " %y = ftlpu.kernel.vector_alu %x, %s {kind = \"multiply\", use_immediate = false, immediate = 0.0 : f32, reduce = false} : ("+ct+", "+st+") -> "+ct+
        " return %y : "+ct+" } }";
    c=add(name+".output_gate",source,{c,gate},{c})[0];
  }
  auto result=projection(".output",a.output,c);
  std::vector<Tensor> outputs;
  for(auto value:function.front().getTerminator()->getOperands()) {
    if(value==a.output.getResult())outputs.push_back(result);
    else if(value==a.query_rope.getResult())outputs.push_back(q);
    else if(value==a.key_rope.getResult())outputs.push_back(k);
    else if(value==a.value_reshape.getResult()) {auto state=v;state.shape={32,kh,d};outputs.push_back(state);}
    else throw std::runtime_error("unsupported observable in planar attention region");
  }
  return outputs;
}
