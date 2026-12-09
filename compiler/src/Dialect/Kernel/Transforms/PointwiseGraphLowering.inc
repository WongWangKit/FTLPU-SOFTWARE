enum class ChainRhs { Immediate, Original };
struct PointwiseStep {
  std::string kind;
  float value = 0.f;
  ChainRhs rhs = ChainRhs::Immediate;
};
Tensor pointwiseChain(const std::string &name,Tensor a,Tensor b,const std::string &kind,
                      bool immediate,float value,const std::string &dtype,bool reduce,
                      const std::vector<PointwiseStep> &tail) {
  // Keep a coefficient row compact: the native READ3D repeats its address.
  // Expanding [1,T32] here would materialize an entire hidden-width table.
  const bool rowBroadcast=b.shape==V{1,a.shape[1]};
  if(!immediate && (!rowBroadcast || (a.dtype=="f32" && b.dtype=="bf16")))
    b=deltaBroadcast(b,a.shape);
  // Narrow LHS + FP32 RHS has disjoint fixed ports. The reverse orientation
  // aliases the RHS bytes, so commute finite elementwise operations instead
  // of inserting a stored cast or relaxing the hardware port contract.
  const bool swapInputs=!immediate && a.dtype=="f32" && b.dtype=="bf16" &&
      (kind=="add" || kind=="multiply" || kind=="max");
  if(swapInputs)std::swap(a,b);
  const bool same=!a.external() && !b.external() && a.shape==b.shape && a.dtype==b.dtype &&
      a.refs.size()==b.refs.size() && std::equal(a.refs.begin(),a.refs.end(),b.refs.begin(),
          [](const Ref &x,const Ref &y){return x.node==y.node && x.output==y.output && x.index==y.index;});
  const bool single=immediate || same;
  Tensor result;result.dtype=dtype;result.shape=reduce?V{1,a.shape[1]}:a.shape;
  mlir::OpBuilder builder(&context);const auto loc=builder.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module=mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> args{type(&context,a)};
  if(!single)args.push_back(type(&context,b));
  auto fn=mlir::func::FuncOp::create(loc,"pointwise",builder.getFunctionType(args,{type(&context,result)}));
  fn->setAttr("ftlpu.vector_bf16_spill",builder.getBoolAttr(true));
  fn->setAttr("ftlpu.vector_independent_ports",builder.getBoolAttr(true));
  fn->setAttr("ftlpu.tight_serial_schedule",builder.getUnitAttr());
  module->push_back(fn);builder.setInsertionPointToStart(fn.addEntryBlock());
  mlir::OperationState op(loc,fc::kernel::VectorAluOp::getOperationName());
  auto intermediate=result;if(!tail.empty())intermediate.dtype="f32";
  op.addOperands({fn.getArgument(0),fn.getArgument(single?0:1)});op.addTypes(type(&context,intermediate));
  op.addAttribute("kind",builder.getStringAttr(kind));op.addAttribute("use_immediate",builder.getBoolAttr(immediate));
  op.addAttribute("immediate",builder.getF32FloatAttr(value));op.addAttribute("reduce",builder.getBoolAttr(reduce));
  op.addAttribute("ftlpu.vector_require_fp32",builder.getUnitAttr());
  if(reduce) {
    op.addAttribute("reduction_axis",builder.getI64IntegerAttr(0));
    op.addAttribute("reduction_kind",builder.getStringAttr("add"));
  }
  mlir::Value current=builder.create(op)->getResult(0);
  for(size_t i=0;i<tail.size();++i) {
    mlir::OperationState next(loc,fc::kernel::VectorAluOp::getOperationName());
    const auto &step=tail[i];
    next.addOperands({current,step.rhs==ChainRhs::Original ? fn.getArgument(swapInputs?1:0) : current});
    next.addTypes(type(&context,i+1==tail.size()?result:intermediate));
    next.addAttribute("kind",builder.getStringAttr(step.kind));
    next.addAttribute("use_immediate",builder.getBoolAttr(step.rhs==ChainRhs::Immediate));
    next.addAttribute("immediate",builder.getF32FloatAttr(step.value));
    next.addAttribute("reduce",builder.getBoolAttr(false));
    next.addAttribute("ftlpu.vector_require_fp32",builder.getUnitAttr());
    current=builder.create(next)->getResult(0);
  }
  builder.create<mlir::func::ReturnOp>(loc,current);
  std::string source;llvm::raw_string_ostream os(source);module->print(os);
  return add(name,source,single?std::vector<Tensor>{a}:std::vector<Tensor>{a,b},{result})[0];
}
Tensor planarAlu(const std::string &name,Tensor a,Tensor b,const std::string &kind,
              bool immediate=false,float value=0.f,const std::string &dtype="f32",bool reduce=false,
              const std::vector<std::pair<std::string,float>> &tail={}) {
  std::vector<PointwiseStep> steps;
  for (const auto &[opcode, number] : tail) steps.push_back({opcode,number});
  return pointwiseChain(name,std::move(a),std::move(b),kind,immediate,value,dtype,reduce,steps);
}
Tensor planarImmediate(const std::string &name,const Tensor &a,const std::string &kind,float value=0.f,
                const std::string &dtype="f32") {
  return planarAlu(name,a,a,kind,true,value,dtype);
}

// Multiply in FP32 and reduce operand rows in their original order. A square
// uses one SSA operand so VXM can replay its original input at the multiply.
Tensor planarProductSum(const std::string &name,const Tensor &left,const Tensor &right) {
  const bool square=&left==&right;
  const bool swapPorts=left.dtype=="f32" && right.dtype=="bf16";
  const auto &a=swapPorts?right:left, &b=swapPorts?left:right;
  Tensor product; product.shape=a.shape; product.dtype="f32";
  Tensor sum; sum.shape={1,a.shape[1]}; sum.dtype="f32";
  const auto irType=[&](const Tensor &t) {
    std::string text; llvm::raw_string_ostream os(text);
    type(&context,t).print(os); return text;
  };
  const auto at=irType(a),bt=irType(b),pt=irType(product),st=irType(sum);
  const std::string signature=square?"%a: "+at:"%a: "+at+", %b: "+bt;
  const std::string rhs=square?"%a":"%b";
  const auto source="module { func.func @product_sum("+signature+") -> "+st+
      " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule} { "
      "%p = ftlpu.kernel.vector_alu %a, "+rhs+" {kind=\"multiply\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+at+", "+bt+") -> "+pt+
      " %s = ftlpu.kernel.vector_alu %p, %p {kind=\"multiply\", use_immediate=true, immediate=1.0:f32, reduce=true, reduction_axis=0:i64, reduction_kind=\"add\", ftlpu.vector_require_fp32} : ("+pt+", "+pt+") -> "+st+
      " return %s : "+st+" } }";
  return add(name,source,square?std::vector<Tensor>{a}:std::vector<Tensor>{a,b},{sum})[0];
}
