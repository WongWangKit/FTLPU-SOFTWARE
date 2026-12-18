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
  // A resident frame cannot express sigmoid plus an affine suffix.
  // Preserve the FP32 boundary through the reciprocal and every suffix
  // operation. Only the explicit conversion is allowed to narrow.
  if (!reduce && policies.get("ftlpu.vxm_rne_boundaries") &&
      (kind=="sigmoid" || llvm::any_of(tail,[](const auto &s){return s.first=="sigmoid";}))) {
    const auto unary=[&](const std::string &label,const Tensor &x,
                         const std::string &op,float imm) {
      if(op!="sigmoid")return planarImmediate(label,x,op,imm);
      auto minus=planarImmediate(label+".neg",x,"negate");
      auto exponential=planarImmediate(label+".exp",minus,"exp");
      auto denominator=planarImmediate(label+".denom",exponential,"add",1.f);
      return planarImmediate(label,denominator,"reciprocal");
    };
    auto result=kind=="sigmoid" ? unary(name+".head",a,kind,value)
                               : planarAlu(name+".head",a,b,kind,immediate,value);
    for(size_t i=0;i<tail.size();++i)
      result=unary(name+".suffix"+std::to_string(i),result,tail[i].first,tail[i].second);
    return dtype=="f32" ? result : planarImmediate(name,result,"multiply",1.f,dtype);
  }
  // Split independent FP32 lane rows at the resident repeat limit. Keep
  // broadcasts compact, and never split a reduction into partial sums.
  const bool residentRows=policies.get("ftlpu.vxm_output_each") &&
      policies.get("ftlpu.vxm_rne_boundaries") && !reduce && dtype=="f32" &&
      a.dtype=="f32" && a.shape.size()==2 && a.shape[1]==target.memory().bytes_per_word &&
      (immediate || (b.dtype=="f32" && (a.shape==b.shape || b.shape==V{1,a.shape[1]})));
  if (residentRows && a.shape[0]>1023) {
    std::vector<Tensor> pieces;
    const I rows=1023/a.shape[1]*a.shape[1];
    if (!rows) throw std::runtime_error("resident VXM word exceeds repeat domain");
    for (I first=0; first<a.shape[0]; first+=rows) {
      const I n=std::min<I>(rows,a.shape[0]-first);
      auto lhs=sliceRows(a,first,n);
      auto rhs=immediate ? lhs : b.shape[0]==1 ? b : sliceRows(b,first,n);
      pieces.push_back(planarAlu(name+".r"+std::to_string(first),lhs,rhs,
                                 kind,immediate,value,dtype,false,tail));
      mhcDrain();
    }
    return concat(pieces);
  }
  std::vector<PointwiseStep> steps;
  for (const auto &[opcode, number] : tail) steps.push_back({opcode,number});
  // NVX1 has no multi-immediate clamp chain. Materialize each FP32
  // intermediate in order without a BF16 conversion or host-side masking.
  if (policies.get("ftlpu.vxm_output_each") && !reduce && dtype=="f32" && !steps.empty() &&
      llvm::all_of(steps,[](const PointwiseStep &s) {
        return s.kind=="add" || s.kind=="max" || s.kind=="negate" || s.kind=="multiply";
      }) && (residentRows || llvm::any_of(steps,[](const PointwiseStep &s){return s.kind=="negate";}))) {
    auto valueTensor=pointwiseChain(name+".head",a,b,kind,immediate,value,dtype,false,{});
    for (std::size_t i=0;i<steps.size();++i) {
      const auto &step=steps[i];
      valueTensor=pointwiseChain(i+1==steps.size()?name:name+".op"+std::to_string(i),
          valueTensor,valueTensor,step.kind,true,step.value,dtype,false,{});
    }
    return valueTensor;
  }
  return pointwiseChain(name,std::move(a),std::move(b),kind,immediate,value,dtype,reduce,steps);
}
Tensor planarImmediate(const std::string &name,const Tensor &a,const std::string &kind,float value=0.f,
                const std::string &dtype="f32") {
  return planarAlu(name,a,a,kind,true,value,dtype);
}

// Tile the logical activation before physical allocation. Keep cast and
// multiply as two explicit SSA operations with a single shared boundary.
Tensor residentSwiGlu(const std::string &name,const Tensor &gate,const Tensor &up) {
  const I word=target.memory().bytes_per_word;
  const I depth=std::min<I>(target.memory().sram_depth_rows/2,1023);
  std::vector<Tensor> bands;
  for (I r=0;r<gate.shape[0];r+=depth) {
    OpenActivationWords openedGate,openedUp;
    const I rows=std::min(depth,gate.shape[0]-r);
    const auto g=sliceRows(gate,r,rows), u=sliceRows(up,r,rows);
    std::vector<Tensor> cols;
    for (I c=0;c<gate.shape[1];c+=word) {
      const auto tile=name+".r"+std::to_string(r)+".c"+std::to_string(c);
      const I count=std::min(word,gate.shape[1]-c);
      auto lhs=alignActivationColumns(sliceColumns(g,c,count),tile+".gate",openedGate);
      auto rhs=alignActivationColumns(sliceColumns(u,c,count),tile+".up",openedUp);
      auto active=planarImmediate(tile+".silu",lhs,"silu",0.f,"f32");
      auto irType=[&](const Tensor &t){std::string text;llvm::raw_string_ostream os(text);type(&context,t).print(os);return text;};
      const auto full=irType(active), narrow=irType(rhs);
      const auto source="module {func.func @product(%a:"+full+",%b:"+narrow+") -> "+narrow+
          " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule, ftlpu.resident_narrow_product} {"
          "%x=ftlpu.kernel.vector_alu %a,%a {kind=\"cast\",reduce=false,use_immediate=true,immediate=0.0:f32} : ("+full+","+full+")->"+narrow+
          " %y=ftlpu.kernel.vector_alu %x,%b {kind=\"multiply\",reduce=false,use_immediate=false,immediate=0.0:f32} : ("+narrow+","+narrow+")->"+narrow+
          " return %y:"+narrow+"}}";
      Tensor result;result.shape=rhs.shape;result.dtype="bf16";
      cols.push_back(add(tile+".product",source,{active,rhs},{result})[0]);
      // Each of the two resident commands writes every row independently.
      // The BF16 product is the cut point; the FP32 temporary stays local.
      nodes.back().residentActivationTileCommands=2;
    }
    bands.push_back(concat(cols,1));
  }
  return concat(bands);
}

// Multiply in FP32 and reduce operand rows in their original order. A square
// uses one SSA operand so VXM can replay its original input at the multiply.
Tensor planarProductSum(const std::string &name,const Tensor &left,const Tensor &right,
                        bool fuseResidentSquare=false) {
  const bool square=&left==&right;
  const bool swapPorts=left.dtype=="f32" && right.dtype=="bf16";
  const auto &a=swapPorts?right:left, &b=swapPorts?left:right;
  const bool fused=fuseResidentSquare && square && a.dtype=="bf16" && a.shape.size()==2 &&
      a.shape[1]==target.memory().bytes_per_word && a.shape[0]>0 && a.shape[0]<=1023;
  if (!fused && policies.get("ftlpu.vxm_output_each") && a.shape.size()==2 &&
      a.shape==b.shape && a.shape[0]>0 && a.shape[1]==target.memory().bytes_per_word) {
    // A resident reduction starts a fresh feedback sequence. Reserve its
    // first row for the previous FP32 result, then consume the products in
    // logical row order. Independent tile sums would reassociate the adds.
    const I limit=std::min<I>(1023,target.memory().words_per_bank);
    if (limit<2) throw std::runtime_error("resident product sum needs two rows");
    Tensor carry;
    for (I first=0;first<a.shape[0];) {
      const I rows=std::min<I>(limit-(first!=0),a.shape[0]-first);
      const auto tile=name+".r"+std::to_string(first);
      auto lhs=sliceRows(a,first,rows);
      auto rhs=square ? lhs : sliceRows(b,first,rows);
      auto values=planarAlu(tile+".product",lhs,rhs,"multiply");
      if (first) values=concat({carry,values});
      carry=planarAlu(tile+".sum",values,values,"multiply",true,1.f,"f32",true);
      first+=rows;
    }
    return carry;
  }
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
      " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule"+
      (fused?", ftlpu.resident_square_sum":"")+"} { "
      "%p = ftlpu.kernel.vector_alu %a, "+rhs+" {kind=\"multiply\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+at+", "+bt+") -> "+pt+
      " %s = ftlpu.kernel.vector_alu %p, %p {kind=\"multiply\", use_immediate=true, immediate=1.0:f32, reduce=true, reduction_axis=0:i64, reduction_kind=\"add\", ftlpu.vector_require_fp32} : ("+pt+", "+pt+") -> "+st+
      " return %s : "+st+" } }";
  return add(name,source,square?std::vector<Tensor>{a}:std::vector<Tensor>{a,b},{sum})[0];
}
