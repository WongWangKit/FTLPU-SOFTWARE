enum class ChainRhs { Immediate, Original, Current, Intermediate };
struct PointwiseStep {
  std::string kind;
  float value = 0.f;
  ChainRhs rhs = ChainRhs::Immediate;
  size_t producer = 0;
};
Tensor pointwiseChain(const std::string &name,Tensor a,Tensor b,const std::string &kind,
                      bool immediate,float value,const std::string &dtype,bool reduce,
                      const std::vector<PointwiseStep> &tail) {
  const bool resident=policies.get("ftlpu.vxm_output_each") &&
      policies.get("ftlpu.vxm_rne_boundaries");
  // NVX1 holds the head LHS in Original for the full lifetime of this
  // frame. Keep only non-reducing FP32 ALUs with a real Original operand.
  // Preserve the serial fallback if the head would swap or alias operands.
  const auto basic=[](llvm::StringRef op) {
    return op=="add" || op=="multiply" || op=="max" || op=="negate";
  };
  const bool originalFrame=!reduce && dtype=="f32" && resident &&
      basic(kind) && (immediate || (a.dtype==b.dtype && a.refs.producers()!=b.refs.producers()) ||
          (a.dtype=="bf16" && b.dtype=="f32")) &&
      llvm::any_of(tail,[](const PointwiseStep &s){return s.rhs==ChainRhs::Original;});
  if(originalFrame && tail.size()==4 && tail.back().kind=="exp" &&
      tail.back().rhs==ChainRhs::Immediate && tail[2].kind=="multiply" &&
      tail[2].rhs==ChainRhs::Immediate && basic(tail[0].kind) && basic(tail[1].kind) &&
      tail[0].rhs==ChainRhs::Original) {
    // Exp must reach a LUT in Q1. Split before its input scale to keep
    // both outputs in FP32 and keep the expensive LUT at a frame tail.
    // Fold the sign flip into the immediately following FP32 scale.
    // NVX1 negation is a sign-bit toggle and multiplication uses sign XOR.
    // Keep the multiply (including its rounding) and LUT in the same order.
    if(tail[1].kind=="negate" && tail[1].rhs==ChainRhs::Immediate) {
      auto prefix=pointwiseChain(name+".prefix",a,b,kind,immediate,value,dtype,false,{tail[0]});
      return pointwiseChain(name,prefix,prefix,"multiply",true,-tail[2].value,
                            dtype,false,{tail[3]});
    }
    auto value0=pointwiseChain(name+".prefix",a,b,kind,immediate,value,dtype,false,
                               {tail[0],tail[1]});
    return pointwiseChain(name,value0,value0,tail[2].kind,true,tail[2].value,
                          dtype,false,{tail[3]});
  }
  const bool inlineOriginal=originalFrame && tail.size()<=3 &&
      llvm::all_of(tail,[&](const PointwiseStep &s){return basic(s.kind);});
  // Original is the logical LHS, even if a subsequent frame commutes its
  // inputs to fit the SR ports. NVX1 cannot select that LHS in a later
  // frame. Keep it live as an ordinary SSA operand across the split.
  const bool columnSeed=columnFlash && columnQK && streamValueProjection &&
      kind=="reciprocal" && immediate && llvm::any_of(tail,[](const auto &step){
        return step.rhs==ChainRhs::Intermediate;
      });
  if (!columnSeed && !inlineOriginal && !reduce && dtype=="f32" && resident &&
      llvm::any_of(tail,[](const PointwiseStep &s){return s.rhs==ChainRhs::Original;})) {
    auto current=pointwiseChain(name+".head",a,b,kind,immediate,value,dtype,false,{});
    for (size_t i=0;i<tail.size();++i) {
      const auto &step=tail[i];
      const bool imm=step.rhs==ChainRhs::Immediate;
      // A terminal LUT may share the frame with its input arithmetic.
      const bool lut=i+2==tail.size() && tail.back().rhs==ChainRhs::Immediate &&
          (tail.back().kind=="exp" || tail.back().kind=="reciprocal") &&
          (step.kind=="multiply" || step.kind=="add" || (step.kind=="negate" && imm));
      std::vector<PointwiseStep> suffix;
      if(lut) suffix.push_back(tail[++i]);
      current=pointwiseChain(i+1==tail.size()?name:name+".op"+std::to_string(i),
          current,imm?current:a,step.kind,imm,step.value,dtype,false,suffix);
    }
    return current;
  }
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
  if(llvm::any_of(tail,[](const auto &step){return step.rhs==ChainRhs::Current || step.rhs==ChainRhs::Intermediate;}))
    fn->setAttr("ftlpu.column_rows",builder.getUnitAttr());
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
  std::vector<mlir::Value> produced{current};
  for(size_t i=0;i<tail.size();++i) {
    mlir::OperationState next(loc,fc::kernel::VectorAluOp::getOperationName());
    const auto &step=tail[i];
    mlir::Value rhs=current;
    if(step.rhs==ChainRhs::Original)rhs=fn.getArgument(swapInputs?1:0);
    if(step.rhs==ChainRhs::Intermediate)rhs=produced.at(step.producer);
    next.addOperands({current,rhs});
    next.addTypes(type(&context,i+1==tail.size()?result:intermediate));
    next.addAttribute("kind",builder.getStringAttr(step.kind));
    next.addAttribute("use_immediate",builder.getBoolAttr(step.rhs==ChainRhs::Immediate));
    next.addAttribute("immediate",builder.getF32FloatAttr(step.value));
    next.addAttribute("reduce",builder.getBoolAttr(false));
    next.addAttribute("ftlpu.vector_require_fp32",builder.getUnitAttr());
    current=builder.create(next)->getResult(0);
    produced.push_back(current);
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

bool columnStreams=false,columnPairW1=false;
bool usedIndependentScales=false;
bool alignPackedWeights=false, localColumnInputs=false;
bool simpleSwiGlu=false;
bool gateReturn=false;
int gateFrames() const { return gateReturn ? 1 : columnGateFrames; }
// A complete sibling pair is consumed on the hemisphere that owns both
// words. The tail maps to two different hemispheres and is handled by
// the ordinary joins. No inferred zeros or non-unit affine views.
bool localColumnPair(const Tensor &gate,const Tensor &up) const {
  const I w=target.memory().bytes_per_word, rows=columnRows();
  if(!localColumnInputs || gate.external() || up.external() ||
     gate.shape!=V{rows,w} || up.shape!=gate.shape || gate.dtype!="bf16" || up.dtype!="bf16")return false;
  const auto ref=up.refs.front();
  if(ref.node<0 || ref.output || (ref.index!=0 && ref.index!=w))return false;
  const auto &node=nodes.at(ref.node);
  if(!node.module || node.outputs.size()!=1 || node.outputs[0].shape!=V{rows,4*w} ||
     node.outputs[0].dtype!="bf16")return false;
  for(I j=0;j<rows*w;++j) {
    const I at=(j/w)*4*w+ref.index+j%w;
    const auto a=gate.refs[j], b=up.refs[j];
    if(a.node!=ref.node || b.node!=ref.node || a.output || b.output ||
       b.index!=at || a.index!=at+2*w)return false;
  }
  return true;
}
std::set<I> alignedPairTails, alignedProductTails;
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
      auto gatePart=sliceColumns(g,c,count), upPart=sliceColumns(u,c,count);
      // Extend only a matching pair with a generated zero-weight suffix.
      // The physical product then supplies the entire last input word of W2.
      if(alignPackedWeights && count<word && rows==columnRows() && !gatePart.external() && !upPart.external()) {
        const auto a=gatePart.refs.front(), b=upPart.refs.front();
        if(a.node>=0 && a.node==b.node && a.output==b.output &&
           a.index==word && !b.index && alignedPairTails.count(a.node)) {
          const auto &pair=nodes.at(a.node).outputs.at(a.output);
          if(pair.shape!=V{rows,2*word})throw std::runtime_error("invalid physical W8 pair");
          for(I i=0;i<rows*count;++i) {
            const auto x=gatePart.refs[i], y=upPart.refs[i];
            const I start=i/count*(2*word)+i%count;
            if(x.node!=a.node || y.node!=a.node || x.output!=a.output || y.output!=a.output ||
               x.index!=start+word || y.index!=start)throw std::runtime_error("invalid W8 pair ordering");
          }
          gatePart=sliceColumns(pair,word,word);
          upPart=sliceColumns(pair,0,word);
        }
      }
      const bool local=localColumnPair(gatePart,upPart);
      auto lhs=local?gatePart:alignActivationColumns(gatePart,tile+".gate",openedGate);
      auto rhs=local?upPart:alignActivationColumns(upPart,tile+".up",openedUp);
      auto active=columnStreams?lhs:planarImmediate(tile+".silu",lhs,"silu",0.f,"f32");
      auto irType=[&](const Tensor &t){std::string text;llvm::raw_string_ostream os(text);type(&context,t).print(os);return text;};
      const auto full=irType(active), narrow=irType(rhs);
      std::string contract=columnStreams?
          (pipelinedColumns?"ftlpu.column_swiglu, ftlpu.pipelined_columns":"ftlpu.column_swiglu"):"ftlpu.resident_narrow_product";
      if(columnStreams && simpleSwiGlu) contract+=", ftlpu.simple_swiglu";
      if(columnStreams && gateReturn) contract+=", ftlpu.gate_return";
      const std::string activation=columnStreams?"silu":"cast";
      const auto source="module {func.func @product(%a:"+full+",%b:"+narrow+") -> "+narrow+
          " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule, "+contract+"} {"
          "%x=ftlpu.kernel.vector_alu %a,%a {kind=\""+activation+"\",reduce=false,use_immediate=true,immediate=0.0:f32} : ("+full+","+full+")->"+narrow+
          " %y=ftlpu.kernel.vector_alu %x,%b {kind=\"multiply\",reduce=false,use_immediate=false,immediate=0.0:f32} : ("+narrow+","+narrow+")->"+narrow+
          " return %y:"+narrow+"}}";
      Tensor result;result.shape=rhs.shape;result.dtype="bf16";
      auto product=add(tile+".product",source,{active,rhs},{result})[0];
      if(count<product.shape[1])alignedProductTails.insert(product.refs.front().node);
      cols.push_back(count==product.shape[1]?product:sliceColumns(product,0,count));
      nodes.back().residentActivationTileCommands=columnStreams?gateFrames():2;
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

// The resident store only selects bytes. Perform the declared BF16
// conversion on the FP32 result, never on the inputs to the arithmetic.
Tensor planarBinaryResult(const std::string &name,const Tensor &a,const Tensor &b,
                          const std::string &kind,const std::string &dtype) {
  if(dtype=="bf16")
    return planarImmediate(name,planarAlu(name+".fp32",a,b,kind),"multiply",1.f,dtype);
  return planarAlu(name,a,b,kind,false,0.f,dtype);
}
