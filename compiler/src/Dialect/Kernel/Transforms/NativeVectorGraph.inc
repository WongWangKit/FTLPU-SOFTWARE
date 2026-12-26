// Graph-level decompositions. These are planner operations: every arithmetic
// step becomes a physical NVX1 region, including feedback and BF16 conversion.
Tensor nativeNormRows(const std::string &name,const Tensor &x,const Tensor *gain,
                      float epsilon,float scale) {
  const I word=target.memory().bytes_per_word;
  std::vector<Tensor> parts;
  for(I r=0;r<x.shape[0];r+=word) {
    const auto prefix=name+".rows"+std::to_string(r);
    auto rows=sliceRows(x,r,std::min(word,x.shape[0]-r));
    if(gain) {
      parts.push_back(residentRowNorm(prefix,rows,*gain,epsilon));
      continue;
    }
    std::vector<Tensor> blocks,results;
    Tensor sum;
    for(I c=0;c<x.shape[1];c+=word) {
      const auto tile=prefix+".c"+std::to_string(c);
      const I n=std::min(word,x.shape[1]-c);
      auto part=rows.external()?sliceColumns(join(sliceColumns(rows,c,word,true),tile+".input",true),0,n)
                               :sliceColumns(rows,c,n);
      if (needsPlanarReblock(part)) part=reblockPlanarRows(tile+".align",part,false);
      auto block=planarGatherTranspose(tile+".features",part,word,true);
      blocks.push_back(block);
      auto partial=planarProductSum(tile+".square",block,block,true);
      sum=c?planarAlu(tile+".sum",sum,partial,"add"):partial;
    }
    auto factor=residentRmsFactor(prefix,sum,1,epsilon);
    if(scale!=1.f)factor=planarImmediate(prefix+".scale",factor,"multiply",scale);
    for(auto [i,block]:llvm::enumerate(blocks)) {
      const auto tile=prefix+".c"+std::to_string(i*word);
      auto result=planarBinaryResult(tile+".normalized",block,factor,"multiply","bf16");
      auto restored=planarGatherTranspose(tile+".restore",result,word,true);
      results.push_back(sliceColumns(sliceRows(restored,0,rows.shape[0]),0,block.shape[0]));
    }
    parts.push_back(concat(results,1));
  }
  return concat(parts);
}

// [K,V] state times a K-vector. K is the feedback axis. Broadcast the
// small operand only, without materializing copies of the recurrent state.
Tensor nativeDotRows(const std::string &name,const Tensor &matrix,const Tensor &column) {
  auto product=planarAlu(name+".product",matrix,column,"multiply");
  return planarImmediateSum(name,product);
}
Tensor planarImmediateSum(const std::string &name,const Tensor &x) {
  return planarAlu(name,x,x,"multiply",true,1.f,"f32",true);
}

std::vector<Tensor> splitDeltaHeads(const std::string &name,const std::vector<Tensor> &x,
                                    I heads,I k,I v,I tokens) {
  std::vector<Tensor> rows,states;
  if (tokens<=0 || x[0].shape[0]%tokens)
    throw std::runtime_error("invalid fixed-port scan window");
  mlir::OpBuilder b(&context);
  const auto loc=b.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module=mlir::ModuleOp::create(loc);
  auto tensor=[&](I m,I n,mlir::Type t){return mlir::RankedTensorType::get({m,n},t);};
  auto q=tensor(tokens,k,b.getBF16Type()), value=tensor(tokens,v,b.getBF16Type());
  auto gate=tensor(tokens,1,b.getF32Type()), state=tensor(k,v,b.getF32Type());
  b.setInsertionPointToStart(module->getBody());
  auto fn=b.create<mlir::func::FuncOp>(loc,"stage",b.getFunctionType(
      {q,q,value,gate,gate,state},{value,state}));
  b.setInsertionPointToStart(fn.addEntryBlock());
  mlir::OperationState op(loc,fc::kernel::GatedDeltaRuleOp::getOperationName());
  op.addTypes({value,state});
  op.addOperands(fn.getArguments());
  op.addAttribute("heads",b.getI64IntegerAttr(1));
  op.addAttribute("key_dim",b.getI64IntegerAttr(k));
  op.addAttribute("value_dim",b.getI64IntegerAttr(v));
  auto *scan=b.create(op);
  b.create<mlir::func::ReturnOp>(loc,scan->getResults());
  std::string source;
  llvm::raw_string_ostream stream(source);
  module->print(stream);
  stream.flush();
  for(I head=0;head<heads;++head) {
    auto stateIn=sliceRows(x[5],head*k,k);
    std::vector<Tensor> windows;
    for (I first=0;first<x[0].shape[0];first+=tokens) {
      const auto get=[&](I i,I width) {
        return sliceColumns(sliceRows(x[i],first,tokens),head*width,width);
      };
      auto a=get(2,v);
      Tensor y,next;y.shape=a.shape;y.dtype=a.dtype;next.shape=stateIn.shape;next.dtype=stateIn.dtype;
      auto tag=name+".head"+std::to_string(head);
      if(tokens!=x[0].shape[0]) tag+=".t"+std::to_string(first);
      auto q=get(0,k),key=get(1,k);
      if (needsPlanarReblock(a)) a=reblockPlanarRows(tag+".value",a,false);
      const I lanes=target.memory().bytes_per_word;
      // A large external scan cannot pre-expand every Q and K scalar
      // into a mirrored word. Broadcast each compact tile at first use.
      if (lanes>32 && k<=lanes && x[0].shape[0]>1 && heads*k*x[0].shape[0]>target.memory().words_per_bank) {
        if (q.external()) q=join(q,tag+".query",true);
        if (key.external()) key=join(key,tag+".key",true);
      }
      auto result=add(tag,source,{q,key,a,get(3,1),get(4,1),stateIn},{y,next});
      // A completed scan exposes both the output and the next FP32
      // state in MEM. A device-task cut is safe only between scans.
      nodes.back().function->setAttr("ftlpu.imem_drain_after",b.getUnitAttr());
      windows.push_back(result[0]);
      stateIn=result[1];
    }
    rows.push_back(concat(windows));states.push_back(stateIn);
  }
  return {concat(rows,1),concat(states)};
}

std::vector<Tensor> nativeDeltaScan(const std::string &name,const std::vector<Tensor> &x,
                                    I heads,I k,I v) {
  const I tokens=x[0].shape[0],word=target.memory().bytes_per_word;
  if(x[5].dtype!="f32" || x[0].dtype!="bf16" || k>fc::native::maxResidentRows)
    throw std::runtime_error("NVX1 delta scan requires BF16 QKV, FP32 State and a resident key axis");
  std::vector<Tensor> states,headOutput;
  for(I h=0;h<heads;++h) {
    auto state=sliceRows(x[5],h*k,k);
    std::vector<Tensor> outputs;
    for(I t=0;t<tokens;++t) {
      const auto prefix=name+".h"+std::to_string(h)+".t"+std::to_string(t);
      auto row=[&](I i,I width) {return sliceColumns(sliceRows(x[i],t,1),h*width,width);};
      auto q=deltaTranspose(row(0,k)),key=deltaTranspose(row(1,k));
      auto value=row(2,v),decay=row(3,1),beta=row(4,1);
      std::vector<Tensor> next,readout;
      for(I c=0;c<v;c+=word) {
        const auto tile=prefix+".c"+std::to_string(c);
        const I n=std::min(word,v-c);
        auto scaled=planarAlu(tile+".decay",sliceColumns(state,c,n),decay,"multiply");
        auto prior=nativeDotRows(tile+".remember",scaled,key);
        auto difference=planarAlu(tile+".difference",sliceColumns(value,c,n),prior,"subtract");
        auto delta=planarAlu(tile+".correction",difference,beta,"multiply");
        auto outer=planarAlu(tile+".outer",deltaBroadcast(key,{k,n}),delta,"multiply");
        auto updated=planarAlu(tile+".state",scaled,outer,"add");
        next.push_back(updated);
        auto y=nativeDotRows(tile+".read",updated,q);
        readout.push_back(planarImmediate(tile+".output",y,"multiply",1.f,"bf16"));
      }
      state=concat(next,1);
      outputs.push_back(concat(readout,1));
    }
    states.push_back(state);
    headOutput.push_back(concat(outputs));
  }
  return {concat(headOutput,1),concat(states)};
}

// Express grouped state retrieval in the same orientation as the scan.
// The public ScaledMatvec ABI stores [H*V,K] and exposes every requested
// epilogue result independently (including the pre-update snapshot).
std::vector<Tensor> nativeScaledMatvec(const std::string &name,const std::vector<Tensor> &x,
                                     const std::vector<Tensor> &outputs,I offset) {
  const I heads=x[2].shape[0],v=x[0].shape[0]/heads,k=x[2].shape[1];
  if (!policies.get("ftlpu.sxm_wide")) {
    mlir::NamedAttrList attrs(policies);
    attrs.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
    policies=attrs.getDictionary(&context);
  }
  const auto full=policies.getAs<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
  // The original matrix port consumes the upper BF16 pair, even when
  // the public scaled matrix and the rank-one update remain FP32.
  auto high=[&](const std::string &tag,const Tensor &a) {
    return a.dtype=="f32"?planarImmediate(tag,a,"add",0.f,"bf16"):a;
  };
  auto ingress=[&](const std::string &tag,const Tensor &a) {
    return full && full.getValue()?a:high(tag,a);
  };
  std::vector<std::vector<Tensor>> pieces(outputs.size());
  for(I h=0;h<heads;++h) {
    auto prefix=name+".h"+std::to_string(h);
    auto matrix=ingress(prefix+".matrix",deltaTranspose(sliceRows(x[0],h*v,v)));
    auto key=deltaTranspose(sliceRows(x[2],h,1));
    auto scaled=planarBinaryResult(prefix+".scale",matrix,ingress(prefix+".coefficient",sliceColumns(x[1],offset+h,1)),
                                   "multiply",outputs[0].dtype);
    pieces[0].push_back(deltaTranspose(scaled));
    auto scaledPair=high(prefix+".scaled_pair",scaled);
    auto product=nativeDotRows(prefix+".dot",scaledPair,key);
    pieces[1].push_back(product);
    if(outputs.size()<3)continue;
    auto diff=planarAlu(prefix+".sub",sliceRows(x[3],h,1),ingress(prefix+".prior",product),"subtract");
    auto delta=planarAlu(prefix+".delta",diff,ingress(prefix+".beta",sliceColumns(x[4],offset+h,1)),"multiply");
    pieces[2].push_back(delta);
    if(outputs.size()<4)continue;
    auto outer=planarAlu(prefix+".outer",deltaBroadcast(key,{k,v}),ingress(prefix+".correction",delta),"multiply");
    auto update=planarBinaryResult(prefix+".add",full && full.getValue()?scaled:scaledPair,outer,"add",outputs[3].dtype);
    pieces[3].push_back(deltaTranspose(update));
    if(outputs.size()==5)pieces[4].push_back(nativeDotRows(prefix+".read",high(prefix+".read_pair",update),
        deltaTranspose(sliceRows(x[5],h,1))));
  }
  std::vector<Tensor> result;
  for(auto &p:pieces)result.push_back(concat(p));
  return result;
}

// Preserve the logical head order of the public grouped operators. Matrices
// produced by the bilateral ABI are grouped by parity, controls by token.
Tensor nativeHeadOperation(const std::string &name,fc::kernel::VectorAluOp op,
                           Tensor a,Tensor b) {
  const auto kind=op.getKind();
  const auto result=op.getResult().getType();
  const I m=result.getDimSize(0),n=result.getDimSize(1);
  const auto flag=[&](llvm::StringRef key) {
    auto value=op->getAttrOfType<mlir::BoolAttr>(key);
    return value && value.getValue();
  };
  if(kind=="cumsum_rows") {
    std::vector<Tensor> prefix;
    Tensor carry;
    for(I i=0;i<m;++i) {
      auto row=sliceRows(a,i,1);
      auto id=name+".r"+std::to_string(i);
      carry=i?planarAlu(id,carry,row,"add"):planarImmediate(id,row,"multiply",1.f);
      prefix.push_back(carry);
    }
    return concat(prefix);
  }
  if(kind=="causal_exp_difference") {
    const I t=a.shape[0],h=a.shape[1];
    std::vector<Tensor> rows;
    for(I i=0;i<t;++i) {
      auto id=name+".r"+std::to_string(i);
      const I live=i+!flag("strict_lower");
      auto row=sliceRows(a,i,1);
      auto delta=planarAlu(id+".subtract",a,row,"subtract");
      // Do not evaluate an exponential of a large positive difference
      // on the masked triangle. Infinity times a zero mask would be NaN.
      std::vector<float> mask(t*h,0.f);
      std::fill_n(mask.begin(),live*h,1.f);
      auto valid=deltaConstant({t,h},mask);
      auto active=planarAlu(id+".active",delta,valid,"multiply");
      auto values=planarImmediate(id+".exp",planarImmediate(id+".neg",active,"negate"),"exp");
      if(flag("row_scale"))values=planarAlu(id+".scale",values,sliceRows(b,i,1),"multiply");
      values=planarAlu(id+".mask",values,valid,"multiply");
      if(flag("transpose_result")) {
        // This op explicitly specifies upper-plane truncation. Use a
        // non-converting FP32 multiply and select the high result beat.
        values=planarImmediate(id+".high",values,"add",0.f,"bf16");
        values=planarGatherTranspose(id+".transpose",values,target.memory().bytes_per_word,true);
        values=sliceColumns(values,0,t);
      }
      rows.push_back(values);
    }
    return concat(rows);
  }
  const bool cross=kind=="head_cross_product",last=kind=="head_last_row_scale_transpose";
  const I heads=(cross || last?b.shape[0]:m)/32;
  const I width=a.shape[1]/heads;
  std::vector<Tensor> pieces;
  for(I g=0;g<heads;++g) {
    const I h=2*(g%(heads/2))+g/(heads/2);
    auto prefix=name+".h"+std::to_string(h);
    auto block=[&](Tensor x){return sliceRows(x,g*32,32);};
    auto controls=[&](Tensor x){return sliceColumns(x,h,1);};
    auto weights=[&](Tensor x) {
      if(x.dtype=="f32") {
        auto w=controls(x);w.shape={32,32};return w;
      }
      V order;
      for(I i=0;i<32;++i)for(I j=0;j<32;++j)order.push_back((i*heads+h)*32+j);
      return view(x,order,{32,32});
    };
    if(kind=="head_scale" || kind=="gram_row_scale" || kind=="head_mask") {
      auto input=kind=="head_scale"?sliceColumns(a,h*n,n):block(a);
      pieces.push_back(planarAlu(prefix,input,kind=="head_mask"?b:controls(b),"multiply"));
      continue;
    }
    if(last) {
      auto coeff=deltaTranspose(sliceRows(b,31*heads+h,1));
      auto weighted=planarBinaryResult(prefix,sliceColumns(a,h*width,width),coeff,"multiply","bf16");
      pieces.push_back(planarGatherTranspose(prefix+".transpose",weighted,32,true));
      continue;
    }
    if(kind=="unit_lower_solve" || kind=="unit_lower_solve_blocked" || kind=="unit_lower_inverse") {
      auto l=block(a),rhs=block(b);
      std::vector<Tensor> solved;
      for(I i=0;i<32;++i) {
        const auto step=prefix+".i"+std::to_string(i);
        auto y=sliceRows(rhs,0,1);
        if(!i && y.external())y=planarImmediate(step+".first",y,"multiply",1.f);
        solved.push_back(y);
        if(i==31)break;
        const I r=31-i;
        auto column=sliceColumns(sliceRows(l,i+1,r),i,1);
        auto correction=planarAlu(step+".mul",deltaBroadcast(column,{r,n}),y,"multiply");
        rhs=planarAlu(step+".sub",sliceRows(rhs,1,r),correction,"subtract");
      }
      pieces.push_back(concat(solved));
      continue;
    }
    const bool gram=kind=="weighted_gram" || kind=="cross_gram";
    auto left=gram?sliceColumns(a,h*width,width):cross?sliceRows(a,g*(m/heads),m/heads):block(a);
    auto right=gram?deltaTranspose(sliceColumns(kind=="cross_gram"?b:a,h*width,width)):block(b);
    auto precision=op->getAttrOfType<mlir::StringAttr>("mxm_precision");
    if(cross || (precision && precision.getValue()=="bf16")) {
      if(left.dtype=="f32")left=planarImmediate(prefix+".lhs_high",left,"add",0.f,"bf16");
      if(right.dtype=="f32")right=planarImmediate(prefix+".rhs_high",right,"add",0.f,"bf16");
    }
    std::vector<Tensor> rows;
    for(I i=0;i<left.shape[0];++i)
      rows.push_back(nativeDotRows(prefix+".dot"+std::to_string(i),right,deltaTranspose(sliceRows(left,i,1))));
    auto value=concat(rows);
    if(kind=="weighted_gram")value=planarAlu(prefix+".weights",value,weights(b),"multiply");
    pieces.push_back(value);
  }
  return concat(pieces);
}

std::vector<Tensor> nativeVectorRegion(const std::string &name,mlir::func::FuncOp fn,
                                       const std::vector<Tensor> &input) {
  llvm::DenseMap<mlir::Value,Tensor> values;
  for(auto [arg,x]:llvm::zip(fn.getArguments(),input))values[arg]=x;
  I index=0;
  for(auto op:fn.getOps<fc::kernel::VectorAluOp>()) {
    const auto label=name+".op"+std::to_string(index++);
    auto a=values.lookup(op.getLhs()),b=values.lookup(op.getRhs());
    const auto kind=op.getKind();
    auto &result=values[op.getResult()];
    if(fc::native::scan(kind) || fc::native::headProduct(kind))
      result=nativeHeadOperation(label,op,a,b);
    else if(!op.getReduce() && op.getUseImmediate())
      result=planarImmediate(label,a,kind.str(),op.getImmediate().convertToFloat(),
                             op.getResult().getType().getElementType().isBF16()?"bf16":"f32");
    else if(!op.getReduce()) {
      auto prior=op.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
      if(prior && prior.getKind()=="cross_gram" && b.dtype=="bf16") {
        const I heads=b.shape[0]/32;
        V order;
        for(I side=0;side<2;++side)for(I h=side;h<heads;h+=2)
          for(I i=0;i<32;++i)for(I j=0;j<32;++j)order.push_back((i*heads+h)*32+j);
        b=view(b,order,b.shape);
      }
      result=planarBinaryResult(label,a,b,kind.str(),op.getResult().getType().getElementType().isBF16()?"bf16":"f32");
    } else throw std::runtime_error("unsupported mixed NVX1 reduction region at "+name);
  }
  std::vector<Tensor> outputs;
  for(auto value:fn.front().getTerminator()->getOperands())outputs.push_back(values.lookup(value));
  return outputs;
}
