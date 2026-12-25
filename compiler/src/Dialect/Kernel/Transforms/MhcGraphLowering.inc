// Reusable hyper-connection equations. A vector lane owns one token; the
// stream/head axes are addressed as vector rows, never cross-lane arithmetic.
std::map<V,Tensor> mhcInputBlocks;
bool hasTokenWords(const Tensor &tensor) const {
  if (tensor.external()) return true;
  if (I(tensor.refs.size())!=tensor.size()) return false;
  const I columns=tensor.shape[1];
  for (I token=0; token<tensor.shape[0]; token+=32)
    for (I column=0; column<columns; ++column) {
      const auto first=tensor.refs[token*columns+column];
      if (first.index%32!=0) return false;
      for (I lane=1; lane<32; ++lane) {
        const auto ref=tensor.refs[(token+lane)*columns+column];
        if (ref.node!=first.node || ref.output!=first.output || ref.index!=first.index+lane)
          return false;
      }
    }
  return true;
}
Tensor mhcTokenBlock(const std::string &name, Tensor input, I token, I column, I width) {
  input.shape={input.shape[0],input.size()/input.shape[0]};
  const V key{input.constant,input.sourceOffset,input.shape[0],input.shape[1],token,column,width};
  const bool cache=input.external() && input.sourceContiguous;
  if(cache && mhcInputBlocks.count(key))return mhcInputBlocks.at(key);
  if(cache) {
    // A smaller consumer tile is an interval of complete token words in
    // the resident mirrored input. Keep that producer and its relative offset.
    for(const auto &[region,block]:mhcInputBlocks) {
      if(std::equal(key.begin(),key.begin()+5,region.begin()) &&
         column>=region[5] && column-region[5]+width<=region[6])
        return sliceRows(block,column-region[5],width);
    }
  }
  V order;
  for(I d=0;d<width;++d)for(I t=0;t<32;++t)order.push_back((token+t)*input.shape[1]+column+d);
  // This immutable block feeds both fixed VXM datapaths repeatedly. Give
  // C2C/its producer the final mirrored planar home once, rather than
  // copying a West-only staging image before every mixes/pre/post consumer.
  auto result=join(view(input,order,{width,32}),name,true);
  if(cache)mhcInputBlocks.emplace(key,result);
  return result;
}
Tensor mhcScaleAdd(const std::string &name,Tensor x,Tensor coefficient,Tensor partial,const std::string &dtype="f32",bool addThenScale=false) {
  if(!addThenScale)coefficient=deltaBroadcast(coefficient,{1,x.shape[1]});
  if(partial.shape!=x.shape && partial.shape!=V{1,x.shape[1]})partial=deltaBroadcast(partial,x.shape);
  if(residentMhc()) {
    auto first=planarAlu(name+".first",x,coefficient,addThenScale?"add":"multiply");
    auto result=planarAlu(name+".second",first,partial,addThenScale?"multiply":"add");
    return dtype=="f32" ? result : planarImmediate(name,result,"multiply",1.f,dtype);
  }
  auto product=x;product.dtype="f32";auto result=x;result.dtype=dtype;
  const auto str=[&](const Tensor &t){std::string text;llvm::raw_string_ostream os(text);type(&context,t).print(os);return text;};
  const auto xt=str(x),ct=str(coefficient),st=str(partial),pt=str(product),rt=str(result);
  const auto source="module { func.func @stage(%x: "+xt+", %c: "+ct+", %s: "+st+") -> "+rt+
      " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule} { "
      "%p = ftlpu.kernel.vector_alu %x, %c {kind=\""+(addThenScale?"add":"multiply")+"\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+xt+", "+ct+") -> "+pt+
      " %y = ftlpu.kernel.vector_alu %p, %s {kind=\""+(addThenScale?"multiply":"add")+"\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+pt+", "+st+") -> "+rt+
      " return %y : "+rt+" } }";
  return add(name,source,{x,coefficient,partial},{result})[0];
}
Tensor mhcSum(const std::string &name,const std::vector<Tensor> &parts,const std::string &kind="add",
              const std::vector<std::pair<std::string,float>> &tail={}) {
  if(!residentMhc() && parts.size()>=2 && parts.size()<=4) {
    auto result=parts[0];result.dtype="f32";
    mlir::OpBuilder b(&context);const auto loc=b.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> module=mlir::ModuleOp::create(loc);
    llvm::SmallVector<mlir::Type> types;for(auto &p:parts)types.push_back(type(&context,p));
    auto fn=mlir::func::FuncOp::create(loc,"pointwise_fold",b.getFunctionType(types,{type(&context,result)}));
    fn->setAttr("ftlpu.vector_bf16_spill",b.getBoolAttr(true));
    fn->setAttr("ftlpu.vector_independent_ports",b.getBoolAttr(true));
    fn->setAttr("ftlpu.tight_serial_schedule",b.getUnitAttr());
    module->push_back(fn);b.setInsertionPointToStart(fn.addEntryBlock());
    mlir::Value value=fn.getArgument(0);
    const auto emit=[&](llvm::StringRef k,mlir::Value rhs,bool immediate,float number) {
      mlir::OperationState op(loc,fc::kernel::VectorAluOp::getOperationName());
      op.addOperands({value,rhs});op.addTypes(type(&context,result));
      op.addAttribute("kind",b.getStringAttr(k));op.addAttribute("use_immediate",b.getBoolAttr(immediate));
      op.addAttribute("immediate",b.getF32FloatAttr(number));op.addAttribute("reduce",b.getBoolAttr(false));
      op.addAttribute("ftlpu.vector_require_fp32",b.getUnitAttr());value=b.create(op)->getResult(0);
    };
    for(size_t i=1;i<parts.size();++i)emit(kind,fn.getArgument(i),false,0.f);
    for(auto &entry:tail)emit(entry.first,value,true,entry.second);
    b.create<mlir::func::ReturnOp>(loc,value);
    std::string text;llvm::raw_string_ostream os(text);module->print(os);
    return add(name,text,parts,{result})[0];
  }
  auto sum=parts.at(0);
  for(I i=1;i<I(parts.size());++i)sum=planarAlu(name+std::to_string(i),sum,parts[i],kind);
  for(size_t i=0;i<tail.size();++i)sum=planarImmediate(name+".tail"+std::to_string(i),sum,tail[i].first,tail[i].second);
  return sum;
}
void mhcDrain() { nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context)); }
Tensor mhcCoefficient(const Tensor &table,I token,I field,I fields,I live) {
  // The producer wrote the whole feature word. Reuse its inactive
  // lanes only when all live coefficients are consecutive in that word.
  if (mhcFeaturesPerWord()==1 && token+32>live && !table.external() && !table.refs.empty()) {
    const auto base=table.refs[token*fields+field];
    const auto &src=nodes.at(base.node).outputs.at(base.output);
    bool aligned=src.shape.size()==2 && src.shape[1]==32 && base.index%32==0 && src.dtype==table.dtype;
    for (I i=1;aligned && token+i<live;++i) {
      auto r=table.refs[(token+i)*fields+field];
      aligned=r.node==base.node && r.output==base.output && r.index==base.index+i;
    }
    if (aligned) return sliceRows(src,base.index/32,1);
  }
  const I lanes=mhcFeaturesPerWord()*32;
  V order;for(I t=0;t<lanes;++t)order.push_back((token+t%32)*fields+field);
  return view(table,order,{1,lanes});
}
Tensor mhcMatrixReduce(const std::string &name,const Tensor &matrix,I h,bool rows,
                       const std::string &kind="add",const std::vector<std::pair<std::string,float>> &tail={}) {
  std::vector<Tensor> parts;
  for(I k=0;k<h;++k) {
    V order;for(I i=0;i<h;++i)for(I t=0;t<32;++t)order.push_back(((rows?i*h+k:k*h+i)*32)+t);
    parts.push_back(view(matrix,order,{h,32}));
  }
  return mhcSum(name,parts,kind,tail);
}
Tensor mhcMatrixBroadcast(const Tensor &values,I h,bool rows) {
  V order;for(I i=0;i<h;++i)for(I j=0;j<h;++j)for(I t=0;t<32;++t)
    order.push_back((rows?i:j)*32+t);
  return view(values,order,{h*h,32});
}
Tensor mhcNormalize(const std::string &name,const Tensor &matrix,I h,bool rows,float epsilon,const std::string &dtype="f32") {
  auto inverse=mhcMatrixReduce(name+".inverse",matrix,h,rows,"add",{{"add",epsilon},{"reciprocal",0.f}});
  const bool narrow=residentMhc() && dtype=="bf16";
  auto result=planarAlu(name+".normalize",matrix,mhcMatrixBroadcast(inverse,h,rows),
                        "multiply",false,0.f,narrow?"f32":dtype);
  if(narrow)result=planarImmediate(name+".output",result,"multiply",1.f,dtype);
  mhcDrain();return result;
}
Tensor mhcProjection(const std::string &name,const Tensor &weight,
                     const std::vector<Tensor> &tokenColumns,const Tensor &inverse) {
  // W[F,K] * X^T[K,T32] produces coefficient rows with token lanes directly.
  // Reuse the native BF16 MXM core, including its streamed FP32 add epilogue.
  // When possible split K across the hemispheres instead of duplicating GEMM.
  const I fields=weight.shape[0],k=weight.shape[1];
  const I partitions=k%64==0?2:1,localK=k/partitions;
  V order;
  for(I side=0;side<partitions;++side)for(I field=0;field<fields;++field)
    for(I column=0;column<localK;++column)
      order.push_back(field*k+side*localK+column);
  auto w=view(weight,order,{partitions,fields,localK});
  auto x=concat(tokenColumns);x.shape={partitions,localK,32};
  Tensor partial;partial.dtype="f32";partial.shape={partitions,fields,32};
  auto products=lowerActivationBatchMatmul(name,w,x,partial,false,nullptr,nullptr,true,true,true);
  products.shape={partitions*fields,32};
  auto sum=sliceRows(products,0,fields);
  if(partitions==2)
    return mhcScaleAdd(name+".combine_and_normalize",sum,sliceRows(products,fields,fields),inverse,"bf16",true);
  return planarAlu(name+".normalize",sum,inverse,"multiply",false,0.f,"bf16");
}
std::vector<Tensor> lowerHcMixes(const std::string &name,const std::vector<Tensor> &inputs,
                                I iterations,float epsilon,float normEpsilon,I live) {
  const auto &input=inputs[0],&weight=inputs[1];
  const I tokens=input.shape[0],h=input.shape[1],d=input.shape[2],fields=h*(h+2);
  const I block=std::min<I>(d,std::min<I>(target.memory().words_per_bank,
      target.memory().words_per_bank*32/fields)/32*32);
  std::vector<Tensor> preTiles,postTiles,combTiles,projectionTiles;
  for(I token=0;token<tokens;token+=32) {
    const auto prefix=name+".tokens"+std::to_string(token);
    std::vector<Tensor> xBlocks,normParts;
    for(I stream=0;stream<h;++stream)for(I first=0;first<d;first+=block) {
      const I width=std::min(block,d-first),idx=xBlocks.size();
      auto tag=prefix+".input"+std::to_string(idx);
      // Reuse a preceding expansion's feature-major words. Mixes always
      // reduces one T32 group, even when a wider residual packs several.
      auto x=mhcFeaturesPerWord()==1 ? mhcResidualBlock(tag,input,token,stream*d+first,width,live)
                                     : mhcTokenBlock(tag,input,token,stream*d+first,width);
      xBlocks.push_back(x);
      normParts.push_back(planarProductSum(prefix+".square_sum"+std::to_string(idx),x,x));
    }
    auto inverse=mhcSum(prefix+".inverse_rms",normParts,"add",
        {{"multiply",1.f/float(h*d)},{"add",normEpsilon},{"rsqrt",0.f}});
    auto normalized=mhcProjection(prefix+".projection_mxm",weight,xBlocks,inverse);
    mhcDrain();
    std::vector<Tensor> mixes;
    for(I field=0;field<fields;++field)mixes.push_back(sliceRows(normalized,field,1));
    projectionTiles.push_back(deltaTranspose(normalized));
    std::vector<Tensor> pre,post,logits;
    for(I field=0;field<fields;++field) {
      const I scale=field<h?0:field<2*h?1:2;
      auto scalar=inputs[2];scalar.shape={1,3};scalar=sliceColumns(scalar,scale,1);
      auto base=inputs[3];base.shape={1,fields};base=sliceColumns(base,field,1);
      auto affine=mhcScaleAdd(prefix+".affine"+std::to_string(field),mixes[field],scalar,base);
      if(field>=2*h) {logits.push_back(affine);continue;}
      auto gate=planarAlu(prefix+".gate"+std::to_string(field),affine,affine,"sigmoid",true,0.f,"bf16",false,
          {{field<h?"add":"multiply",field<h?epsilon:2.f}});
      if(field<h)pre.push_back(gate);else post.push_back(gate);
    }
    auto matrix=concat(logits);
    auto maximum=mhcMatrixReduce(prefix+".rowmax",matrix,h,true,"max");
    // The special ALU flushes FP16 subnormal exp results. A small value can
    // dominate a sparse column after Sinkhorn normalization. Compute the
    // half exponent in the LUT, then restore exp(x) in the FP32 multiplier.
    auto halfShift=planarAlu(prefix+".half_shift",matrix,mhcMatrixBroadcast(maximum,h,true),
                          "subtract",false,0.f,"f32",false,{{"multiply",.5f}});
    auto halfExp=planarImmediate(prefix+".half_exp",halfShift,"exp",0.f);
    auto exponential=planarAlu(prefix+".exp",halfExp,halfExp,"multiply");
    auto reciprocal=mhcMatrixReduce(prefix+".softmax_inverse",exponential,h,true,"add",{{"reciprocal",0.f}});
    matrix=planarAlu(prefix+".softmax",exponential,mhcMatrixBroadcast(reciprocal,h,true),"multiply",false,0.f,"f32",false,{{"add",epsilon}});
    matrix=mhcNormalize(prefix+".sinkhorn0.column",matrix,h,false,epsilon,iterations==1?"bf16":"f32");
    for(I i=1;i<iterations;++i) {
      matrix=mhcNormalize(prefix+".sinkhorn"+std::to_string(i)+".row",matrix,h,true,epsilon);
      matrix=mhcNormalize(prefix+".sinkhorn"+std::to_string(i)+".column",matrix,h,false,epsilon,i+1==iterations?"bf16":"f32");
    }
    preTiles.push_back(deltaTranspose(concat(pre)));postTiles.push_back(deltaTranspose(concat(post)));
    combTiles.push_back(deltaTranspose(matrix));mhcDrain();
  }
  auto comb=concat(combTiles);comb.shape={tokens,h,h};
  return {concat(preTiles),concat(postTiles),comb,concat(projectionTiles)};
}
// With one token, lanes can own adjacent hidden features. The four scalar
// coefficients are broadcast within a vector instead of replicating the
// entire activation 32 times to fill a token-lane tile.
Tensor lowerSingleTokenHc(const std::string &name, const std::vector<Tensor> &args, bool post) {
  const auto &residual=args[post?1:0];
  const I streams=residual.shape[1], hidden=residual.shape[2], word=target.memory().bytes_per_word;
  const V featureShape{hidden/word,word};
  auto features=[&](const Tensor &tensor,I stream) {
    return view(tensor,range(hidden,stream*hidden),featureShape);
  };
  auto coefficient=[&](const Tensor &tensor,I field) {
    return view(tensor,V(word,field),{1,word});
  };
  std::vector<Tensor> outputs;
  for(I dst=0;dst<(post?streams:1);++dst) {
    const auto stem=name+".stream"+std::to_string(dst);
    Tensor sum;
    for(I src=0;src<streams;++src) {
      auto x=features(residual,src);
      auto c=coefficient(args[post?3:1],post?src*streams+dst:src);
      const std::string dtype=(!post && src+1==streams)?"bf16":"f32";
      sum=src==0?planarAlu(stem+".product",x,c,"multiply",false,0.f,dtype):
                 mhcScaleAdd(stem+".add"+std::to_string(src),x,c,sum,dtype);
    }
    if(post)sum=mhcScaleAdd(stem+".post",features(args[0],0),coefficient(args[2],dst),sum,"bf16");
    outputs.push_back(sum);
    mhcDrain();
  }
  auto out=concat(outputs);
  out.shape=post?residual.shape:V{1,hidden};
  return out;
}
// A public tensor is token-major, while a feature-major NVX1 reduction
// writes one word per feature. Keep all internal users on the original
// words until a consumer or public return requires token-major input.
Tensor publicTokenRows(const std::string &tag,const Tensor &value) {
  const I word=target.memory().bytes_per_word;
  if(word!=32 || value.external() || value.dtype!="bf16" || value.shape.size()<2 ||
     value.refs.empty())return value;
  const auto tokens=value.shape.front(),features=value.size()/tokens;
  // Prove whole token words before introducing any FIFO nodes. A single
  // token in channel-major storage does not need another transpose.
  for(I t=0;t<tokens;t+=word)for(I c=0;c<features;++c) {
    auto a=value.refs[t*features+c];
    if(a.node<0 || a.index%word)return value;
    const auto &src=nodes.at(a.node).outputs.at(a.output);
    if(src.shape.size()!=2 || src.shape[1]!=word || src.dtype!=value.dtype)return value;
    for(I j=1;j<std::min<I>(word,tokens-t);++j) {
      auto b=value.refs[(t+j)*features+c];
      if(b.node!=a.node || b.output!=a.output || b.index!=a.index+j)return value;
    }
  }
  std::vector<Tensor> groups;
  for(I t=0;t<tokens;t+=word) {
    std::vector<Tensor> columns;
    for(I c=0;c<features;c+=word) {
      std::vector<Tensor> rows;
      for(I j=c;j<std::min<I>(features,c+word);++j) {
        auto a=value.refs[t*features+j];
        rows.push_back(sliceRows(nodes.at(a.node).outputs.at(a.output),a.index/word,1));
      }
      auto transposed=planarGatherTranspose(tag+".t"+std::to_string(t)+".c"+std::to_string(c),
                                           concat(rows),word,false);
      auto live=sliceRows(transposed,0,std::min<I>(word,tokens-t));
      columns.push_back(sliceColumns(live,0,rows.size()));
    }
    groups.push_back(concat(columns,1));
  }
  auto result=concat(groups);
  result.shape=value.shape;
  return result;
}

bool residentMhc() const {
  return policies.get("ftlpu.vxm_output_each") && policies.get("ftlpu.vxm_rne_boundaries") &&
         target.memory().bytes_per_word>=32 && target.memory().bytes_per_word%32==0;
}

// T32 is a logical group. Wider VXM words hold adjacent independent
// features, each with the same token order and matching coefficients.
I mhcFeaturesPerWord() const {
  return residentMhc() ? target.memory().bytes_per_word/32 : 1;
}
// The final inactive token lanes are repeated by the next mHC consumer.
// They cannot be observed, and are not part of the logical SSA result.
Tensor mhcResidualBlock(const std::string &name,Tensor input,I token,I column,I width,I live) {
  const I group=mhcFeaturesPerWord();
  // A collapse followed by expansion may already be in exactly this
  // feature-major word order. Prove the source of each observable lane.
  if (!input.external() && !input.refs.empty()) {
    const I stride=input.size()/input.shape[0];
    const auto first=input.refs[token*stride+column];
    const auto &source=nodes.at(first.node).outputs.at(first.output);
    if(source.shape==V{(width+group-1)/group,group*32} && source.dtype==input.dtype) {
      bool identity=true;
      for(I f=0;f<width && identity;++f)for(I t=0;t<32 && token+t<live;++t) {
        const auto ref=input.refs[(token+t)*stride+column+f];
        if(ref.node!=first.node || ref.output!=first.output || ref.index!=32*f+t) {
          identity=false;
          break;
        }
      }
      if(identity)return source;
    }
  }
  if(group==1 && token+32>live && !input.external() && input.dtype=="bf16" && width%32==0) {
    // A short token-major projection needs a FIFO transpose, not a
    // lane-changing MEM copy. The FIFO repeats the last captured row.
    input.shape={input.shape[0],input.size()/input.shape[0]};
    auto rows=sliceRows(input,token,live-token);
    std::vector<Tensor> blocks;
    for (I c=0;c<width;c+=32)
      blocks.push_back(planarGatherTranspose(name+".c"+std::to_string(c),
          sliceColumns(rows,column+c,32),32,true));
    return concat(blocks);
  }
  if(group==1)return mhcTokenBlock(name,input,token,column,width);
  const I rows=(width+group-1)/group,columns=input.size()/input.shape[0];
  V order;
  for(I f=0;f<rows*group;++f)
    for(I t=0;t<32;++t)
      order.push_back((token+t)*columns+column+std::min(f,width-1));
  return join(view(input,order,{rows,group*32}),name,true);
}
Tensor mhcResidualResult(Tensor words,I width) {
  if(mhcFeaturesPerWord()>1) {
    words.shape={words.size()/32,32};
    if(words.shape[0]!=width)words=sliceRows(words,0,width);
  }
  return deltaTranspose(words);
}

I mhcBlock(I limit) const {
  // A resident VXM repeat count fits 10 bits. Split only the independent
  // hidden dimension, never the reductions across residual streams.
  const I rows = residentMhc() ? std::min<I>(target.memory().words_per_bank,1023)
                               : target.memory().words_per_bank;
  const I block=std::min<I>(limit,rows*mhcFeaturesPerWord()/32*32);
  if (block<=0) throw std::runtime_error("mHC requires a complete token tile");
  return block;
}

Tensor residentMhcTerm(const std::string &name,const Tensor &x,const Tensor &coefficient,
                       const Tensor *previous,bool final) {
  auto product=planarAlu(name+".product",x,coefficient,"multiply");
  auto sum=previous ? planarAlu(name+".sum",product,*previous,"add") : product;
  // Preserve FP32 intermediates. Only the final conversion rounds to BF16.
  return final ? planarImmediate(name+".output",sum,"multiply",1.f,"bf16") : sum;
}

Tensor lowerHcPre(const std::string &name,const Tensor &input,const Tensor &pre,I live) {
  const I tokens=input.shape[0],h=input.shape[1],d=input.shape[2];
  const I block=mhcBlock(d);
  std::vector<Tensor> tiles;
  for(I token=0;token<tokens;token+=32) {
    std::vector<Tensor> pieces;
    for(I first=0;first<d;first+=block) {
      const I width=std::min(block,d-first);const auto prefix=name+".t"+std::to_string(token)+".d"+std::to_string(first);
      Tensor sum;
      for(I stream=0;stream<h;++stream) {
        auto x=mhcResidualBlock(prefix+".input"+std::to_string(stream),input,token,stream*d+first,width,live);
        auto c=mhcCoefficient(pre,token,stream,h,live);
        if (residentMhc()) {
          sum=residentMhcTerm(prefix+".term"+std::to_string(stream),x,c,stream ? &sum : nullptr,stream+1==h);
          continue;
        }
        sum=stream?mhcScaleAdd(prefix+".weighted_add"+std::to_string(stream),x,c,sum,stream+1==h?"bf16":"f32"):
            planarAlu(prefix+".multiply0",x,c,"multiply",false,0.f,h==1?"bf16":"f32");
      }
      pieces.push_back(mhcResidualResult(sum,width));mhcDrain();
    }
    tiles.push_back(concat(pieces,1));
  }
  return concat(tiles);
}
Tensor lowerHcPost(const std::string &name,const std::vector<Tensor> &inputs,I block,I live) {
  const auto &residual=inputs[1];const I tokens=residual.shape[0],h=residual.shape[1],d=residual.shape[2];
  if (residentMhc()) block=mhcBlock(block);
  std::vector<Tensor> tiles;
  for(I token=0;token<tokens;token+=32) {
    std::vector<std::vector<Tensor>> pieces(h);
    // Prepare each immutable sublayer block once for all output streams.
    // Keep the block loop outermost so its lifetime does not grow with D.
    for(I first=0;first<d;first+=block) {
      Tensor sublayer;
      for(I output=0;output<h;++output) {
        const I width=std::min(block,d-first);
        const auto prefix=name+".t"+std::to_string(token)+".h"+std::to_string(output)+".d"+std::to_string(first);
        Tensor sum;
        for(I stream=0;stream<h;++stream) {
          auto x=mhcResidualBlock(prefix+".residual"+std::to_string(stream),residual,token,stream*d+first,width,live);
          auto c=mhcCoefficient(inputs[3],token,stream*h+output,h*h,live);
          if (residentMhc()) {
            sum=residentMhcTerm(prefix+".term"+std::to_string(stream),x,c,stream ? &sum : nullptr,false);
            continue;
          }
          sum=stream?mhcScaleAdd(prefix+".weighted_add"+std::to_string(stream),x,c,sum):
              planarAlu(prefix+".residual_mul0",x,c,"multiply");
        }
        if(output==0)sublayer=mhcResidualBlock(prefix+".sublayer",inputs[0],token,first,width,live);
        auto coefficient=mhcCoefficient(inputs[2],token,output,h,live);
        auto result=residentMhc() ? residentMhcTerm(prefix+".result",sublayer,coefficient,&sum,true)
                                  : mhcScaleAdd(prefix+".result",sublayer,coefficient,sum,"bf16");
        pieces[output].push_back(mhcResidualResult(result,width));mhcDrain();
      }
    }
    std::vector<Tensor> streams;
    for(auto &stream:pieces)streams.push_back(concat(stream,1));
    tiles.push_back(concat(streams,1));
  }
  auto result=concat(tiles);result.shape=residual.shape;return result;
}
