// Striped attention shares immutable gain tables across token bands.
bool stripedBiasedAttention=false;
bool tileWideBias=false;

std::map<V,Tensor> residentGainTables;
bool shareStripeGains=false;
bool pairSoftmaxRows=false;
bool columnFlash=false;
bool groupedHeadPipeline=false;
bool groupedOutputPipeline=false;
bool scoreLookahead=false;
I projectedAttentionBegin=-1;
bool fuseColumnProducts=false;
bool exposeValueProjection=false,streamValueProjection=false;

// Keep real SSA inputs and intermediate types in the Kernel. The second
// product either scales the first result or forms the other arm of an add.
Tensor columnProducts(const std::string &label,const std::vector<Tensor> &args,
                      bool affine=false,bool narrowInput=false,bool productFirst=true) {
  const bool parallel=args.size()==4;
  const bool normalize=args.size()==5 && affine && !narrowInput;
  if(!parallel && !normalize && args.size()!=3)throw std::runtime_error("invalid column product inputs");
  Tensor result;
  result.shape=args.front().shape;
  result.dtype="bf16";
  mlir::OpBuilder b(&context);
  const auto loc=b.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> m=mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> types;
  for(auto &arg:args)types.push_back(type(&context,arg));
  auto fn=mlir::func::FuncOp::create(loc,"products",b.getFunctionType(types,{type(&context,result)}));
  fn->setAttr("ftlpu.vector_bf16_spill",b.getBoolAttr(true));
  fn->setAttr("ftlpu.vector_independent_ports",b.getBoolAttr(true));
  for(auto attr:{"ftlpu.tight_serial_schedule","ftlpu.column_rows","ftlpu.column_products"})
    fn->setAttr(attr,b.getUnitAttr());
  if(affine)fn->setAttr("ftlpu.column_affine",b.getUnitAttr());
  if(normalize)fn->setAttr("ftlpu.channel_affine",b.getUnitAttr());
  m->push_back(fn);
  b.setInsertionPointToStart(fn.addEntryBlock());
  auto alu=[&](llvm::StringRef kind,mlir::Value a,mlir::Value c,bool narrow) {
    Tensor t=result;
    if(!narrow)t.dtype="f32";
    mlir::OperationState op(loc,fc::kernel::VectorAluOp::getOperationName());
    op.addOperands({a,c});op.addTypes(type(&context,t));
    op.addAttribute("kind",b.getStringAttr(kind));
    op.addAttribute("use_immediate",b.getBoolAttr(kind=="cast"));
    op.addAttribute("immediate",b.getF32FloatAttr(0.f));
    op.addAttribute("reduce",b.getBoolAttr(false));
    op.addAttribute("ftlpu.vector_require_fp32",b.getUnitAttr());
    return b.create(op)->getResult(0);
  };
  auto a=fn.getArgument(0),other=fn.getArgument(1),c=fn.getArgument(2);
  auto x=narrowInput?alu("cast",a,a,true):mlir::Value(a);
  x=narrowInput?alu("multiply",other,x,true):alu("multiply",x,other,parallel||(affine&&!normalize));
  if(normalize) {
    x=alu("multiply",x,c,true);
    x=alu("multiply",x,fn.getArgument(3),true);
    c=fn.getArgument(4);
  }
  if(affine)
    x=productFirst?alu("add",x,c,true):alu("add",c,x,true);
  else if(parallel) {
    auto y=alu("multiply",c,fn.getArgument(3),true);
    x=alu("add",x,y,true);
  } else x=alu("multiply",x,c,true);
  b.create<mlir::func::ReturnOp>(loc,x);
  std::string source;llvm::raw_string_ostream os(source);m->print(os);
  return markColumnRows(add(label,source,args,{result})[0]);
}
// Keep the left fold visible in the Kernel. A full group consists of
// two independent pairs of partials and the previous FP32 accumulator.
Tensor columnRowSum(const std::string &label, const std::vector<Tensor> &terms) {
  if (terms.size() == 2)
    return markColumnRows(planarAlu(label,terms[0],terms[1],"add"));
  Tensor result;
  result.shape = {1, target.memory().bytes_per_word};
  result.dtype = "f32";
  if (terms.size() < 3 || terms.size() > 5 ||
      !llvm::all_of(terms,[&](const auto &v) {
        return v.shape == result.shape && v.dtype == result.dtype;
      }))
    throw std::runtime_error("invalid ordered row sum");
  mlir::OpBuilder b(&context);
  const auto loc = b.getUnknownLoc();
  auto ty = type(&context,result);
  llvm::SmallVector<mlir::Type> types(terms.size(),ty);
  mlir::OwningOpRef<mlir::ModuleOp> m = mlir::ModuleOp::create(loc);
  auto fn = mlir::func::FuncOp::create(loc,"ordered_add",b.getFunctionType(types,{ty}));
  fn->setAttr("ftlpu.vector_bf16_spill",b.getBoolAttr(true));
  fn->setAttr("ftlpu.vector_independent_ports",b.getBoolAttr(true));
  for (auto key : {"ftlpu.tight_serial_schedule","ftlpu.column_rows","ftlpu.column_adds"})
    fn->setAttr(key,b.getUnitAttr());
  m->push_back(fn);
  b.setInsertionPointToStart(fn.addEntryBlock());
  mlir::Value sum = fn.getArgument(0);
  for (unsigned i = 1; i < terms.size(); ++i) {
    mlir::OperationState op(loc,fc::kernel::VectorAluOp::getOperationName());
    op.addOperands({sum,fn.getArgument(i)});
    op.addTypes(ty);
    op.addAttribute("kind",b.getStringAttr("add"));
    op.addAttribute("use_immediate",b.getBoolAttr(false));
    op.addAttribute("immediate",b.getF32FloatAttr(0.f));
    op.addAttribute("reduce",b.getBoolAttr(false));
    op.addAttribute("ftlpu.vector_require_fp32",b.getUnitAttr());
    sum = b.create(op)->getResult(0);
  }
  b.create<mlir::func::ReturnOp>(loc,sum);
  std::string source;
  llvm::raw_string_ostream os(source);
  m->print(os);
  return markColumnRows(add(label,source,terms,{result})[0]);
}

Tensor markColumnRows(Tensor t) {
  nodes.back().function->setAttr("ftlpu.column_rows",mlir::UnitAttr::get(&context));
  if (columnAffine || (columnQK && splitMxmResults))
    nodes.back().function->setAttr("ftlpu.column_compact_issue",mlir::UnitAttr::get(&context));
  return t;
}
Tensor residentGainWord(const std::string &name,const Tensor &gain,I first,I count) {
  const I width=target.memory().bytes_per_word;
  if(first<0 || count<=0 || first>gain.size()-count || gain.dtype!="f32")
    throw std::runtime_error("invalid resident gain extent");
  // Reuse an immutable argument interval, never equal values from
  // different arguments. Keep gather views on their original path.
  // For projected heads keep the argument view visible to the physical
  // binder. A join would force an extra gather before every multiply.
  const bool reusable=shareStripeGains && !residentHeadRotary && gain.external() && gain.constant>=0 &&
                      gain.sourceContiguous && gain.sourceView.empty();
  const V key{gain.constant,gain.sourceOffset,gain.size(),first,count,width};
  if(reusable) {
    auto known=residentGainTables.find(key);
    if(known!=residentGainTables.end())return known->second;
  }
  V order;
  order.reserve(count*width);
  for(I i=0;i<count;++i)
    for(I j=0;j<width;++j)order.push_back(first+i);
  auto table=view(gain,order,{count,width});
  if(!reusable)return table;
  return residentGainTables.emplace(key,join(table,name+".gain",true)).first->second;
}

// Stop at the first source discontinuity in any channel word. Each
// capture then consists of complete token rows from one producer.
Tensor stripedRowNorm(const std::string &name,const Tensor &x,const Tensor &gain,float epsilon) {
  const I word=target.memory().bytes_per_word, cols=x.shape[1];
  std::vector<Tensor> tiles,original;
  for(I first=0;first<x.shape[0];) {
    I live=std::min(word,x.shape[0]-first);
    if(!x.external()) {
      for(I c=0;c<cols && live>1;c+=word) {
        const auto base=x.refs[first*cols+c];
        if(base.node<0)throw std::runtime_error("missing row producer "+name);
        const auto &shape=nodes.at(base.node).outputs.at(base.output).shape;
        if(shape.size()!=2)throw std::runtime_error("invalid row producer "+name);
        for(I j=1;j<live;++j) {
          const auto next=x.refs[(first+j)*cols+c];
          if(next.node!=base.node || next.output!=base.output ||
             next.index!=base.index+j*shape[1]) {live=j;break;}
        }
      }
    }
    auto part=sliceRows(x,first,live);
    tiles.push_back(residentRowNorm(name+".t"+std::to_string(first),part,gain,epsilon));
    if(x.external()) {
      const auto key=bf16InputKey(part);
      if(key.empty() || !residentBf16Inputs.count(key))
        throw std::runtime_error("unbound input rows "+name);
      original.push_back(residentBf16Inputs.at(key));
    }
    first+=live;
  }
  if(x.external()) {
    const auto key=bf16InputKey(x);
    if(key.empty())throw std::runtime_error("invalid input view "+name);
    residentBf16Inputs.emplace(key,concat(original,0));
  }
  return concat(tiles,0);
}

Tensor columnRmsFactor(const std::string &prefix,const Tensor &sum,I hidden,float epsilon) {
    // Retain variance and the LUT seed on distinct column taps. Do not
    // reassociate (variance * seed) * seed or move either rounding point.
    return markColumnRows(pointwiseChain(prefix+".factor",sum,sum,"multiply",true,
        1.f/hidden,"f32",false,{{"add",epsilon},{"rsqrt"},
          {"multiply",0.f,ChainRhs::Intermediate,1},
          {"multiply",0.f,ChainRhs::Intermediate,2},
          {"multiply",-.5f},{"add",1.5f},{"multiply",0.f,ChainRhs::Intermediate,2}}));
}

// A head and a multi-word row use identical FP32 Newton arithmetic.
Tensor residentRmsFactor(const std::string &prefix,const Tensor &sum,I hidden,float epsilon) {
  auto mean=planarImmediate(prefix+".mean",sum,"multiply",1.f/hidden);
  auto variance=planarImmediate(prefix+".epsilon",mean,"add",epsilon);
  auto seed=planarImmediate(prefix+".seed",variance,"rsqrt");
  auto product=planarAlu(prefix+".var_seed",variance,seed,"multiply");
  auto correction=planarAlu(prefix+".newton",product,seed,"multiply",false,0.f,
                            "f32",false,{{"multiply",-.5f},{"add",1.5f}});
  auto factor=planarAlu(prefix+".factor",seed,correction,"multiply");
  return factor;
}

// Reduce in word order. Only token lanes may be repeated. The last
// channel block contributes its actual length to the sum of squares.
Tensor residentRowNorm(const std::string &name,const Tensor &x,const Tensor &gain,float epsilon,
                       const Tensor *scale=nullptr,const Tensor *shift=nullptr,bool productFirst=true) {
  const I word=target.memory().bytes_per_word,hidden=x.shape[1],live=x.shape[0];
  if(live<=0 || live>word || hidden<=0 || gain.size()!=hidden || !gain.external() ||
      (gain.dtype!="f32" && !(gain.dtype=="bf16" && scale && shift && channelAffine)) || x.dtype!="bf16")
    throw std::runtime_error("invalid resident row norm");
  std::vector<Tensor> blocks,columns,inputWords;
  Tensor sum;
  for(I c=0;c<hidden;c+=word) {
    const I n=std::min(word,hidden-c);
    auto label=name+".c"+std::to_string(c);
    auto part=sliceColumns(x,c,n);
    if(x.external()) {
      auto full=join(sliceColumns(x,c,word,true),label+".input",true);
      part=sliceColumns(full,0,n);
      inputWords.push_back(scale?full:part);
    }
    blocks.push_back(planarGatherTranspose(label+".features",part,word,true));
    if(!pairedNormInputs) {
      auto &block=blocks.back();
      auto partial=planarProductSum(label+".partial",block,block,true);
      if(columnAffine)partial=markColumnRows(std::move(partial));
      sum=c?planarAlu(label+".sum",sum,partial,"add"):partial;
      if(columnAffine && c)sum=markColumnRows(std::move(sum));
    }
  }
  if(pairedNormInputs) {
    // First expose the two independent FIFO pipelines. Only partials
    // are independent. Preserve the ordered FP32 additions across words.
    const I group=orderedColumnAdds?4:2;
    for(I i=0;i<I(blocks.size());i+=group) {
      std::vector<Tensor> partial;
      for(I j=i;j<std::min<I>(i+group,blocks.size());++j) {
        auto label=name+".c"+std::to_string(j*word);
        partial.push_back(markColumnRows(planarProductSum(label+".partial",blocks[j],blocks[j],true)));
      }
      if(orderedColumnAdds) {
        const auto label=name+".c"+std::to_string((i+partial.size()-1)*word)+".sum";
        if(i)partial.insert(partial.begin(),sum);
        sum=columnRowSum(label,partial);
        continue;
      }
      for(I j=i;j<i+I(partial.size());++j) {
        auto label=name+".c"+std::to_string(j*word);
        sum=j?markColumnRows(planarAlu(label+".sum",sum,partial[j-i],"add")):partial[j-i];
      }
    }
  }
  if(x.external() && !scale) {
    const V key=bf16InputKey(x);
    if(!key.empty()) residentBf16Inputs.emplace(key,concat(inputWords,1));
  }
  auto factor=columnAffine?columnRmsFactor(name,sum,hidden,epsilon):
                           residentRmsFactor(name,sum,hidden,epsilon);
  // Leave the first operand in token order. Transpose the one factor
  // vector once, replicating each value across a complete destination word.
  if(scale) {
    if(!shift || live!=word || !columnAffine || !channelAffine || !x.external())
      throw std::runtime_error("incompatible token-major affine normalization");
    V broadcast;
    for(I r=0;r<word;++r)broadcast.insert(broadcast.end(),word,r);
    auto table=join(view(factor,broadcast,{word,word}),name+".factor_rows",true);
    for(I c=0;c<hidden;c+=word) {
      const I n=std::min(word,hidden-c);
      V channels;
      for(I j=0;j<word;++j)channels.push_back(c+std::min(j,n-1));
      auto gamma=view(gain,channels,{1,word});
      auto result=columnProducts(name+".affine"+std::to_string(c),{
          inputWords.at(c/word),gamma,table,sliceColumns(*scale,c,word,true),
          sliceColumns(*shift,c,word,true)},true,false,productFirst);
      columns.push_back(sliceColumns(result,0,n));
    }
    return concat(columns,1);
  }
  for(I c=0;c<hidden;c+=word) {
    const I n=std::min(word,hidden-c);
    const auto label=name+".c"+std::to_string(c);
    auto gamma=residentGainWord(label,gain,c,n);
    auto scaled=columnAffine?columnProducts(label+".scaled",{blocks[c/word],gamma,factor}):
        planarBinaryResult(label+".scaled",
            planarAlu(label+".weighted",blocks[c/word],gamma,"multiply"),factor,"multiply","bf16");
    auto restored=planarGatherTranspose(label+".restore",scaled,word,true);
    columns.push_back(columnAffine ? restored : sliceColumns(sliceRows(restored,0,live),0,n));
  }
  return concat(columns,1);
}

// One FP32 arithmetic path for external, grouped and per-head FIFO input.
// Padding is confined to the token axis and removed before exposing the view.
Tensor normalizeResidentHeadWords(const std::string &prefix,const Tensor &v,
                                  const Tensor &gain,float epsilon,I live) {
  const I word=target.memory().bytes_per_word,hidden=gain.size();
  if(v.dtype!="bf16" || v.shape!=V{hidden,word} || gain.dtype!="f32" ||
     hidden<=0 || hidden>=word || live<=0 || live>word)
    throw std::runtime_error("invalid resident head feature words");
  const auto label=prefix+".c0";
  auto gamma=residentGainWord(label,gain,0,hidden);
  if(columnQK) {
    // Each lane contains one token. Accumulate feature squares in the
    // original order. The last-row reduction must finish before rsqrt.
    auto sum=markColumnRows(planarProductSum(label+".partial",v,v,true));
    auto factor=columnRmsFactor(prefix,sum,hidden,epsilon);
    if(fuseColumnProducts) {
      auto scaled=columnProducts(label+".scaled",{v,gamma,factor});
      return sliceRows(transpose2dView(scaled),0,live);
    }
    auto weighted=markColumnRows(planarAlu(label+".weighted",v,gamma,"multiply"));
    auto scaled=markColumnRows(planarAlu(label+".scaled",weighted,factor,"multiply",false,0.f,"bf16"));
    return sliceRows(transpose2dView(scaled),0,live);
  }
  // The existing packed square matcher requires a multiple of 32 lanes.
  const bool fuse=word%32==0 && !std::getenv("FTLPU_DISABLE_RESIDENT_SQUARE_SUM");
  auto sum=planarProductSum(label+".partial",v,v,fuse);
  auto factor=residentRmsFactor(prefix,sum,hidden,epsilon);
  auto weighted=planarAlu(label+".weighted",v,gamma,"multiply");
  auto scaled=planarAlu(label+".scaled",weighted,factor,"multiply");
  if(shortBiasedAttention)
    scaled=planarImmediate(label+".round",scaled,"multiply",1.f,"bf16");
  return sliceRows(transpose2dView(scaled),0,live);
}

// Keep the FP32 result in feature words. The reshape is a view, then
// lowerMultiAxisRotary performs the first and only conversion of the norm.
Tensor lowerResidentHeadNorm(const std::string &name,const Tensor &x,
                             const Tensor &gain,float epsilon) {
  const I word=target.memory().bytes_per_word,hidden=x.shape[1];
  std::vector<Tensor> tiles;
  for(I t=0;t<x.shape[0];t+=word) {
    const I live=std::min(word,x.shape[0]-t);
    const auto prefix=name+".rows"+std::to_string(t);
    const auto label=prefix+".c0";
    // Repeat only the final valid coordinate for FIFO padding. Remove
    // all padded feature rows before the ordered FP32 sum of squares.
    V order;
    for(I r=0;r<live;++r)for(I d=0;d<word;++d)
      order.push_back((t+r)*hidden+std::min(d,hidden-1));
    auto packed=join(view(x,order,{live,word}),label+".word0.input",true);
    auto features=paddedWordTranspose(label+".word0.features",packed,false);
    auto v=sliceRows(features,0,hidden);
    tiles.push_back(normalizeResidentHeadWords(prefix,v,gain,epsilon,live));
  }
  return concat(tiles);
}

// The native resident VXM cannot consume the old every-cycle feedback
// schedule. Make reduction ranges, conversions and transpose tiles visible
// to Plan so that their SRAM and queue requirements are checked together.
Tensor lowerResidentRmsNorm(const std::string &name,const Tensor &x,
                            const Tensor &gain,float epsilon) {
  const I tile=target.throughput().mxm_rows;
  std::vector<Tensor> tiles;
  const I hidden=x.shape[1];
  for(I r=0;r<x.shape[0];r+=tile) {
    const auto prefix=name+".rows"+std::to_string(r);
    const I live=std::min(tile,x.shape[0]-r);
    auto rows=sliceRows(x,r,live);
    if(rows.external()) rows=join(rows,prefix+".ingress",true);
    std::vector<Tensor> inputs,blocks;
    std::optional<Tensor> sum;
    // The resident repeat count is ten bits. Keep complete FIFO tiles.
    const I chunk=(1023/tile)*tile;
    for(I first=0;first<hidden;first+=chunk) {
      const I n=std::min(chunk,hidden-first);
      const auto label=prefix+".c"+std::to_string(first);
      std::vector<Tensor> local;
      for(I c=0;c<n;c+=tile)
        local.push_back(planarGatherTranspose(label+".terms"+std::to_string(c),
            sliceColumns(rows,first+c,tile),tile,true));
      auto v=concat(local);
      inputs.push_back(v);
      auto squares=flashTimeOp(label+".squares",v,"multiply","f32",&v);
      auto partial=flashTimeOp(label+".partial",squares,"multiply","f32",nullptr,1.f,"add");
      sum=sum?flashTimeOp(label+".sum",*sum,"add","f32",&partial):partial;
    }
    auto mean=flashTimeOp(prefix+".mean",*sum,"multiply","f32",nullptr,1.f/hidden);
    auto variance=flashTimeOp(prefix+".epsilon",mean,"add","f32",nullptr,epsilon);
    auto factor=flashTimeOp(prefix+".factor",variance,"rsqrt","f32");
    I first=0;
    for(auto &v:inputs) {
      const I n=v.shape[0];
      const auto label=prefix+".c"+std::to_string(first);
      V indices;
      for(I c=0;c<n;++c) for(I lane=0;lane<tile;++lane) indices.push_back(first+c);
      auto gamma=view(gain,indices,{n,tile});
      auto unit=flashTimeOp(label+".unit",v,"multiply","f32",&factor);
      auto scaled=flashTimeOp(label+".scaled",unit,"multiply","f32",&gamma);
      // An identity scale to BF16 selects the RNE ingress conversion.
      auto rounded=flashTimeOp(label+".round",scaled,"multiply","bf16",nullptr,1.f);
      std::vector<Tensor> restored;
      for(I c=0;c<n;c+=tile)
        restored.push_back(planarGatherTranspose(label+".restore"+std::to_string(c),
            sliceRows(rounded,c,tile),tile,true));
      blocks.push_back(concat(restored,1));
      first+=n;
    }
    tiles.push_back(sliceRows(concat(blocks,1),0,live));
  }
  return concat(tiles);
}

// A residual can reread the original activation directly from the same
// planar pages captured for its pre-norm. A complete immutable tensor and
// a contiguous slice have distinct keys even when their shapes match.
std::map<V,Tensor> residentBf16Inputs;
// Internally, a normalized head can occupy one lane across successive
// feature words. A diagnostic output needs that head in logical row order.
void exportFeatureRowNorm(Tensor &value,const std::string &name) {
  if (value.dtype!="bf16" || value.shape.size()!=2 || value.refs.empty() ||
      value.refs.front().node<0 || !nodes[value.refs.front().node].normFeaturesInRows)
    return;
  const auto groups=planFeatureRowGroups(value,target.memory().bytes_per_word);
  if (groups.empty()) return;
  std::vector<Tensor> ordered(value.shape[0]);
  for (const auto &group:groups) {
    auto features=sliceColumns(group.features,0,group.logicalRows.size());
    const auto label=name+".source"+std::to_string(features.refs.front().node);
    auto rows=planarGatherTranspose(label,std::move(features),value.shape[1],false);
    for (I i=0;i<I(group.logicalRows.size());++i)
      ordered[group.logicalRows[i]]=sliceRows(rows,i,1);
  }
  value=concat(ordered);
}
V bf16InputKey(const Tensor &x) const {
  if (!x.external() || x.dtype!="bf16" || !x.sourceContiguous || !x.sourceView.empty() ||
      x.shape.size()!=2) return {};
  return {x.constant,x.sourceOffset,x.shape[0],x.shape[1]};
}

Tensor residentPointwiseInput(const Tensor &x,const std::string &name) {
  const auto key=bf16InputKey(x);
  if (key.empty()) return x;
  auto found=residentBf16Inputs.find(key);
  if (found!=residentBf16Inputs.end()) return found->second;
  // Upload a coefficient row once, including when token stripes reuse it.
  if (x.shape[0]==1 && x.shape[1]<=target.memory().bytes_per_word*target.memory().words_per_bank) {
    auto bound=join(x,name,true);
    residentBf16Inputs.emplace(key,bound);
    return bound;
  }
  return x;
}

// Split a packed producer row into independent normalization rows. The first
// FIFO puts features in MEM addresses, where even a head crossing a word
// boundary is a contiguous address range. The second puts each head in the
// low lanes of its own word, preserving the input token order.
Tensor unpackNormRows(const std::string &name, const Tensor &x, bool independentHeads,
                      const Tensor &gain,float epsilon,
                      const std::string &resultType,bool &completed,I projectedWidth=0) {
  const I channels=x.shape[1], word=target.memory().bytes_per_word;
  const bool resident=projectedWidth>0;
  const auto packed=packedHeadRowWidth(x,word,projectedWidth);
  if (!packed) return {};
  const I width=*packed, tokens=x.size()/width;
  strategySelections.push_back(J{{"node",name},{"selected","packed_head_rows"},
      {"tokens",tokens},{"packed_features",width},{"head_features",channels}});
  auto normalizeFeatures=[&](const std::string &label,Tensor features,I live) {
    if(resident)return normalizeResidentHeadWords(label+".rows0",features,gain,epsilon,live);
    Node norm;
    norm.name=label;
    norm.normFeaturesInRows=true;
    norm.planarNormEpsilon=epsilon;
    norm.inputs={std::move(features),gain};
    norm.outputs={output(nodes.size(),0,{channels,word},resultType)};
    auto rows=transpose2dView(norm.outputs.front());
    nodes.push_back(std::move(norm));
    return rows;
  };
  auto matrix=x;
  matrix.shape={tokens,width};
  const I heads = width / channels;
  // For independent normalizations a full FIFO of tokens from the same
  // head already supplies the contiguous rows consumed by PlanarNormTileStorage.
  const bool keepHeadTiles=independentHeads && (resident || tokens%word==0) && heads>1;
  std::vector<Tensor> stripes;
  for (I t = 0; t < tokens; t += word) {
    const I rows = std::min(word, tokens - t);
    const auto prefix = name + ".unpack" + std::to_string(t);
    auto tokenRows = sliceRows(matrix, t, rows);
    // Heads with the same starting lane need the same crop after a FIFO
    // transpose. Capture (token,head) pairs together, including the second
    // source word when a head straddles the word boundary.
    std::map<I,V> byLane;
    for (I h=0;h<heads;++h) byLane[h*channels%word].push_back(h);
    I captures=0;
    for (const auto &[lane,group]:byLane)
      captures+=((rows*I(group.size())+word-1)/word)*(2+(lane+channels>word));
    const bool fitsGroup=tokens<word &&
        tokens*heads<=std::min(target.memory().words_per_bank,target.memory().sram_depth_rows);
    if ((!keepHeadTiles || (resident && fitsGroup)) && captures<heads+(width+word-1)/word) {
      const bool directNorm=fitsGroup && (resident || (resultType=="bf16" && independentHeads));
      std::vector<Tensor> ordered(rows*heads);
      for (const auto &[lane,group]:byLane) {
        const I groupSize=I(group.size()), count=rows*groupSize;
        for (I start=0;start<count;start+=word) {
          const I live=std::min(word,count-start);
          const auto label=prefix+".lane"+std::to_string(lane)+"."+std::to_string(start);
          std::vector<Tensor> pieces;
          for (I offset=0;offset<channels;) {
            const I first=(lane+offset)%word;
            const I size=std::min(channels-offset,word-first);
            std::vector<Tensor> capture;
            for (I i=start;i<start+live;++i) {
              const I head=group[i%groupSize], column=head*channels+offset-first;
              capture.push_back(sliceColumns(sliceRows(tokenRows,i/groupSize,1),column,first+size));
            }
            auto features=planarGatherTranspose(label+".part"+std::to_string(offset),
                                                concat(capture),directNorm?word:live,resident);
            pieces.push_back(sliceRows(features,first,size));
            offset+=size;
          }
          Tensor packed;
          if (directNorm) {
            // Lane i stays with its (token,head) through the reduction.
            // Logically undo the grouping by assigning row references.
            // Mirrored FIFO pieces already contain complete token words.
            // Keep their producer references for the resident VXM reader.
            Tensor features=pieces.size()==1?pieces.front():concat(pieces);
            if(!resident && pieces.size()>1)features=join(features,label+".features",true);
            packed=normalizeFeatures(label+".norm",std::move(features),live);
          } else packed=planarGatherTranspose(label+".heads",concat(pieces),word,false);
          for (I i=start;i<start+live;++i)
            ordered[(i/groupSize)*heads+group[i%groupSize]]=sliceRows(packed,i-start,1);
        }
      }
      stripes.push_back(concat(ordered));
      if (directNorm) {completed=true;return stripes.back();}
      continue;
    }
    std::vector<Tensor> blocks, headTiles;
    I nextHead=0;
    for (I c = 0; c < width; c += word) {
      auto part = sliceColumns(tokenRows, c, std::min(word, width - c));
      blocks.push_back(planarGatherTranspose(prefix + ".features" + std::to_string(c),
                                            std::move(part), resident?word:rows, resident));
      // Emit each reduction as soon as its last feature arrives. A head
      // crossing a FIFO boundary needs only the tail and the next prefix.
      const I available=std::min(width,c+word);
      while (keepHeadTiles && nextHead<heads && (nextHead+1)*channels<=available) {
        const I start=nextHead*channels, offset=start%word;
        const I count=std::min(channels,word-offset);
        auto input=sliceRows(blocks[start/word],offset,count);
        const auto suffix=std::to_string((t*heads+nextHead*word));
        if (count<channels) {
          input=concat({input,sliceRows(blocks.back(),0,channels-count)});
          if(!resident)input=join(input,name+".features"+suffix);
        }
        headTiles.push_back(normalizeFeatures(name+".token"+suffix,std::move(input),rows));
        ++nextHead;
      }
    }
    if (keepHeadTiles) {
      stripes.push_back(transposeRowGroups(concat(headTiles),heads,rows));
      continue;
    }
    const auto features = concat(blocks);
    std::vector<Tensor> headRows;
    for (I h = 0; h < heads; ++h) {
      auto part = sliceRows(features, h * channels, channels);
      headRows.push_back(planarGatherTranspose(prefix + ".head" + std::to_string(h),
                                               std::move(part), word, false));
    }
    auto stripe = concat(headRows, 1);
    stripe.shape = {rows * heads, word};
    stripes.push_back(std::move(stripe));
  }
  completed=keepHeadTiles;
  return concat(stripes);
}

bool supportsPlanarRmsNorm() const {
  return target.memory().bytes_per_word % 2 == 0 &&
         target.streams().streams_per_direction == 32 &&
         target.throughput().vxm_alus == 16;
}

// The optional legacy epilogue owns its coefficients. Ordinary RMSNorm
// tiles have only the activation and gain, including for ragged head rows.
template <typename FinishTile>
Tensor lowerRmsNormTiles(const std::string &name, const Tensor &x, const Tensor &gamma,
                         float epsilon, const std::string &resultType,
                         bool independentHeads, FinishTile finishTile) {
  if (!gamma.external())
    throw std::runtime_error("planar RMSNorm requires immutable gamma");
  // The FIFO tiles use planar transport even in a graph containing only RMSNorm.
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide", mlir::BoolAttr::get(&context, true));
  policies = attrs.getDictionary(&context);
  const I rows = x.shape[0], cols = x.shape[1], word = target.memory().bytes_per_word;
  const I padded = (cols + word - 1) / word * word;
  Tensor gainParameter;
  if (gamma.hasUnboundPayload()) {
    gainParameter.shape={1,padded};
    gainParameter.dtype="f32";
    gainParameter.constant=deltaConstantId++;
  } else {
    std::vector<float> values(padded, 0.f);
    if (gamma.dtype=="f32")
      std::memcpy(values.data(),gamma.data.data(),sizeof(float)*cols);
    else if (gamma.dtype=="bf16") {
      for (I c=0;c<cols;++c) {
        uint16_t bits;
        std::memcpy(&bits,gamma.data.data()+sizeof(bits)*c,sizeof(bits));
        values[c]=ftlpu::Bf16::from_bits(bits).to_float();
      }
    } else throw std::runtime_error("planar RMSNorm requires BF16 or FP32 gamma");
    gainParameter=deltaConstant({1,padded},values);
  }
  // Independently produced compact rows (e.g. scan windows) own one
  // word per row, even when the logical row width is smaller. Preserve
  // their grouping through the FIFO instead of interpreting a reshape as
  // densely packed channels or constructing one normalization per row.
  if (independentHeads && !x.external() && cols<word && rows>1 && resultType=="bf16" &&
      I(x.refs.size())==x.size() && word>32 && x.refs.producers().size()>1) {
    std::map<std::pair<I,I>,V> groups;
    bool compact=true;
    for (I row=0;row<rows && compact;++row) {
      const auto base=x.refs[row*cols];
      if (base.node<0 || base.index%cols) {compact=false;break;}
      const auto &src=nodes.at(base.node).outputs.at(base.output);
      if (src.shape.size()!=2 || src.shape[1]!=cols || src.dtype!="bf16") {compact=false;break;}
      for (I c=1;c<cols;++c) {
        auto ref=x.refs[row*cols+c];
        if (ref.node!=base.node || ref.output!=base.output || ref.index!=base.index+c) {
          compact=false;break;
        }
      }
      groups[{base.node,base.output}].push_back(row);
    }
    if (compact) {
      V order;
      for (const auto &group:groups) order.insert(order.end(),group.second.begin(),group.second.end());
      std::vector<Tensor> normalized(rows);
      for (I start=0;start<rows;start+=word) {
        const I live=std::min(rows-start,word);
        const auto tag=name+".window"+std::to_string(start);
        Tensor batch;batch.shape={live,cols};batch.dtype=x.dtype;
        for (I i=0;i<live;++i) batch.refs.append(x.refs,order[start+i]*cols,cols);
        auto restored=residentRowNorm(tag,batch,sliceColumns(gainParameter,0,cols),epsilon);
        for (I i=0;i<live;++i) normalized[order[start+i]]=sliceRows(restored,i,1);
      }
      return concat(normalized);
    }
  }
  auto gain=join(gainParameter,name+".gain",true);
  bool completed=false;
  const auto unpacked = unpackNormRows(name,x,independentHeads,gain,epsilon,resultType,completed);
  if (completed) return unpacked;
  std::vector<Tensor> tiles;
  for (I first = 0; first < rows;) {
    I live = std::min(word, rows - first);
    // A FIFO capture advances one address per token within a single home.
    // A row-tiled upstream producer may change home inside this window;
    // stop the window at the earliest such boundary across channel words.
    if (!x.external() && unpacked.shape.empty()) {
      for (I c=0;c<cols && live>1;c+=word) {
        const Ref base=x.refs[first*cols+c];
        if (base.node<0) continue;
        const auto &shape=nodes[base.node].outputs[base.output].shape;
        if (shape.size()!=2) continue;
        for (I r=1;r<live;++r) {
          const Ref next=x.refs[(first+r)*cols+c];
          if (next.node!=base.node || next.output!=base.output ||
              next.index!=base.index+r*shape[1]) {
            live=r;
            break;
          }
        }
      }
    }
    auto input = sliceRows(x, first, live);
    if (!unpacked.shape.empty()) {
      auto page = sliceRows(unpacked, first, live);
      page=join(std::move(page),name + ".rows" + std::to_string(first));
      input = sliceColumns(page, 0, cols);
    } else if (input.external()) {
      std::vector<Tensor> pages;
      for (I c = 0; c < cols; c += word) {
        auto page = join(sliceColumns(input, c, word, true),
                         name + ".input" + std::to_string(first) + "." +
                             std::to_string(c));
        pages.push_back(sliceColumns(page, 0, std::min(word, cols - c)));
      }
      input = concat(pages, 1);
      if (live==rows) {
        const V key=bf16InputKey(x);
        if (!key.empty()) residentBf16Inputs.emplace(key,input);
      }
    }
    Node n;
    n.name = name + ".token" + std::to_string(first);
    n.planarNormEpsilon = epsilon;
    n.inputs = {std::move(input)};
    finishTile(n, first, live, word);
    n.inputs.push_back(gain);
    std::vector<Tensor> columns;
    for (I c = 0; c < cols; c += word) {
      n.outputs.push_back(output(nodes.size(), c / word, {live, word}, resultType));
      columns.push_back(
          sliceColumns(n.outputs.back(), 0, std::min(word, cols - c)));
    }
    nodes.push_back(std::move(n));
    tiles.push_back(concat(columns, 1));
    first+=live;
  }
  return concat(tiles);
}

Tensor lowerPlanarRmsNorm(const std::string &name, const Tensor &x, const Tensor &gamma,
                         float epsilon, const std::string &resultType) {
  return lowerRmsNormTiles(name, x, gamma, epsilon, resultType, true,
                          [](Node &, I, I, I) {});
}
