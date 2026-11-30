// Half-split RoPE uses word-aligned planar halves. Express the arithmetic
// before physical allocation; do not disguise a within-word permutation as
// a MEM copy. Coefficients remain FP32 until the final BF16 result boundary.
Tensor lowerHalfSplitRotary(const std::string &name,const Tensor &input,
    I rotaryDim,I rotaryOffset,float theta,bool inverse,I position,
    bool bf16Coefficients=false,const Tensor *bias=nullptr) {
  const I tokens=input.shape[0],heads=input.shape[1],width=input.shape[2];
  if(rotaryDim<=0 || rotaryDim%2 || rotaryOffset<0 || rotaryOffset+rotaryDim>width)
    throw std::runtime_error("invalid half-split rotary region");
  auto resident=input;
  if(resident.external()) {
    resident.shape={tokens,heads*width};resident=join(resident,name+".input",true);
    resident.shape=input.shape;
  }
  const I half=rotaryDim/2;
  std::vector<float> cosines,sines;
  for(I t=0;t<tokens;++t)for(I d=0;d<half;++d) {
    const float angle=float(position+t)/std::pow(theta,float(2*d)/rotaryDim);
    const auto coefficient=[&](float value) {
      if(!bf16Coefficients)return value;
      uint32_t bits;std::memcpy(&bits,&value,4);
      bits=(bits+0x7fffu+((bits>>16)&1u))&0xffff0000u;
      std::memcpy(&value,&bits,4);return value;
    };
    cosines.push_back(coefficient(std::cos(angle)));
    sines.push_back(coefficient((inverse?-1.f:1.f)*std::sin(angle)));
  }
  auto cosine=deltaConstant({tokens,half},cosines),sine=deltaConstant({tokens,half},sines);
  const auto binary=[&](const std::string &label,const Tensor &a,const Tensor &b,
                        const std::string &kind,const std::string &dtype) {
    auto result=deltaAlu(label,a,b,kind,false,dtype,true,true);
    nodes.back().function->setAttr("ftlpu.vector_independent_ports",mlir::BoolAttr::get(&context,true));
    return result;
  };
  std::vector<Tensor> results;
  for(I head=0;head<heads;++head) {
    V order;for(I t=0;t<tokens;++t)for(I d=0;d<width;++d)order.push_back((t*heads+head)*width+d);
    auto row=view(resident,order,{tokens,width});
    auto low=sliceColumns(row,rotaryOffset,half),high=sliceColumns(row,rotaryOffset+half,half);
    const auto prefix=name+".head"+std::to_string(head);
    // The established fused projection-bias/RoPE contract rounds each
    // biased product to BF16 before the final sum. BF16*BF16 products are
    // exact in FP32, so adding the immutable bias product reproduces its FMA.
    const auto product=[&](const std::string &label,const Tensor &x,
                           const Tensor &table,const std::vector<float>& values,I offset) {
      auto p=binary(label,x,table,"multiply","f32");
      if(!bias)return p;
      if(!bias->external() || bias->dtype!="bf16" || bias->size()!=heads*width)
        throw std::runtime_error("fused planar rotary requires immutable BF16 bias");
      std::vector<float> products;
      for(I t=0;t<tokens;++t)for(I d=0;d<half;++d) {
        uint16_t bits;std::memcpy(&bits,bias->data.data()+2*(head*width+offset+d),2);
        uint32_t full=uint32_t(bits)<<16;float b;std::memcpy(&b,&full,4);
        products.push_back(b*values[t*half+d]);
      }
      return binary(label+".bias",p,deltaConstant({tokens,half},products),"add","bf16");
    };
    auto lc=product(prefix+".low_cos",low,cosine,cosines,rotaryOffset);
    auto hs=product(prefix+".high_sin",high,sine,sines,rotaryOffset+half);
    auto lo=binary(prefix+".low",lc,hs,"subtract","bf16");
    auto hc=product(prefix+".high_cos",high,cosine,cosines,rotaryOffset+half);
    auto ls=product(prefix+".low_sin",low,sine,sines,rotaryOffset);
    auto hi=binary(prefix+".high",hc,ls,"add","bf16");
    std::vector<Tensor> parts;
    if(rotaryOffset)parts.push_back(sliceColumns(row,0,rotaryOffset));
    parts.push_back(lo);parts.push_back(hi);
    if(rotaryOffset+rotaryDim<width)parts.push_back(sliceColumns(row,rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim));
    results.push_back(concat(parts,1));
  }
  auto result=concat(results,1);result.shape=input.shape;return result;
}

std::map<V,std::pair<Tensor,Tensor>> multiAxisRopeTables;

// Hold token/head rows in lanes and features in consecutive MEM words, so
// half-split partners can be addressed even when the split is inside a word.
Tensor lowerMultiAxisRotary(const std::string &name, Tensor x, const Tensor &positions,
                            I frequencies, float theta) {
  if (!positions.external())
    throw std::runtime_error("multi-axis RoPE requires immutable position coordinates");
  const auto shape=x.shape;
  const I heads=shape[1], width=shape[2], axes=positions.shape[1], half=axes*frequencies;
  const I word=target.memory().bytes_per_word, rows=shape[0]*heads;
  mlir::NamedAttrList policy(policies);
  policy.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  policies=policy.getDictionary(&context);
  std::vector<float> coord(positions.size()),inv(frequencies);
  std::memcpy(coord.data(),positions.data.data(),positions.data.size());
  if (llvm::any_of(coord,[](float p){return !std::isfinite(p);}))
    throw std::runtime_error("multi-axis RoPE position must be finite");
  for (I d=0;d<frequencies;++d) inv[d]=1.f/std::pow(theta,float(d)/frequencies);
  x.shape={rows,width};
  std::vector<Tensor> tiles;
  for (I start=0;start<rows;start+=word) {
    const I live=std::min(word,rows-start);
    const auto prefix=name+".row"+std::to_string(start);
    auto source=join(sliceRows(x,start,live),prefix+".rows",true);
    auto features=paddedWordTranspose(prefix+".features",source,false);
    if (features.dtype=="f32")
      features=mhcUnary(prefix+".norm_bf16",features,"multiply",1.f,"bf16");
    auto low=sliceRows(features,0,half), high=sliceRows(features,half,half);
    auto table=[&]() {
      Tensor t;t.constant=deltaConstantId++;t.dtype="bf16";t.shape={2*half,word};
      t.data.resize(t.size()*2);return t;
    };
    uint32_t thetaBits;std::memcpy(&thetaBits,&theta,sizeof(thetaBits));
    const V tableKey{positions.constant,positions.sourceOffset,shape[0],heads,axes,frequencies,thetaBits,start,live,word};
    const bool cacheable=positions.sourceContiguous && positions.sourceView.empty();
    Tensor cosine,sine;
    auto prev=multiAxisRopeTables.find(tableKey);
    if (cacheable && prev!=multiAxisRopeTables.end()) {
      std::tie(cosine,sine)=prev->second;
    } else {
      auto cosines=table(),sines=table();
      auto put=[](Tensor &t,I index,uint16_t value) {std::memcpy(t.data.data()+2*index,&value,2);};
      for (I f=0;f<half;++f) for (I lane=0;lane<word;++lane) {
        const I token=(start+std::min(lane,live-1))/heads;
        const float angle=coord[token*axes+f/frequencies]*inv[f%frequencies];
        const I i=f*word+lane, paired=i+half*word;
        const auto c=ftlpu::Bf16::from_float(std::cos(angle)).bits();
        const auto s=ftlpu::Bf16::from_float(std::sin(angle)).bits();
        put(cosines,i,c);put(cosines,paired,c);
        put(sines,i,s^0x8000u);put(sines,paired,s);
      }
      cosine=join(std::move(cosines),prefix+".cos",true);
      sine=join(std::move(sines),prefix+".sin",true);
      if (cacheable) multiAxisRopeTables.emplace(tableKey,std::make_pair(cosine,sine));
    }
    auto op=[&](const char *label,const Tensor &a,const Tensor &b,const char *kind) {
      return mhcAlu(prefix+label,a,b,kind,false,0.f,"bf16");
    };
    // The two halves have the same ALU program after folding the sign
    // into the constant sine. Both products still round to BF16 before add.
    auto direct=op(".cos_product",sliceRows(features,0,2*half),cosine,"multiply");
    auto crossed=op(".sin_product",concat({high,low}),sine,"multiply");
    std::vector<Tensor> chunks{op(".rotate",direct,crossed,"add")};
    if (width>2*half) chunks.push_back(sliceRows(features,2*half,width-2*half));
    auto packed=join(concat(chunks),prefix+".assembled",true);
    if (width<word && heads>1) {
      // Produce a complete BF16 reduction word at the existing exit transpose.
      // The logical result exposes D channels. A WS dot product can reuse
      // the zero-filled suffix without transposing this head twice more.
      auto words=paddedWordTranspose(prefix+".token_major",packed,true);
      tiles.push_back(sliceColumns(sliceRows(words,0,live),0,width));
    } else {
      tiles.push_back(transposeRectangle(prefix+".token_major",packed,0,width,0,live));
    }
  }
  auto result=concat(tiles);result.shape=shape;return result;
}

// Standalone adjacent-pair RoPE. Constants encode only positional mathematics;
// all input-dependent permutation and arithmetic execute on the common units.
Tensor lowerInterleavedRotary(const std::string &name, const Tensor &input,
    I rotaryDim, I rotaryOffset, float theta, bool inverse, I position,I positionStride=1,
    I originalLength=0,float factor=1.f,float betaFast=32.f,float betaSlow=1.f) {
  const I tokens=input.shape[0],heads=input.shape[1],width=input.shape[2];
  if(rotaryDim%32 || tokens<1 || positionStride<0 || originalLength<0 ||
     !std::isfinite(factor) || factor<=0 || !std::isfinite(betaFast) || betaFast<=0 ||
     !std::isfinite(betaSlow) || betaSlow<=0 || rotaryOffset<0 || rotaryOffset+rotaryDim>width)
    throw std::runtime_error("standalone interleaved RoPE requires aligned tokens/rotary dimension and a valid rotary region");
  // Split a ragged sequence before padding: only the last tile needs new
  // storage. Absolute positions and the producer's planar views survive.
  if(tokens>32 && (tokens%32 || (tokens>128 && !input.external()))) {
    std::vector<Tensor> tiles;
    for(I first=0;first<tokens;first+=32) {
      const I count=std::min<I>(32,tokens-first);
      auto result=lowerInterleavedRotary(name+".tokens"+std::to_string(first),sliceRows(input,first,count),
          rotaryDim,rotaryOffset,theta,inverse,position+first*positionStride,positionStride,originalLength,factor,betaFast,betaSlow);
      result.shape={count,heads*width};tiles.push_back(result);
    }
    auto result=concat(tiles);result.shape=input.shape;return result;
  }
  if(tokens%32) {
    // A sliced producer may already own a complete mirrored planar token
    // tile (for example a padded normalization result). Reuse its actual
    // capacity instead of copying the live rows into another padded tile.
    // Rotary is token-independent; extra rows are computed then discarded.
    // Do not infer ownership of neighbouring storage from shape alone.
    const I paddedTokens=(tokens+31)/32*32;
    if(!input.external() && !input.refs.empty()) {
      const auto ref=input.refs.front();
      if(ref.node>=0 && ref.node<I(nodes.size()) && ref.output>=0 &&
         ref.output<I(nodes[ref.node].outputs.size()) && ref.output<I(nodes[ref.node].out.size())) {
        const auto &source=nodes[ref.node].outputs[ref.output];
        const auto home=nodes[ref.node].out[ref.output];
        bool reusable=home && source.shape.size()==2 && source.shape[1]==heads*width &&
            source.dtype==input.dtype && ref.index>=0 && ref.index%(heads*width)==0 &&
            ref.index+paddedTokens*heads*width<=source.size() &&
            text(home,"kind")=="fp16_pair_planar" && text(home,"hemisphere")=="both" &&
            !home.get("storage_shape") && !field(home,"bank_tile_rows");
        for(I i=0;reusable && i<input.size();++i)
          reusable=input.refs[i].node==ref.node && input.refs[i].output==ref.output && input.refs[i].index==ref.index+i;
        if(reusable) {
          auto tile=view(source,range(paddedTokens*heads*width,ref.index),{paddedTokens,heads,width});
          auto result=lowerInterleavedRotary(name,tile,rotaryDim,rotaryOffset,theta,inverse,
              position,positionStride,originalLength,factor,betaFast,betaSlow);
          return sliceRows(result,0,tokens);
        }
      }
    }
    // Only rotary channels need the affine padded tile. Retain the untouched
    // prefix/suffix as producer views, especially for wide latent KV heads.
    if(rotaryDim<width) {
      V indices;
      for(I t=0;t<tokens;++t)for(I h=0;h<heads;++h)for(I d=0;d<rotaryDim;++d)
        indices.push_back((t*heads+h)*width+rotaryOffset+d);
      auto rotated=lowerInterleavedRotary(name+".rotary_channels",
          view(input,indices,{tokens,heads,rotaryDim}),rotaryDim,0,theta,inverse,
          position,positionStride,originalLength,factor,betaFast,betaSlow);
      std::vector<Tensor> columns;
      auto original=input;original.shape={tokens,heads*width};
      const auto appendUnrotated = [&](I first,I count) {
        auto part=sliceColumns(original,first,count);
        // concat references resident producer elements. An external input
        // slice has a DDR binding but has no producer element references yet.
        if(part.external())part=join(part,name+".input"+std::to_string(first),true);
        columns.push_back(std::move(part));
      };
      for(I h=0;h<heads;++h) {
        auto changed=rotated;changed.shape={tokens,heads*rotaryDim};
        if(rotaryOffset)appendUnrotated(h*width,rotaryOffset);
        columns.push_back(sliceColumns(changed,h*rotaryDim,rotaryDim));
        if(rotaryOffset+rotaryDim<width)
          appendUnrotated(h*width+rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim);
      }
      auto result=concat(columns,1);result.shape=input.shape;return result;
    }
    const I padded=(tokens+31)/32*32;V order;
    for(I t=0;t<padded;++t)for(I d=0;d<heads*width;++d)order.push_back(std::min(t,tokens-1)*heads*width+d);
    // The native rotary reader needs an affine token tile. Establish that
    // tile before repeating the ragged final row; do not hide a non-affine
    // repeated-row view inside a READ3D domain.
    auto tile=join(view(input,order,{padded,heads*width}),name+".padded_tokens",true);
    tile.shape={padded,heads,width};
    auto result=lowerInterleavedRotary(name,tile,
        rotaryDim,rotaryOffset,theta,inverse,position,positionStride,originalLength,factor,betaFast,betaSlow);
    return sliceRows(result,0,tokens);
  }
  auto resident=input;
  const auto wide=policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
  const auto frequency=[&](I pair) {
    const float base=1.f/std::pow(theta,float(2*pair)/rotaryDim);
    if(!originalLength)return base;
    const auto correction=[&](float rotations) {
      return rotaryDim*std::log(double(originalLength)/(rotations*2.*std::acos(-1.)))/(2.*std::log(double(theta)));
    };
    const float low=std::max(std::floor(correction(betaFast)),0.);
    const float high=std::min(std::ceil(correction(betaSlow)),double(rotaryDim-1));
    const float ramp=std::clamp((float(pair)-low)/std::max(high-low,1e-3f),0.f,1.f);
    return base/factor*ramp+base*(1.f-ramp);
  };
  const bool native=wide && wide.getValue() && input.dtype=="bf16" && rotaryDim>0 && rotaryDim<=256
      && rotaryDim%64==0 && rotaryOffset%32==0 && width%32==0;
  if(resident.external()) {resident.shape={tokens,heads*width};resident=join(resident,name+".input",native);resident.shape=input.shape;}
  if(native) {
    // Within each 32-feature tile, compute even outputs and then odd outputs.
    // Both halves read X in ascending pair order. Arrange the immutable
    // coefficients in that execution order; no input-dependent copy is needed.
    std::vector<float> coefficients;
    for(I block=0;block<rotaryDim;block+=32)for(I parity=0;parity<2;++parity)
    for(I pair=0;pair<16;++pair)for(I term=0;term<2;++term)for(I t=0;t<tokens;++t) {
      const float angle=originalLength?float(position+t*positionStride)*frequency(block/2+pair):
          float(position+t*positionStride)/std::pow(theta,float(block+2*pair)/rotaryDim);
      const bool cosine=term==parity;
      coefficients.push_back(cosine ? std::cos(angle)
          : (inverse?-1.f:1.f)*(parity?1.f:-1.f)*std::sin(angle));
    }
    auto table=join(deltaConstant({2*rotaryDim,tokens},coefficients),name+".paired_coefficients",true);
    std::vector<Tensor> perHead(heads);
    V headOrder=range(heads),owned[2];
    bool flashOwned=true;
    for(I h=0;h<heads;++h) {
      const auto ref=resident.refs.at(h*width+rotaryOffset);
      if(ref.node<0 || ref.output>=I(nodes[ref.node].out.size())) {flashOwned=false;break;}
      auto home=nodes[ref.node].out[ref.output];
      if(!home || !home.get("dense_attention_role") || text(home,"dense_attention_role")!="flash_context") {flashOwned=false;break;}
      const auto headMajor=home.getAs<mlir::BoolAttr>("query_head_major");
      if(!headMajor || !headMajor.getValue()) {flashOwned=false;break;}
      const I group=field(home,"query_heads_per_kv"),dim=field(home,"head_dim");
      if(group<=0 || dim!=width) {flashOwned=false;break;}
      const I producerHead=ref.index%nodes[ref.node].outputs[ref.output].shape[1]/dim;
      owned[(producerHead/group)%2].push_back(h);
    }
    if(flashOwned) {
      if(owned[0].size()!=owned[1].size())
        throw std::runtime_error("native Flash-to-RoPE requires balanced head ownership");
      // Pair existing East/West heads in each iMEM-sized batch. This changes
      // execution order only: the unrotated prefix remains a producer view.
      headOrder.clear();
      for(I i=0;i<I(owned[0].size());++i)for(I side=0;side<2;++side)headOrder.push_back(owned[side][i]);
    }
    // At most 512 single-word accumulator configurations per hemisphere
    // group leave room for the real iMEM reload/sync controls.
    const I headBatch=512/rotaryDim;
    for(I h0=0;h0<heads;h0+=headBatch) {
      const I count=std::min(headBatch,heads-h0);std::vector<Tensor> rows,tails;
      for(I slot=h0;slot<h0+count;++slot) {
        const I h=headOrder[slot];
        V ids;for(I t=0;t<tokens;++t)for(I d=0;d<width;++d)ids.push_back((t*heads+h)*width+d);
        rows.push_back(view(resident,ids,{tokens,width}));
        tails.push_back(sliceColumns(rows.back(),rotaryOffset,rotaryDim));
      }
      Node n;n.name=name+".paired_heads"+std::to_string(h0);n.planarRotaryDim=rotaryDim;
      auto rotaryInput=concat(tails,1);
      // SXM captures 32 request rows from a single planar source per channel
      // word. Decode contexts can come from separate attention groups. Gather
      // only the rotary coordinates when a word crosses producer allocations.
      bool splitRows=false;
      const I columns=rotaryInput.shape[1];
      for(I col=0;col<columns && !splitRows;col+=32) {
        const auto first=rotaryInput.refs[col];
        for(I row=1;row<tokens;++row) {
          const auto ref=rotaryInput.refs[row*columns+col];
          if(ref.node!=first.node || ref.output!=first.output) {splitRows=true;break;}
        }
      }
      if(splitRows)rotaryInput=join(std::move(rotaryInput),n.name+".row_gather",true);
      n.inputs={rotaryInput,table};
      for(I block=0;block<count*rotaryDim/32;++block)n.outputs.push_back(output(nodes.size(),block,{tokens,32},"bf16"));
      auto results=n.outputs;nodes.push_back(std::move(n));
      for(I h=0;h<count;++h) {
        std::vector<Tensor> parts;
        if(rotaryOffset)parts.push_back(sliceColumns(rows[h],0,rotaryOffset));
        for(I block=0;block<rotaryDim/32;++block)parts.push_back(results[h*rotaryDim/32+block]);
        if(rotaryOffset+rotaryDim<width)parts.push_back(sliceColumns(rows[h],rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim));
        perHead[headOrder[h0+h]]=concat(parts,1);
      }
    }
    auto result=concat(perHead,1);result.shape=input.shape;return result;
  }
  Tensor rotation;rotation.shape={1,rotaryDim,rotaryDim};rotation.dtype="bf16";
  rotation.constant=deltaConstantId++;rotation.data.resize(rotation.size()*2,0);
  for(I d=0;d<rotaryDim;d+=2) {
    uint16_t plus=0x3f80,minus=0xbf80;
    std::memcpy(rotation.data.data()+2*(d*rotaryDim+d+1),&plus,2);
    std::memcpy(rotation.data.data()+2*((d+1)*rotaryDim+d),&minus,2);
  }
  std::vector<float> cosines,sines;
  for(I t=0;t<tokens;++t)for(I d=0;d<rotaryDim;++d) {
    const float angle=originalLength?float(position+t*positionStride)*frequency(d/2):
        float(position+t*positionStride)/std::pow(theta,float(d/2*2)/rotaryDim);
    cosines.push_back(std::cos(angle));sines.push_back((inverse?-1.f:1.f)*std::sin(angle));
  }
  auto cosine=join(deltaConstant({tokens,rotaryDim},cosines),name+".cosine_table");
  auto sine=join(deltaConstant({tokens,rotaryDim},sines),name+".sine_table");
  const auto binary=[&](const std::string &label,const Tensor &a,const Tensor &b,
                        const std::string &kind,const std::string &dtype) {
    auto result=deltaAlu(label,a,b,kind,false,dtype,true,true);
    // Both operands arrive on the fixed VXM ports in the same cycle.
    // The common allocator must assign distinct MEM ICU queues to them.
    nodes.back().function->setAttr("ftlpu.vector_independent_ports",mlir::BoolAttr::get(&context,true));
    return result;
  };
  std::vector<Tensor> perHead;
  for(I h=0;h<heads;++h) {
    V ids;for(I t=0;t<tokens;++t)for(I d=0;d<width;++d)ids.push_back((t*heads+h)*width+d);
    auto row=view(resident,ids,{tokens,width});auto tail=sliceColumns(row,rotaryOffset,rotaryDim);
    auto lhs=tail;lhs.shape={1,tokens,rotaryDim};auto output=lhs;
    auto rotated=lowerActivationBatchMatmul(name+".head"+std::to_string(h)+".pair_rotation",lhs,rotation,output,false);
    rotated.shape=tail.shape;
    const auto a=binary(name+".cos"+std::to_string(h),tail,cosine,"multiply","f32");
    const auto b=binary(name+".sin"+std::to_string(h),rotated,sine,"multiply","f32");
    auto r=binary(name+".sum"+std::to_string(h),a,b,"add","bf16");
    std::vector<Tensor> parts;
    if(rotaryOffset)parts.push_back(sliceColumns(row,0,rotaryOffset));
    parts.push_back(r);
    if(rotaryOffset+rotaryDim<width)parts.push_back(sliceColumns(row,rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim));
    perHead.push_back(concat(parts,1));
    nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
  }
  auto result=concat(perHead,1);result.shape=input.shape;return result;
}
