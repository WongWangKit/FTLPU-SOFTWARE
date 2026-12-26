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
      return bf16Coefficients ? ftlpu::Bf16::from_float(value).to_float() : value;
    };
    cosines.push_back(coefficient(std::cos(angle)));
    sines.push_back(coefficient((inverse?-1.f:1.f)*std::sin(angle)));
  }
  auto cosine=deltaConstant({tokens,half},cosines),sine=deltaConstant({tokens,half},sines);
  const auto binary=[&](const std::string &label,const Tensor &a,const Tensor &b,
                        const std::string &kind,const std::string &dtype) {
    return planarAlu(label,a,b,kind,false,0.f,dtype);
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
        const float b=ftlpu::Bf16::from_bits(bits).to_float();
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
  // A reduction word per head is convenient for MXM, but its unused
  // lanes occupy SRAM until attention starts. Pack the heads once this
  // representation would span more rows than a physical MEM bank.
  const auto &mem=target.memory();
  const I bankRows=std::min(mem.words_per_bank,mem.sram_depth_rows);
  // Budget the live Q/K planes and their packed staging rows after the MEM
  // weight pages have been reserved. Leave the other half for V and scores.
  const auto paging=fc::target::GraphWeightPaging::resolve(target,policies);
  const I freeRows=(mem.slices_per_hemisphere*bankRows-
                    (paging.overlap ? paging.slice_count*paging.rows : 0))*mem.banks_per_slice;
  const I packedRows=shape[0]*((heads*width+word-1)/word);
  const bool residentTile=mxmBufferOverlap && shape[0]==word &&
      2*(2*rows+packedRows)<=freeRows/2;
  const bool compact=width<word && heads>1 && rows>bankRows && !residentTile;
  mlir::NamedAttrList policy(policies);
  policy.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  policies=policy.getDictionary(&context);
  std::vector<float> coord(positions.size()),inv(frequencies);
  std::memcpy(coord.data(),positions.data.data(),positions.data.size());
  if (llvm::any_of(coord,[](float p){return !std::isfinite(p);}))
    throw std::runtime_error("multi-axis RoPE position must be finite");
  for (I d=0;d<frequencies;++d) inv[d]=1.f/std::pow(theta,float(d)/frequencies);
  x.shape={rows,width};
  auto groups = (heads>1 || residentHeadRotary) && width<word ? planFeatureRowGroups(x,word)
                                       : std::vector<FeatureRowGroup>{};
  if (compact && !groups.empty()) {
    // Compact output is emitted by token tile then head. Its coefficient
    // lanes and exit FIFO must see exactly that ordering.
    std::sort(groups.begin(),groups.end(),[](const auto &a,const auto &b) {
      return a.logicalRows.front()<b.logicalRows.front();
    });
    bool matches=I(groups.size())==((shape[0]+word-1)/word)*heads;
    for (I i=0;matches && i<I(groups.size());++i) {
      const I first=(i/heads)*word,head=i%heads;
      const auto &lanes=groups[i].logicalRows;
      matches=I(lanes.size())==std::min(word,shape[0]-first);
      for (I lane=0;matches && lane<I(lanes.size());++lane)
        matches=lanes[lane]==(first+lane)*heads+head;
    }
    if (!matches) groups.clear();
  }
  // Row-major head tiles can also be captured directly by the input FIFO.
  // Feed the physical zero-padded reduction words to the following QK
  // products directly. Keep grouped compact exits for standalone results.
  const bool directHeads=compact && columnFlash && columnQK && streamValueProjection &&
                         shape[0]==word && !groups.empty();
  bool headTiles=groups.empty() && !compact && !x.external() && heads>1 &&
                 shape[0]%word==0 && width<=word;
  for (I t=0;headTiles && t<shape[0];++t) for (I h=0;headTiles && h<heads;++h) {
    const auto base=x.refs[((t-t%word)*heads+h)*width];
    for (I d=0;d<width;++d) {
      const auto ref=x.refs[(t*heads+h)*width+d];
      if (ref.node!=base.node || ref.output!=base.output ||
          ref.index!=base.index+(t%word)*word+d) {headTiles=false;break;}
    }
  }
  if (headTiles) x=transposeRowGroups(x,word,heads);
  if (!groups.empty())
    strategySelections.push_back(J{{"node",name},{"selected","feature_word_view"},
        {"logical_rows",rows},{"features",width},{"word_lanes",word},
        {"source_tiles",I(groups.size())}});
  std::vector<Tensor> ordered(groups.empty() || (compact && !directHeads) ? 0 : rows);
  std::vector<Tensor> tiles,headFeatures;
  const I count=!groups.empty()?I(groups.size()):compact?((shape[0]+word-1)/word)*heads:(rows+word-1)/word;
  for (I i=0;i<count;++i) {
    const I start=i*word, firstToken=(i/heads)*word;
    const I live=!groups.empty()?I(groups[i].logicalRows.size()):
                 compact?std::min(word,shape[0]-firstToken):std::min(word,rows-start);
    const auto prefix=compact ? name+".t"+std::to_string(firstToken)+".h"+std::to_string(i%heads)
                              : name+".row"+std::to_string(start);
    Tensor page;
    if (compact && groups.empty()) {
      V indices;
      indices.reserve(live*width);
      for (I t=firstToken;t<firstToken+live;++t) {
        const I first=(t*heads+i%heads)*width;
        for (I d=0;d<width;++d) indices.push_back(first+d);
      }
      page=view(x,indices,{live,width});
    } else if (groups.empty()) page=sliceRows(x,start,live);
    auto features=!groups.empty()?groups[i].features
        : paddedWordTranspose(prefix+".features",join(std::move(page),prefix+".rows",true),false);
    if (features.dtype=="f32")
      features=planarImmediate(prefix+".norm_bf16",features,"multiply",1.f,"bf16");
    auto low=sliceRows(features,0,half), high=sliceRows(features,half,half);
    auto table=[&]() {
      Tensor t;t.constant=deltaConstantId++;t.dtype="bf16";t.shape={2*half,word};
      t.data.resize(t.size()*2);return t;
    };
    uint32_t thetaBits;std::memcpy(&thetaBits,&theta,sizeof(thetaBits));
    const I tokenBase=compact ? firstToken : headTiles ? start/(heads*word)*word : start;
    V tableKey{positions.constant,positions.sourceOffset,shape[0],heads,axes,frequencies,thetaBits,
                     groups.empty()?tokenBase:0,live,word,I(compact || headTiles)};
    if (!groups.empty()) {
      for (I row:groups[i].logicalRows) tableKey.push_back(row/heads);
    }
    const bool cacheable=positions.sourceContiguous && positions.sourceView.empty();
    Tensor cosine,sine;
    auto prev=multiAxisRopeTables.find(tableKey);
    if (cacheable && prev!=multiAxisRopeTables.end()) {
      std::tie(cosine,sine)=prev->second;
    } else {
      auto cosines=table(),sines=table();
      auto put=[](Tensor &t,I index,uint16_t value) {std::memcpy(t.data.data()+2*index,&value,2);};
      for (I f=0;f<half;++f) for (I lane=0;lane<word;++lane) {
        const I token=!groups.empty()?groups[i].logicalRows[std::min(lane,live-1)]/heads:
                      compact || headTiles ? tokenBase+std::min(lane,live-1)
                                          : (start+std::min(lane,live-1))/heads;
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
    const auto boundaryRne=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
    auto op=[&](const char *label,const Tensor &a,const Tensor &b,const char *kind) {
      if(columnQK)
        return markColumnRows(planarAlu(prefix+label,a,b,kind,false,0.f,"bf16"));
      // Native binary spills keep the high FP32 half. For explicit RNE,
      // convert at each existing BF16 boundary, including both products.
      if (boundaryRne && boundaryRne.getValue()) {
        auto full=planarAlu(prefix+label+".fp32",a,b,kind);
        return planarImmediate(prefix+label,full,"multiply",1.f,"bf16");
      }
      return planarAlu(prefix+label,a,b,kind,false,0.f,"bf16");
    };
    // The two halves have the same ALU program after folding the sign
    // into the constant sine. Both products still round to BF16 before add.
    std::vector<Tensor> chunks;
    if(columnQK && fuseColumnProducts) {
      chunks.push_back(columnProducts(prefix+".rotate",
          {sliceRows(features,0,2*half),cosine,concat({high,low}),sine}));
    } else {
      auto direct=op(".cos_product",sliceRows(features,0,2*half),cosine,"multiply");
      auto crossed=op(".sin_product",concat({high,low}),sine,"multiply");
      chunks.push_back(op(".rotate",direct,crossed,"add"));
    }
    // Once the last rotary ALU commits its word, the live result is in MEM.
    if (i+1==count && nodes.back().module && !streamValueProjection)
      nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
    if (width>2*half) chunks.push_back(sliceRows(features,2*half,width-2*half));
    auto packed=concat(chunks);
    if (compact && !directHeads) {
      // Each physical row is one feature across token lanes. Select whole
      // feature rows, including heads split at a word boundary, before the
      // FIFO writes the compact token-major rows needed by later kernels.
      headFeatures.push_back(std::move(packed));
      if (i%heads==heads-1) {
        const auto all=concat(headFeatures);
        std::vector<Tensor> columns;
        for (I c=0;c<heads*width;c+=word) {
          const I n=std::min(word,heads*width-c);
          auto part=sliceRows(all,c,n);
          if (live<word) part=sliceColumns(part,0,live);
          columns.push_back(planarGatherTranspose(name+".t"+std::to_string(firstToken)+
              ".columns"+std::to_string(c),std::move(part),n,true));
        }
        tiles.push_back(concat(columns,1));
        headFeatures.clear();
      }
    } else if (width<word && (heads>1 || residentHeadRotary)) {
      // Produce a complete BF16 reduction word at the existing exit transpose.
      // The logical result exposes D channels. A WS dot product can reuse
      // the zero-filled suffix without transposing this head twice more.
      auto words=paddedWordTranspose(prefix+".token_major",packed,true);
      auto logical=sliceColumns(sliceRows(words,0,live),0,width);
      if (groups.empty()) tiles.push_back(logical);
      else for (I lane=0;lane<live;++lane)
        ordered[groups[i].logicalRows[lane]]=sliceRows(logical,lane,1);
    } else {
      auto resident=join(std::move(packed),prefix+".assembled",true);
      tiles.push_back(transposeRectangle(prefix+".token_major",resident,0,width,0,live));
    }
  }
  auto result=groups.empty() || (compact && !directHeads) ?concat(tiles):concat(ordered);
  if (headTiles) result=transposeRowGroups(result,heads,word);
  result.shape=shape;return result;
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
  auto each=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
  auto rne=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
  if(native && each && each.getValue() && rne && rne.getValue() &&
     target.memory().bytes_per_word==32 && target.throughput().mxm_rows==32) {
    // x[d] cos + x[d xor 1] signed_sin. Decode shares the same phase
    // across rows. Prefill binds the coefficient for each token lane.
    // Consecutive lane pairs become complete MEM words after the transpose.
    // A view exchanges adjacent words, without an ALU lane shuffle.
    // For equal positions the row and head axes commute with RoPE.
    // On partitioned drains put 32 consecutive heads of one request in
    // each capture, keeping the entire FIFO frame on its producer side.
    // The involution below only reindexes SSA references, including the
    // unrotated channels. No tensor transpose is emitted for this view.
    const bool localHeads=positionStride==0 && heads%32==0 && !resident.refs.empty() &&
        llvm::all_of(resident.refs.producers(),[&](Key key) {
          if (key.first<0 || !nodes[key.first].module) return false;
          const auto attr=nodes[key.first].function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
          return attr && attr.getValue();
        });
    auto swapRows=[&](const Tensor &v) {
      V order;
      order.reserve(v.size());
      for (I t=0;t<tokens;++t) for (I h=0;h<heads;++h) {
        const I src=((t/32*32+h%32)*heads+h/32*32+t%32)*width;
        for (I c=0;c<width;++c)order.push_back(src+c);
      }
      return view(v,order,input.shape);
    };
    if (localHeads)resident=swapRows(resident);
    std::vector<Tensor> batches;
    resident.shape={tokens,heads*width};
    for(I t=0;t<tokens;t+=32) {
      const auto label=name+".t"+std::to_string(t);
      auto row=sliceRows(resident,t,32);
      std::vector<Tensor> pieces;
      for(I first=0;first<heads;first+=1023/rotaryDim) {
        const I count=std::min<I>(heads-first,1023/rotaryDim);
        const auto prefix=label+".h"+std::to_string(first);
        std::vector<Tensor> tiles;
        for(I h=first;h<first+count;++h)
          for(I d=0;d<rotaryDim;d+=32)
            tiles.push_back(planarGatherTranspose(prefix+".x"+std::to_string(tiles.size()),
                sliceColumns(row,h*width+rotaryOffset+d,32),32,true));
        auto x=concat(tiles);
        V order;
        std::vector<float> c,s;
        for(I d=0;d<count*rotaryDim;++d) {
          const float freq=frequency((d%rotaryDim)/2);
          for(I lane=0;lane<32;++lane) {
            const float angle=float(position+(t+lane)*positionStride)*freq;
            order.push_back((d^1)*32+lane);
            c.push_back(std::cos(angle));
            s.push_back(((d%2?1.f:-1.f)*(inverse?-1.f:1.f))*std::sin(angle));
          }
        }
        auto cos=deltaConstant(x.shape,c),sin=deltaConstant(x.shape,s);
        auto peer=view(x,order,x.shape);
        auto a=flashTimeOp(prefix+".cos",x,"multiply","f32",&cos);
        auto b=flashTimeOp(prefix+".sin",peer,"multiply","f32",&sin);
        auto both=flashTimeOp(prefix+".add",a,"add","f32",&b);
        auto rotated=flashTimeOp(prefix+".rne",both,"multiply","bf16",nullptr,1.f);
        for(I h=first;h<first+count;++h) {
          if(rotaryOffset) pieces.push_back(sliceColumns(row,h*width,rotaryOffset));
          for(I d=0;d<rotaryDim;d+=32) {
            const I offset=(h-first)*rotaryDim+d;
            pieces.push_back(planarGatherTranspose(prefix+".y"+std::to_string(offset),
                sliceRows(rotated,offset,32),32,true));
          }
          if(rotaryOffset+rotaryDim<width)
            pieces.push_back(sliceColumns(row,h*width+rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim));
        }
      }
      batches.push_back(concat(pieces,1));
    }
    auto result=concat(batches);
    result.shape=input.shape;
    if (localHeads)return swapRows(result);
    return result;
  }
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
  std::vector<Tensor> perHead;
  for(I h=0;h<heads;++h) {
    V ids;for(I t=0;t<tokens;++t)for(I d=0;d<width;++d)ids.push_back((t*heads+h)*width+d);
    auto row=view(resident,ids,{tokens,width});auto tail=sliceColumns(row,rotaryOffset,rotaryDim);
    auto lhs=tail;lhs.shape={1,tokens,rotaryDim};auto output=lhs;
    auto rotated=lowerActivationBatchMatmul(name+".head"+std::to_string(h)+".pair_rotation",lhs,rotation,output,false);
    rotated.shape=tail.shape;
    const auto a=planarAlu(name+".cos"+std::to_string(h),tail,cosine,"multiply",false,0.f,"f32");
    const auto b=planarAlu(name+".sin"+std::to_string(h),rotated,sine,"multiply",false,0.f,"f32");
    auto r=planarAlu(name+".sum"+std::to_string(h),a,b,"add",false,0.f,"bf16");
    std::vector<Tensor> parts;
    if(rotaryOffset)parts.push_back(sliceColumns(row,0,rotaryOffset));
    parts.push_back(r);
    if(rotaryOffset+rotaryDim<width)parts.push_back(sliceColumns(row,rotaryOffset+rotaryDim,width-rotaryOffset-rotaryDim));
    perHead.push_back(concat(parts,1));
    nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
  }
  auto result=concat(perHead,1);result.shape=input.shape;return result;
}
