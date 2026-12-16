// Side-attention scoring reuses native BF16 matrix products. A lane holds
// one query token, rows enumerate compressed positions, and heads reduce in
// FP32 after the official BF16 dot/product boundaries.
Tensor lowerIndexerScores(const std::string &name,Tensor q,Tensor k,Tensor weights) {
  const I t=q.shape[0],heads=q.shape[1],d=q.shape[2],c=k.shape[0];
  if(t>32) {
    if(k.external())k=join(k,name+".key");
    std::vector<Tensor> blocks;
    for(I first=0;first<t;first+=32) {
      const I count=std::min<I>(32,t-first);
      auto queries=view(q,range(count*heads*d,first*heads*d),{count,heads,d});
      blocks.push_back(lowerIndexerScores(name+".q"+std::to_string(first),queries,k,
                                          sliceRows(weights,first,count)));
    }
    return concat(blocks);
  }
  // A repeated token is valid padding, but it breaks the wide SXM's
  // 32x32 transpose when folded into its lane map. Pad complete words
  // on the token axis first, then transpose the resident matrix once.
  if(t>1 && t<32 && !q.external()) {
    const I width=heads*d;
    V rows;
    for(I token=0;token<32;++token)for(I col=0;col<width;++col)
      rows.push_back(std::min(token,t-1)*width+col);
    q=join(view(q,rows,{32,width}),name+".query_token_pad");
    q.shape={32,heads,d};
  }
  if(q.external()) {q.shape={t,heads*d};q=join(q,name+".query");q.shape={t,heads,d};}
  if(k.external())k=join(k,name+".key");
  Tensor headWords;
  const bool transposeWeights=t<32 && !weights.external() && heads%32==0;
  if(transposeWeights) {
    V rows,order;
    for(I token=0;token<32;++token)for(I h=0;h<heads;++h)
      rows.push_back(std::min(token,t-1)*heads+h);
    auto tile=join(view(weights,rows,{32,heads}),name+".weight_token_pad");
    for(I h=0;h<heads;++h)for(I token=0;token<32;++token)
      order.push_back(token*heads+h);
    headWords=join(view(tile,order,{heads,32}),name+".weight_head_words");
  }
  std::vector<Tensor> terms;
  for(I h=0;h<heads;h+=2) {
    V ki,qi;
    for(I side=0;side<2;++side)for(I row=0;row<c;++row)for(I col=0;col<d;++col)ki.push_back(row*d+col);
    for(I side=0;side<2;++side)for(I col=0;col<d;++col)for(I token=0;token<32;++token)
      qi.push_back((std::min(token,q.shape[0]-1)*heads+h+side)*d+col);
    Tensor out;out.shape={2,c,32};out.dtype="bf16";
    auto dots=lowerActivationBatchMatmul(name+".qk.h"+std::to_string(h),
        view(k,ki,{2,c,d}),view(q,qi,{2,d,32}),out,false,nullptr,nullptr,true,true,true);
    for(I side=0;side<2;++side) {
      const auto prefix=name+".h"+std::to_string(h+side);V wi;
      for(I token=0;token<32;++token)wi.push_back(std::min(token,t-1)*heads+h+side);
      auto headWeight=transposeWeights ? sliceRows(headWords,h+side,1) : view(weights,wi,{1,32});
      auto coeff=planarImmediate(prefix+".weight",headWeight,"multiply",1.f/std::sqrt(float(d*heads)),"bf16");mhcDrain();
      auto dot=view(dots,range(c*32,side*c*32),{c,32});
      auto fp=dot;fp.dtype="f32";
      const auto str=[&](const Tensor &x){std::string s;llvm::raw_string_ostream os(s);type(&context,x).print(os);return s;};
      const auto dt=str(dot),ct=str(coeff),pt=str(fp);
      const auto source="module { func.func @weighted_relu(%x: "+dt+", %w: "+ct+") -> "+dt+
          " attributes {ftlpu.vector_bf16_spill=true,ftlpu.vector_independent_ports=true,ftlpu.tight_serial_schedule} { "
          "%r = ftlpu.kernel.vector_alu %x, %x {kind=\"max\",use_immediate=true,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32} : ("+dt+", "+dt+") -> "+dt+
          " %y = ftlpu.kernel.vector_alu %r, %w {kind=\"multiply\",use_immediate=false,immediate=0.0:f32,reduce=false,ftlpu.vector_require_fp32} : ("+dt+", "+ct+") -> "+dt+" return %y : "+dt+" } }";
      terms.push_back(add(prefix+".weighted_relu",source,{dot,coeff},{dot})[0]);mhcDrain();
    }
  }
  auto sum=planarImmediate(name+".sum0",terms[0],"multiply",1.f);mhcDrain();
  for(I h=1;h<heads;++h) {sum=planarAlu(name+".sum"+std::to_string(h),sum,terms[h],"add");mhcDrain();}
  sum=planarImmediate(name+".score_bf16",sum,"multiply",1.f,"bf16");mhcDrain();
  V order;for(I token=0;token<t;++token)for(I pos=0;pos<c;++pos)order.push_back(pos*32+token);
  return view(sum,order,{t,c});
}

// Clamp a positive difference to one in two power-of-two stages. This
// requires FP32 gradual underflow: even a gap of 2^-149 must survive
// subtraction and MAX before the first multiply rescales it to 2^-23.
Tensor indexerGreater(const std::string &name,const Tensor &a,const Tensor &b) {
  auto part=planarAlu(name+".coarse",a,b,"subtract",false,0.f,"f32",false,
      {{"max",0.f},{"multiply",0x1p126f},{"negate",0.f},{"max",-1.f},{"negate",0.f}});mhcDrain();
  auto mask=planarAlu(name+".fine",part,part,"multiply",true,0x1p126f,"f32",false,
      {{"negate",0.f},{"max",-1.f},{"negate",0.f}});mhcDrain();return mask;
}
// At the first overflow only one older block can be evicted. Keep the newest
// (possibly partial) block out of the tournament. Each lane carries one
// independent query throughout, so compare/exchange never needs a lane gather.
Tensor lowerCandidateBlockMask(const std::string &name,const Tensor &input,I width,I keep,I position) {
  const I tokens=input.shape[0],count=input.shape[1],blocks=1+(count-1)/width;
  const auto visible=[&](I token){return 1+(std::min(count,position+token+1)-1)/width;};
  if(visible(tokens-1)<=keep) {
    std::vector<float> mask;
    for(I t=0;t<tokens;++t)for(I b=0;b<blocks;++b)mask.push_back(b<visible(t)?1.f:0.f);
    return join(deltaConstant({tokens,blocks},mask),name+".causal");
  }
  if(visible(tokens-1)-keep!=1)
    throw std::runtime_error("candidate block mask lowering currently supports up to one evicted block per query");
  const auto token=[&](I lane){return std::min(lane,tokens-1);};
  Tensor maxima;
  for(I tap=0;tap<width;++tap) {
    V order;
    for(I block=0;block<keep;++block)for(I lane=0;lane<32;++lane)
      order.push_back(token(lane)*count+block*width+tap);
    auto values=join(view(input,order,{keep,32}),name+".tap"+std::to_string(tap));
    if(tap==0)maxima=values;
    else {maxima=planarAlu(name+".max"+std::to_string(tap),maxima,values,"max");mhcDrain();}
  }
  std::vector<float> numbers;
  for(I b=0;b<blocks;++b)numbers.insert(numbers.end(),32,float(b));
  auto allIds=join(deltaConstant({blocks,32},numbers),name+".block_ids");
  auto ids=sliceRows(allIds,0,keep);
  for(I size=keep;size>1;size=(size+1)/2) {
    const I pairs=(size+1)/2;const V shape{pairs,32};
    V left,right;
    for(I p=0;p<pairs;++p)for(I lane=0;lane<32;++lane) {
      left.push_back(2*p*32+lane);right.push_back(std::min(2*p+1,size-1)*32+lane);
    }
    const auto stage=name+".min"+std::to_string(size);
    auto a=view(maxima,left,shape),b=view(maxima,right,shape);
    auto ia=view(ids,left,shape),ib=view(ids,right,shape);
    auto chooseRight=indexerGreater(stage+".choose",a,b);
    auto delta=planarAlu(stage+".delta",ib,ia,"subtract");mhcDrain();
    auto shift=planarAlu(stage+".shift",delta,chooseRight,"multiply");mhcDrain();
    ids=planarAlu(stage+".id",ia,shift,"add");mhcDrain();
    if(pairs>1) {
      auto na=planarImmediate(stage+".negA",a,"negate",0.f);mhcDrain();
      auto nb=planarImmediate(stage+".negB",b,"negate",0.f);mhcDrain();
      maxima=planarAlu(stage+".value",na,nb,"max",false,0.f,"f32",false,{{"negate",0.f}});mhcDrain();
    }
  }
  std::vector<float> overflow,causal;
  V broadcast,result;
  for(I lane=0;lane<32;++lane)overflow.push_back(visible(token(lane))>keep?1.f:0.f);
  for(I b=0;b<blocks;++b)for(I lane=0;lane<32;++lane) {
    broadcast.push_back(lane);causal.push_back(b<visible(token(lane))?1.f:0.f);
  }
  // Give queries that still fit a sentinel loser of -1.
  auto idPlusOne=planarImmediate(name+".id_plus_one",ids,"add",1.f);mhcDrain();
  auto dropped=planarAlu(name+".dropped",idPlusOne,deltaConstant({1,32},overflow),
      "multiply",false,0.f,"f32",false,{{"add",-1.f}});mhcDrain();
  const V shape{blocks,32};
  auto diff=planarAlu(name+".difference",allIds,view(dropped,broadcast,shape),"subtract");mhcDrain();
  auto neg=planarImmediate(name+".negative",diff,"negate",0.f);mhcDrain();
  auto mask=planarAlu(name+".retained",diff,neg,"max",false,0.f,"f32",false,
      {{"negate",0.f},{"max",-1.f},{"negate",0.f}});mhcDrain();
  mask=planarAlu(name+".visible",mask,deltaConstant(shape,causal),"multiply");mhcDrain();
  for(I t=0;t<tokens;++t)for(I b=0;b<blocks;++b)result.push_back(b*32+t);
  return view(mask,result,{tokens,blocks});
}
// Reduce candidate rows independently in each query lane. Carry an odd row
// forward as a view so the tournament never needs a padding sentinel.
Tensor indexerMaxRows(const std::string &name,Tensor values) {
  for(I size=values.shape[0];size>1;size=values.shape[0]) {
    const I pairs=size/2;
    auto result=planarAlu(name+".max"+std::to_string(size),sliceRows(values,0,pairs),
                       sliceRows(values,pairs,pairs),"max");
    mhcDrain();
    values=size%2 ? concat({result,sliceRows(values,size-1,1)}) : result;
  }
  return values;
}

Tensor lowerPositionTopK(const std::string &name,const Tensor &input,I requested,I position,I ratio,I offset,
                         bool dmaBytes=false,I group=0) {
  const I tokens=input.shape[0],count=input.shape[1],keep=std::min(requested,count);
  if(tokens>32) {
    std::vector<Tensor> blocks;
    for(I first=0;first<tokens;first+=32) {
      const I rows=std::min<I>(32,tokens-first);
      blocks.push_back(lowerPositionTopK(name+".q"+std::to_string(first),sliceRows(input,first,rows),
                                        requested,position+first,ratio,offset,dmaBytes));
    }
    return concat(blocks);
  }
  // Each little-endian u32 occupies four byte lanes in the DDR output word.
  // Eight independent queries share the 32 lanes of one packed group.
  if(dmaBytes && group==0 && tokens>8) {
    std::vector<Tensor> groups;
    for(I first=0;first<tokens;first+=8)
      groups.push_back(lowerPositionTopK(name+".group"+std::to_string(first/8),input,
          requested,position,ratio,offset,true,first/8+1));
    return concat(groups);
  }
  const I first=dmaBytes && group>0 ? (group-1)*8 : 0;
  const auto query=[&](I lane){return std::min(first+(dmaBytes ? lane/4 : lane),tokens-1);};
  // Resident single-overflow selection uses one physical VXM word per
  // candidate. Duplicate the last query in padding lanes and omit them
  // from the logical result. Packed DMA keeps its fixed byte ABI.
  const I lanes=!dmaBytes && count==keep+1 && policies.get("ftlpu.vxm_output_each")
                    ? std::max<I>(32,target.memory().bytes_per_word) : 32;
  const auto finish=[&](const Tensor &rows) {
    if(dmaBytes) {
      // C<=1024. The low byte of (1.5*2^23 + round(x)) is round(x) mod 256.
      // For the second byte, center each 256-wide bucket before rounding.
      // Higher bytes are zero. All coefficients and valid IDs are exact FP32.
      std::vector<float> scales(32), biases(32);
      for(I lane=0;lane<32;++lane) {
        scales[lane]=lane%4==0 ? 1.f : lane%4==1 ? 1.f/256.f : 0.f;
        biases[lane]=lane%4==1 ? -127.5f/256.f : 0.f;
      }
      auto scaled=planarAlu(name+".byte_scale",rows,deltaConstant({1,32},scales),"multiply");mhcDrain();
      auto packed=planarAlu(name+".byte_encode",scaled,deltaConstant({1,32},biases),"add",false,0.f,"f32",false,
          {{"add",12582912.f}});mhcDrain();
      return packed;
    }
    V order;for(I t=0;t<tokens;++t)for(I c=0;c<keep;++c)order.push_back(c*lanes+t);
    return view(rows,order,{tokens,keep});
  };
  // With no score-dependent pruning, selection is exactly known from shape
  // and causality. This specialization is not counted as a nontrivial TopK test.
  if(std::min(count,(position+query(lanes-1)+1)/ratio)<=keep) {
    std::vector<float> indices;
    for(I c=0;c<keep;++c)for(I t=0;t<lanes;++t)
      indices.push_back(c<(position+query(t)+1)/ratio?float(c+offset):-1.f);
    return finish(join(deltaConstant({keep,lanes},indices),name+".all_visible"));
  }
  I n=1;while(n<count)n*=2;
  auto resident=input;
  if(resident.external()) {
    V order;for(I c=0;c<count;++c)for(I t=0;t<lanes;++t)order.push_back(query(t)*count+c);
    resident=join(view(input,order,{count,lanes}),name+".scores");
  } else {
    V order;for(I c=0;c<count;++c)for(I t=0;t<lanes;++t)order.push_back(query(t)*count+c);
    resident=view(input,order,{count,lanes});
  }
  if(resident.dtype!="f32") {resident=planarImmediate(name+".fp32",resident,"multiply",1.f);mhcDrain();}
  if(count==keep+1) {
    // Only overflowing queries use the loser; for these every row is visible.
    auto negated=planarImmediate(name+".neg_scores",resident,"negate",0.f);mhcDrain();
    auto maxNeg=indexerMaxRows(name+".minimum",negated);
    auto minimum=planarImmediate(name+".min_score",maxNeg,"negate",0.f);mhcDrain();
    auto above=indexerGreater(name+".above_min",resident,minimum);
    std::vector<float> ids,base;
    for(I i=0;i<count;++i)ids.insert(ids.end(),lanes,float(i));
    auto allIds=join(deltaConstant({count,lanes},ids),name+".positions");
    // A nonminimum gets a negative ID. A tied minimum with the largest
    // position is dropped, keeping the earlier positions at the cutoff.
    auto penalty=planarImmediate(name+".penalty",above,"multiply",float(count));mhcDrain();
    auto eligible=planarAlu(name+".min_ids",allIds,penalty,"subtract");mhcDrain();
    auto loser=indexerMaxRows(name+".last_min",eligible);
    auto slots=sliceRows(allIds,0,keep);
    // Clamp slot - loser + 1 to [0,1]: every slot at/after the loser skips it.
    auto skip=planarAlu(name+".skip",slots,loser,"subtract",false,0.f,"f32",false,
        {{"add",1.f},{"max",0.f},{"negate",0.f},{"max",-1.f},{"negate",0.f}});mhcDrain();
    if((position+query(0)+1)/ratio<=keep) {
      std::vector<float> overflow;
      for(I lane=0;lane<lanes;++lane)overflow.push_back((position+query(lane)+1)/ratio>keep ? 1.f : 0.f);
      skip=planarAlu(name+".overflow_only",skip,deltaConstant({1,lanes},overflow),"multiply");mhcDrain();
    }
    for(I i=0;i<keep;++i)for(I lane=0;lane<lanes;++lane)
      base.push_back(i<(position+query(lane)+1)/ratio ? float(i+offset) : -1.f);
    auto result=planarAlu(name+".compact",skip,deltaConstant({keep,lanes},base),"add");mhcDrain();
    return finish(result);
  }
  // Replace unreachable cells by a finite minimum before subtraction. This
  // avoids inf-inf at padded comparators, while preserving finite score order.
  std::vector<Tensor> scoreRows{resident};
  if(n>count)scoreRows.push_back(join(deltaConstant({n-count,32},std::vector<float>((n-count)*32,0.f)),name+".score_padding"));
  auto scores=concat(scoreRows);
  std::vector<float> validCells;
  for(I c=0;c<n;++c)for(I t=0;t<32;++t) {
    const bool valid=c<count && c<(position+query(t)+1)/ratio;
    validCells.push_back(valid?1.f:0.f);
  }
  auto causal=join(deltaConstant({n,32},validCells),name+".causal_mask");
  scores=planarAlu(name+".causal_live",scores,causal,"multiply");mhcDrain();
  auto absent=planarAlu(name+".causal_missing",causal,causal,"subtract",true,1.f,"f32",false,
      {{"multiply",std::numeric_limits<float>::max()}});mhcDrain();
  scores=planarAlu(name+".causal",scores,absent,"add");mhcDrain();
  std::vector<float> ids;for(I c=0;c<n;++c)for(I t=0;t<32;++t)ids.push_back(float(c));
  auto indices=join(deltaConstant({n,32},ids),name+".positions");
  const auto unary=[&](const std::string &label,const Tensor &a,const std::string &op,float imm=0.f) {
    auto r=planarImmediate(label,a,op,imm);mhcDrain();return r;
  };
  const auto binary=[&](const std::string &label,const Tensor &a,const Tensor &b,const std::string &op) {
    auto r=planarAlu(label,a,b,op);mhcDrain();return r;
  };
  // Static bitonic compare/exchange network. All moves preserve token lanes.
  const auto network=[&](Tensor values,Tensor order,I size,bool withScores) {
    for(I span=2;span<=size;span*=2)for(I gap=span/2;gap;gap/=2) {
      V left,right;std::vector<std::pair<I,I>> pairs;
      for(I i=0;i<size;++i)if((i^gap)>i) {
        pairs.emplace_back(i,i^gap);
        for(I t=0;t<32;++t) {left.push_back(i*32+t);right.push_back((i^gap)*32+t);}
      }
      const auto prefix=name+(withScores?".rank":".position")+std::to_string(span)+"_"+std::to_string(gap);
      const V shape{size/2,32};auto a=view(values,left,shape),b=view(values,right,shape);
      auto hi=binary(prefix+".max",a,b,"max");
      auto na=unary(prefix+".neg_a",a,"negate"),nb=unary(prefix+".neg_b",b,"negate");
      auto lo=planarAlu(prefix+".min",na,nb,"max",false,0.f,"f32",false,{{"negate",0.f}});mhcDrain();
      Tensor hiId,loId;
      if(withScores) {
        auto ia=view(order,left,shape),ib=view(order,right,shape);
        auto mask=indexerGreater(prefix+".greater",a,b);
        auto delta=binary(prefix+".index_delta",ia,ib,"subtract");
        auto shift=binary(prefix+".index_shift",delta,mask,"multiply");
        hiId=binary(prefix+".high_index",ib,shift,"add");
        auto total=binary(prefix+".index_total",ia,ib,"add");
        loId=binary(prefix+".low_index",total,hiId,"subtract");
      }
      Tensor next=values;next.refs.resize(size*32);Tensor nextId=order;if(withScores)nextId.refs.resize(size*32);
      for(I p=0;p<I(pairs.size());++p) {
        const auto [i,j]=pairs[p];
        const bool lowFirst=withScores?bool(i&span):!bool(i&span);
        for(I t=0;t<32;++t) {
          next.refs.set(i*32+t,(lowFirst?lo:hi).refs[p*32+t]);
          next.refs.set(j*32+t,(lowFirst?hi:lo).refs[p*32+t]);
          if(withScores) {
            nextId.refs.set(i*32+t,(lowFirst?loId:hiId).refs[p*32+t]);
            nextId.refs.set(j*32+t,(lowFirst?hiId:loId).refs[p*32+t]);
          }
        }
      }
      values=next;if(withScores)order=nextId;
    }
    return withScores?order:values;
  };
  indices=network(scores,indices,n,true);
  // Sort just the selected positions, padding non-power-of-two K with IDs
  // outside the real cache. Integer values <=2^24 are exact in FP32.
  I padded=1;while(padded<keep)padded*=2;
  std::vector<Tensor> rows{sliceRows(indices,0,keep)};
  if(padded>keep)rows.push_back(join(deltaConstant({padded-keep,32},std::vector<float>((padded-keep)*32,float(n))),name+".position_padding"));
  indices=network(concat(rows),{},padded,false);indices=sliceRows(indices,0,keep);
  std::vector<float> visible;for(I t=0;t<32;++t)visible.push_back(float(std::min(count,(position+query(t)+1)/ratio)));
  auto bound=join(deltaConstant({1,32},visible),name+".visible");
  // visible-index is integral: clamping its positive part directly is exact.
  auto valid=planarAlu(name+".reachable",indices,bound,"subtract",false,0.f,"f32",false,
      {{"negate",0.f},{"max",0.f},{"negate",0.f},{"max",-1.f},{"negate",0.f}});mhcDrain();
  auto shifted=unary(name+".offset",indices,"add",float(offset+1));
  auto result=planarAlu(name+".invalid_minus_one",shifted,valid,"multiply",false,0.f,"f32",false,{{"add",-1.f}});mhcDrain();
  return finish(result);
}
