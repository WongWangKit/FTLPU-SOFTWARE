Tensor transposeRectangle(const std::string &name, const Tensor &x,
                          I firstRow, I rows, I firstCol, I cols) {
  V order;
  order.reserve(rows*cols);
  for (I c=0; c<cols; ++c)
    for (I r=0; r<rows; ++r)
      order.push_back((firstRow+r)*x.shape[1]+firstCol+c);
  return join(view(x,order,{cols,rows}),name,true);
}

// One token per VXM lane. Reduce contiguous channel runs, then combine the
// partial sums across the full normalized axis. Center before squaring so
// nearly constant inputs retain their variance.
Tensor lowerLayerNorm(const std::string &name, const Tensor &x, const Tensor &gain,
                      const Tensor &shift, float eps, const std::string &outputType) {
  const I tokens = x.shape[0], channels = x.shape[1];
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide", mlir::BoolAttr::get(&context, true));
  policies = attrs.getDictionary(&context);
  const I word = target.memory().bytes_per_word;
  const I chunk = std::min<I>(word, target.memory().words_per_bank);
  std::vector<Tensor> rows;
  for (I t = 0; t < tokens; t += word) {
    const I live = std::min(word, tokens - t);
    const auto prefix = name + ".token" + std::to_string(t);
    std::vector<Tensor> blocks, sums, centered, squares, columns;
    for (I c = 0; c < channels; c += chunk) {
      const I n = std::min(chunk, channels - c);
      const auto tile=prefix+".input"+std::to_string(c);
      // BF16 block outputs enter the VXM through its native widening input.
      // Stage external hidden rows in token order before the on-chip transpose.
      auto b = x.dtype=="bf16" && x.external()
          ? transposeRectangle(tile,join(sliceColumns(sliceRows(x,t,live),c,n),tile+".rows",true),0,live,0,n)
          : transposeRectangle(tile,x,t,live,c,n);
      blocks.push_back(b);
      sums.push_back(mhcAlu(prefix + ".sum" + std::to_string(c), b, b, "multiply", true, 1.f, "f32", true));
    }
    const auto mean = mhcSum(prefix + ".mean", sums, "add", {{"multiply", 1.f / float(channels)}});
    if (blocks.size()>size_t(word)) mhcDrain();
    for (I i = 0; i < I(blocks.size()); ++i) {
      const auto part = prefix + ".part" + std::to_string(i);
      auto delta = mhcAlu(part + ".center", blocks[i], mean, "subtract");
      centered.push_back(delta);
      squares.push_back(mhcSquareSum(part + ".ss", delta));
    }
    auto variance = mhcSum(prefix + ".var", squares, "add",
                           {{"multiply", 1.f / float(channels)}, {"add", eps}});
    // The LUT accepts FP16 and flushes subnormals. Scale by powers of four
    // before the lookup, select the best finite lower band, then refine in
    // FP32. This also covers a constant row whose variance is exactly zero.
    Tensor seed;
    for (int e = -114;; e = std::min(136, e + 28)) {
      const auto band = prefix + ".band" + std::to_string(e);
      const int first = std::min(126, e);
      auto estimate = mhcAlu(band, variance, variance, "max", true,
          std::max(std::ldexp(1.f,-14-e),std::numeric_limits<float>::denorm_min()), "f32", false,
          {{"multiply", std::ldexp(1.f,first)}, {"multiply",std::ldexp(1.f,e-first)},
           {"rsqrt",0.f}, {"multiply",std::ldexp(1.f,e/2)}});
      seed = seed.shape.empty() ? estimate : mhcAlu(band + ".select", seed, estimate, "max");
      if (std::ldexp(1.,e) >= 0x1p-14 / double(eps) || e == 136) break;
    }
    auto scaled = mhcAlu(prefix + ".var_seed", variance, seed, "multiply");
    auto correction = mhcAlu(prefix + ".newton", scaled, seed, "multiply", false, 0.f, "f32", false,
                             {{"multiply", -.5f}, {"add", 1.5f}});
    auto factor = mhcAlu(prefix + ".factor", seed, correction, "multiply");
    if (blocks.size()>size_t(word)) mhcDrain();
    for (I i = 0; i < I(blocks.size()); ++i) {
      const I c = i * chunk, n = blocks[i].shape[0];
      const auto part = prefix + ".part" + std::to_string(i);
      auto normalized = mhcAlu(part + ".normalize", centered[i], factor, "multiply");
      auto matrix = transposeRectangle(part+".token_major",normalized,0,n,0,live);
      auto coefficients = range(n,c);
      auto gamma = view(gain, coefficients, {1,n});
      auto beta = view(shift, coefficients, {1,n});
      columns.push_back(mhcScaleAdd(part + ".affine", matrix, gamma, beta, outputType));
    }
    if (blocks.size()>size_t(word)) mhcDrain();
    rows.push_back(concat(columns, 1));
  }
  return concat(rows);
}

Tensor softmaxInverse(const std::string &tile,const Tensor &total,I keys) {
  // Subtract-max bounds the denominator by the number of keys. Scale before
  // the half-precision FTZ reciprocal lookup, then refine against the FP32 sum.
  float lutScale=1.f;
  while (double(keys)*lutScale>16384.) lutScale*=.5f;
  auto lutInput=lutScale==1.f ? total : mhcUnary(tile+".lut_input",total,"multiply",lutScale);
  auto seed=mhcUnary(tile+".reciprocal",lutInput,"reciprocal",0.f);
  if (lutScale!=1.f) seed=mhcUnary(tile+".lut_scale",seed,"multiply",lutScale);
  auto correction=mhcAlu(tile+".correction",total,seed,"multiply",false,0.f,"f32",false,
                         {{"multiply",-1.f},{"add",2.f}});
  return mhcAlu(tile+".inverse",seed,correction,"multiply");
}

// For a few query rows, assign a key block to each VXM lane. The time
// reduction traverses each block in order, then a FIFO transpose lines up
// the block partials for the second reduction. A ragged tail stays separate.
Tensor packedLongSoftmaxRow(const std::string &name,const Tensor &scores,I row,I word,float scale) {
  const I keys=scores.shape[1],whole=keys/word,tail=keys%word;
  std::vector<Tensor> groups,maxima,exps,sums,outputs;
  auto group=[&](I start,I count,I length) {
    auto tag=name+".g"+std::to_string(start);
    auto raw=join(view(scores,range(count*length,row*keys+start),{count,length}),tag+".rows",true);
    auto x=transposeRectangle(tag+".keys",raw,0,count,0,length);
    if (scale!=1.f) x=mhcUnary(tag+".scale",x,"multiply",scale);
    groups.push_back(x);
    auto m=flashTimeOp(tag+".max",x,"multiply","f32",nullptr,1.f,"max");
    maxima.push_back(transposeRectangle(tag+".partial_max",m,0,1,0,count));
  };
  if (whole) group(0,whole,word);
  if (tail) group(whole*word,1,tail);
  auto maximum=flashTimeOp(name+".max",join(concat(maxima),name+".maxima",true),
                           "multiply","f32",nullptr,1.f,"max");
  auto broadcast=[&](const std::string &tag,const Tensor &scalar,I count) {
    if (count==1) return scalar;
    auto rows=join(concat(std::vector<Tensor>(count,scalar)),tag+".repeat",true);
    return transposeRectangle(tag,rows,0,count,0,1);
  };
  for (size_t i=0;i<groups.size();++i) {
    auto tag=name+".group"+std::to_string(i);
    auto x=groups[i];
    auto high=broadcast(tag+".high",maximum,x.shape[1]);
    auto half=mhcAlu(tag+".half",x,high,"subtract",false,0.f,"f32",false,
                     {{"multiply",.5f},{"exp",0.f}});
    auto e=mhcAlu(tag+".exp",half,half,"multiply");
    exps.push_back(e);
    auto sum=mhcAlu(tag+".sum",e,e,"multiply",true,1.f,"f32",true);
    sums.push_back(transposeRectangle(tag+".partial_sum",sum,0,1,0,x.shape[1]));
  }
  auto packedSums=join(concat(sums),name+".sums",true);
  auto total=mhcAlu(name+".total",packedSums,packedSums,"multiply",true,1.f,"f32",true);
  auto inverse=softmaxInverse(name,total,keys);
  for (size_t i=0;i<exps.size();++i) {
    auto tag=name+".output"+std::to_string(i);
    auto e=exps[i];
    auto inv=broadcast(tag+".inverse",inverse,e.shape[1]);
    auto p=mhcAlu(tag+".prob",e,inv,"multiply");
    auto native=transposeRectangle(tag+".rows",p,0,p.shape[0],0,p.shape[1]);
    native.shape={1,native.size()};
    outputs.push_back(native);
  }
  return concat(outputs,1);
}

// Keep the token-major score pages. Replay their transpose for the global
// max, global denominator and final probabilities so a ragged query tile
// does not hold a word of scratch for every key throughout the reduction.
Tensor streamedScoreSoftmax(const std::string &tile,const Tensor &scores,I first,I live,I chunk,
                            float scale,std::vector<Tensor> *probabilityWords) {
  const I keys=scores.shape[1];
  std::vector<Tensor> pages,columns;
  for (I k=0; k<keys; k+=chunk) {
    const I count=std::min(chunk,keys-k);
    V indices;
    for (I r=first; r<first+live; ++r)
      for (I c=k; c<k+count; ++c) indices.push_back(r*keys+c);
    pages.push_back(join(view(scores,indices,{live,count}),tile+".page"+std::to_string(k),true));
  }
  auto read=[&](size_t i,const std::string &tag) {
    auto b=transposeRectangle(tag,pages[i],0,live,0,pages[i].shape[1]);
    return scale==1.f ? b : mhcUnary(tag+".scale",b,"multiply",scale);
  };
  Tensor maximum,total;
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".max"+std::to_string(i);
    auto m=flashTimeOp(tag,read(i,tag+".read"),"multiply","f32",nullptr,1.f,"max");
    maximum=i ? mhcAlu(tag+".fold",maximum,m,"max") : m;
    mhcDrain();
  }
  auto exponential=[&](size_t i,const std::string &tag) {
    auto half=mhcAlu(tag+".half",read(i,tag+".read"),maximum,"subtract",false,0.f,"f32",false,
                     {{"multiply",.5f},{"exp",0.f}});
    return mhcAlu(tag+".exp",half,half,"multiply");
  };
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".sum"+std::to_string(i);
    auto e=exponential(i,tag);
    auto sum=mhcAlu(tag+".reduce",e,e,"multiply",true,1.f,"f32",true);
    total=i ? mhcAlu(tag+".fold",total,sum,"add") : sum;
    mhcDrain();
  }
  auto inv=softmaxInverse(tile,total,keys);
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".prob"+std::to_string(i);
    auto p=mhcAlu(tag,exponential(i,tag),inv,"multiply",false,0.f,probabilityWords?"bf16":"f32");
    if (probabilityWords) {
      auto packed=paddedWordTranspose(tag+".token_major",p,true);
      probabilityWords->push_back(packed);
      columns.push_back(sliceColumns(packed,0,p.shape[0]));
    } else columns.push_back(transposeRectangle(tag+".token_major",p,0,p.shape[0],0,live));
  }
  return concat(columns,1);
}

Tensor lowerPlanarRowSoftmax(const std::string &name, const Tensor &scores, float scale,
                             std::vector<Tensor> *bf16ProbabilityWords=nullptr) {
  const I word=target.memory().bytes_per_word, queries=scores.shape[0], keys=scores.shape[1];
  const I chunk=std::min(word,target.memory().words_per_bank);
  const auto &mem=target.memory();
  const I hemisphereWords=mem.slices_per_hemisphere*mem.banks_per_slice*
                          std::min(mem.words_per_bank,mem.sram_depth_rows);
  const bool replayScores=keys*8>hemisphereWords;
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  if (replayScores && target.icu_memory().common_barrier_encoding_version==1 &&
      target.icu_memory().common_barrier_capacity>0)
    attrs.set("ftlpu.common_barrier_protocol",mlir::BoolAttr::get(&context,true));
  policies=attrs.getDictionary(&context);
  std::vector<Tensor> result;
  for (I first=0; first<queries; first+=word) {
    const I live=std::min(word,queries-first);
    const auto tile=name+".q"+std::to_string(first);
    if (replayScores) {
      const I keyBlocks=(keys+chunk-1)/chunk;
      if (!bf16ProbabilityWords && live<=word/keyBlocks) {
        for (I r=first;r<first+live;++r)
          result.push_back(packedLongSoftmaxRow(name+".row"+std::to_string(r),scores,r,chunk,scale));
        continue;
      }
      result.push_back(streamedScoreSoftmax(tile,scores,first,live,chunk,scale,bf16ProbabilityWords));
      continue;
    }
    std::vector<Tensor> blocks, maxima, exponentials, sums, columns;
    for (I k=0; k<keys; k+=chunk) {
      auto key=tile+".k"+std::to_string(k);
      auto b=transposeRectangle(key,scores,first,live,k,std::min(chunk,keys-k));
      if (scale!=1.f) b=mhcUnary(key+".scale",b,"multiply",scale);
      blocks.push_back(b);
      maxima.push_back(flashTimeOp(key+".max",b,"multiply","f32",nullptr,1.f,"max"));
    }
    auto maximum=mhcSum(tile+".max",maxima,"max");
    for (I i=0; i<I(blocks.size()); ++i) {
      const auto key=tile+".block"+std::to_string(i);
      // The existing exp LUT flushes FP16 subnormal results. Halving the
      // nonpositive argument and squaring in FP32 preserves small probabilities.
      auto half=mhcAlu(key+".half_exp",blocks[i],maximum,"subtract",false,0.f,"f32",false,
                       {{"multiply",.5f},{"exp",0.f}});
      auto e=mhcAlu(key+".exp",half,half,"multiply");
      exponentials.push_back(e);
      sums.push_back(mhcAlu(key+".sum",e,e,"multiply",true,1.f,"f32",true));
    }
    auto total=mhcSum(tile+".sum",sums);
    auto inv=softmaxInverse(tile,total,keys);
    for (I i=0; i<I(blocks.size()); ++i) {
      auto key=tile+".prob"+std::to_string(i);
      auto p=mhcAlu(key,exponentials[i],inv,"multiply",false,0.f,bf16ProbabilityWords?"bf16":"f32");
      if (bf16ProbabilityWords) {
        auto packed=paddedWordTranspose(key+".token_major",p,true);
        bf16ProbabilityWords->push_back(packed);
        columns.push_back(sliceColumns(packed,0,p.shape[0]));
      } else columns.push_back(transposeRectangle(key+".token_major",p,0,p.shape[0],0,live));
    }
    result.push_back(concat(columns,1));
  }
  return concat(result);
}
