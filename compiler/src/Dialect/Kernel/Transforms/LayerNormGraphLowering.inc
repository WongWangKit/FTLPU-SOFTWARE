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
      auto b = transposeRectangle(prefix+".input"+std::to_string(c),x,t,live,c,n);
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

Tensor lowerPlanarRowSoftmax(const std::string &name, const Tensor &scores, float scale,
                             std::vector<Tensor> *bf16ProbabilityWords=nullptr) {
  const I word=target.memory().bytes_per_word, queries=scores.shape[0], keys=scores.shape[1];
  const I chunk=std::min(word,target.memory().words_per_bank);
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  policies=attrs.getDictionary(&context);
  std::vector<Tensor> result;
  for (I first=0; first<queries; first+=word) {
    const I live=std::min(word,queries-first);
    const auto tile=name+".q"+std::to_string(first);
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
    auto seed=mhcUnary(tile+".reciprocal",total,"reciprocal",0.f);
    auto correction=mhcAlu(tile+".correction",total,seed,"multiply",false,0.f,"f32",false,
                           {{"multiply",-1.f},{"add",2.f}});
    auto inv=mhcAlu(tile+".inverse",seed,correction,"multiply");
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
