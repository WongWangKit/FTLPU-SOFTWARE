Tensor transposeRectangle(const std::string &name, const Tensor &x,
                          I firstRow, I rows, I firstCol, I cols) {
  V order;
  order.reserve(rows*cols);
  for (I c=0; c<cols; ++c)
    for (I r=0; r<rows; ++r)
      order.push_back((firstRow+r)*x.shape[1]+firstCol+c);
  return join(view(x,order,{cols,rows}),name,true);
}

// Select the native vector policy only for a closed, single-use video
// egress. An arbitrary LayerNorm or a shared hidden input is insufficient.
bool videoEgress=false;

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
  if (videoEgress && (!residentMhc() || !x.external() || !gain.external() || !shift.external() ||
      x.dtype!="bf16" || gain.dtype!="f32" || shift.dtype!="f32" || outputType!="bf16" ||
      chunk!=word || gain.size()!=channels || shift.size()!=channels))
    throw std::runtime_error("invalid native video LayerNorm operands");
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
      Tensor b;
      if (x.dtype=="bf16" && x.external()) {
        auto source=join(sliceColumns(sliceRows(x,t,live),c,n),tile+".rows",true);
        // Repeat only inactive token lanes. Reduce exactly n feature rows.
        b=videoEgress ? planarGatherTranspose(tile,std::move(source),word,true)
                      : transposeRectangle(tile,source,0,live,0,n);
      } else b=transposeRectangle(tile,x,t,live,c,n);
      blocks.push_back(b);
      sums.push_back(planarAlu(prefix + ".sum" + std::to_string(c), b, b, "multiply", true, 1.f, "f32", true));
    }
    const auto mean = mhcSum(prefix + ".mean", sums, "add", {{"multiply", 1.f / float(channels)}});
    if (blocks.size()>size_t(word)) mhcDrain();
    for (I i = 0; i < I(blocks.size()); ++i) {
      const auto part = prefix + ".part" + std::to_string(i);
      auto delta = planarAlu(part + ".center", blocks[i], mean, "subtract");
      centered.push_back(delta);
      squares.push_back(planarProductSum(part + ".ss",delta,delta));
    }
    auto variance = mhcSum(prefix + ".var", squares, "add",
                           {{"multiply", 1.f / float(channels)}, {"add", eps}});
    // The LUT accepts FP16 and flushes subnormals. Scale by powers of four
    // before the lookup, select the best finite lower band, then refine in
    // FP32. This also covers a constant row whose variance is exactly zero.
    Tensor seed;
    for (const auto &band : ftlpu::compiler::rsqrtBands(eps)) {
      const auto label = prefix + ".band" + std::to_string(band.exponent);
      Tensor estimate;
      if (videoEgress) {
        // A native vector chain has four stages. Keep the same FP32
        // operations and LUT input scaling across command boundaries.
        auto clipped=planarImmediate(label+".min",variance,"max",band.minimum());
        auto scaled=planarImmediate(label+".scale",clipped,"multiply",band.scale());
        auto input=planarImmediate(label+".extra",scaled,"multiply",band.extraScale());
        auto seedValue=planarImmediate(label+".rsqrt",input,"rsqrt");
        estimate=planarImmediate(label,seedValue,"multiply",band.correction());
      } else {
        estimate = planarAlu(label, variance, variance, "max", true,
            band.minimum(), "f32", false, {{"multiply", band.scale()},
            {"multiply", band.extraScale()}, {"rsqrt", 0.f}, {"multiply", band.correction()}});
      }
      seed = seed.shape.empty() ? estimate : planarAlu(label + ".select", seed, estimate, "max");
    }
    auto scaled = planarAlu(prefix + ".var_seed", variance, seed, "multiply");
    auto correction = planarAlu(prefix + ".newton", scaled, seed, "multiply", false, 0.f, "f32", false,
                             {{"multiply", -.5f}, {"add", 1.5f}});
    auto factor = planarAlu(prefix + ".factor", seed, correction, "multiply");
    if (blocks.size()>size_t(word)) mhcDrain();
    for (I i = 0; i < I(blocks.size()); ++i) {
      const I c = i * chunk, n = blocks[i].shape[0];
      const auto part = prefix + ".part" + std::to_string(i);
      auto normalized = planarAlu(part + ".normalize", centered[i], factor, "multiply");
      if (videoEgress) {
        // Consume the FP32 transpose in the first affine operand's gather.
        // Complete the last physical word only AFTER the two reductions.
        // The FIFO repeats its final valid source row for the unused lanes.
        if (normalized.dtype!="f32" || normalized.shape!=V{n,word} ||
            n!=std::min(word,channels-c) || n<=0 || live<=0 || live>word)
          throw std::runtime_error("invalid video LayerNorm transpose rectangle");
        V order,coefficients;
        order.reserve(live*word);
        for (I lane=0;lane<word;++lane) coefficients.push_back(c+std::min(lane,n-1));
        for (I row=0;row<live;++row)
          for (I lane=0;lane<word;++lane) order.push_back(std::min(lane,n-1)*word+row);
        auto matrix=view(normalized,order,{live,word});
        auto affine=mhcScaleAdd(part+".affine",matrix,view(gain,coefficients,{1,word}),
                                view(shift,coefficients,{1,word}),outputType);
        columns.push_back(n==word ? affine : sliceColumns(affine,0,n));
        continue;
      }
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
  auto lutInput=lutScale==1.f ? total : planarImmediate(tile+".lut_input",total,"multiply",lutScale);
  auto seed=planarImmediate(tile+".reciprocal",lutInput,"reciprocal",0.f);
  if (lutScale!=1.f) seed=planarImmediate(tile+".lut_scale",seed,"multiply",lutScale);
  return pointwiseChain(tile+".inverse",seed,total,"multiply",false,0.f,"f32",false,
                        {{"multiply",-1.f},{"add",2.f},{"multiply",0.f,ChainRhs::Original}});
}

// Halve the nonpositive argument before the FP16 exp lookup, then square
// in FP32 to retain probabilities that would flush to zero at the LUT.
// A mirrored score word has two identical copies. Execute the two
// independent row ranges on opposite hemispheres. Only pointwise steps
// use the folded view. Reductions still visit keys in the original order.
bool pairedScorePage(const Tensor &x,const Tensor &coefficient) const {
  const I w=target.memory().bytes_per_word;
  return pairSoftmaxRows && x.dtype=="f32" && x.shape==V{w,w} &&
      coefficient.dtype=="f32" && coefficient.shape==V{1,w};
}
Tensor foldScoreRows(const Tensor &x) {
  const I h=x.shape[0]/2;
  return concat({sliceRows(x,0,h),sliceRows(x,h,h)},1);
}
Tensor unfoldScoreRows(const Tensor &x) {
  const I w=target.memory().bytes_per_word;
  return concat({sliceColumns(x,0,w),sliceColumns(x,w,w)});
}

Tensor softmaxExponential(const std::string &halfName,const std::string &expName,
                          const Tensor &scores,const Tensor &maximum) {
  if(pairedScorePage(scores,maximum)) {
    auto x=foldScoreRows(scores);
    auto high=concat({maximum,maximum},1);
    auto delta=planarAlu(halfName+".shift",x,high,"subtract");
    pairResidentColumns(nodes.back(),0,false);
    auto h=planarAlu(halfName,delta,delta,"multiply",true,.5f,"f32",false,{{"exp",0.f}});
    pairResidentColumns(nodes.back(),1,false);
    auto e=planarAlu(expName,h,h,"multiply");
    pairResidentColumns(nodes.back(),0,true);
    return unfoldScoreRows(e);
  }
  // Exp is wired to Q1. Materialize the FP32 difference, then run
  // Q0 scale and Q1 Exp in one native frame. Square without narrowing.
  auto shifted=planarAlu(halfName+".shift",scores,maximum,"subtract");
  auto half=planarAlu(halfName,shifted,shifted,"multiply",true,.5f,"f32",false,{{"exp",0.f}});
  return planarAlu(expName,half,half,"multiply");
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
    if (scale!=1.f) x=planarImmediate(tag+".scale",x,"multiply",scale);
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
    auto e=softmaxExponential(tag+".half",tag+".exp",x,high);
    exps.push_back(e);
    auto sum=planarAlu(tag+".sum",e,e,"multiply",true,1.f,"f32",true);
    sums.push_back(transposeRectangle(tag+".partial_sum",sum,0,1,0,x.shape[1]));
  }
  auto packedSums=join(concat(sums),name+".sums",true);
  auto total=planarAlu(name+".total",packedSums,packedSums,"multiply",true,1.f,"f32",true);
  auto inverse=softmaxInverse(name,total,keys);
  for (size_t i=0;i<exps.size();++i) {
    auto tag=name+".output"+std::to_string(i);
    auto e=exps[i];
    auto inv=broadcast(tag+".inverse",inverse,e.shape[1]);
    auto p=planarAlu(tag+".prob",e,inv,"multiply");
    auto native=transposeRectangle(tag+".rows",p,0,p.shape[0],0,p.shape[1]);
    native.shape={1,native.size()};
    outputs.push_back(native);
  }
  return concat(outputs,1);
}

// Keep the token-major score pages. Replay their transpose for the global
// max, global denominator and final probabilities so a ragged query tile
// does not hold a word of scratch for every key throughout the reduction.
// Materialize probabilities for either a logical FP32 result or a BF16
// PV operand. Score residency only changes how the exponential is supplied.
Tensor finishSoftmaxPage(const std::string &name,const Tensor &exponential,const Tensor &inverse,
                         I live,std::vector<Tensor> *probabilityWords) {
  // PV consumes BF16 probabilities rounded once after the FP32 product.
  if(probabilityWords && pairedScorePage(exponential,inverse)) {
    auto x=foldScoreRows(exponential);
    auto scale=concat({inverse,inverse},1);
    auto fp=planarAlu(name+".fp32",x,scale,"multiply");
    pairResidentColumns(nodes.back(),1,false);
    auto rounded=planarImmediate(name,fp,"multiply",1.f,"bf16");
    pairResidentColumns(nodes.back(),0,true);
    auto packed=paddedWordTranspose(name+".token_major",unfoldScoreRows(rounded),true);
    probabilityWords->push_back(packed);
    return sliceColumns(packed,0,exponential.shape[0]);
  }
  auto p=planarBinaryResult(name,exponential,inverse,"multiply",probabilityWords?"bf16":"f32");
  if (!probabilityWords) return deltaTranspose(sliceColumns(p,0,live));
  auto packed=paddedWordTranspose(name+".token_major",p,true);
  probabilityWords->push_back(packed);
  return sliceColumns(packed,0,p.shape[0]);
}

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
    return scale==1.f ? b : planarImmediate(tag+".scale",b,"multiply",scale);
  };
  Tensor maximum,total;
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".max"+std::to_string(i);
    auto m=flashTimeOp(tag,read(i,tag+".read"),"multiply","f32",nullptr,1.f,"max");
    maximum=i ? planarAlu(tag+".fold",maximum,m,"max") : m;
    mhcDrain();
  }
  auto exponential=[&](size_t i,const std::string &tag) {
    return softmaxExponential(tag+".half",tag+".exp",read(i,tag+".read"),maximum);
  };
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".sum"+std::to_string(i);
    auto e=exponential(i,tag);
    auto sum=planarAlu(tag+".reduce",e,e,"multiply",true,1.f,"f32",true);
    total=i ? planarAlu(tag+".fold",total,sum,"add") : sum;
    mhcDrain();
  }
  auto inv=softmaxInverse(tile,total,keys);
  for (size_t i=0; i<pages.size(); ++i) {
    auto tag=tile+".prob"+std::to_string(i);
    columns.push_back(finishSoftmaxPage(tag,exponential(i,tag),inv,live,probabilityWords));
  }
  return concat(columns,1);
}

// A Flash head has one global max and one denominator, independent of how
// many score panels can stay live. The caller supplies the same ordered
// key-major scores from resident buffers or by replaying a QK wave.
struct FlashHead {
  std::string label;
  std::vector<Tensor> maxima, sums, probabilities;
  Tensor maximum, scaled, inverse;
};
void packFlashPanel(FlashHead &head,const Tensor &e,const std::string &index) {
  const auto prob=head.label+".prob"+index;
  auto rounded=planarImmediate(prob,e,"multiply",1.f,"bf16");
  head.probabilities.push_back(paddedWordTranspose(prob+".token_major",rounded,true));
}
void consumeFlashPanel(FlashHead &head,const Tensor &score,I page,float scale,
                       bool single,bool normalize) {
  const auto index=std::to_string(page);
  const auto key=head.label+(normalize?".block"+index+".read":
                             ".k"+std::to_string(page*target.memory().bytes_per_word));
  const auto logits=single && normalize ? head.scaled :
      scale==1.f?score:planarImmediate(key+".scale",score,"multiply",scale);
  if (!normalize) {
    if (single) head.scaled=logits;
    head.maxima.push_back(flashTimeOp(key+".max",logits,"multiply","f32",nullptr,1.f,"max"));
    return;
  }
  const auto block=head.label+".block"+index;
  auto e=softmaxExponential(block+".half_exp",block+".exp",logits,head.maximum);
  head.sums.push_back(planarAlu(block+".sum",e,e,"multiply",true,1.f,"f32",true));
  if (single) head.scaled=e;
  else packFlashPanel(head,e,index);
}
void finishFlashPass(FlashHead &head,const float *sink,I keys,bool normalize) {
  const auto &tile=head.label;
  if (normalize) {
    auto total=mhcSum(tile+".sum",head.sums);
    head.inverse=softmaxInverse(tile,total,keys+(sink?1:0));
    if (head.maxima.size()==1) packFlashPanel(head,head.scaled,"0");
    return;
  }
  head.maximum=mhcSum(tile+".max",head.maxima,"max");
  if (sink) {
    head.maximum=planarImmediate(tile+".sink_max",head.maximum,"max",*sink);
    auto neg=planarImmediate(tile+".neg_max",head.maximum,"multiply",-1.f);
    auto shift=planarImmediate(tile+".sink_shift",neg,"add",*sink);
    auto half=planarAlu(tile+".sink_half",shift,shift,"multiply",true,.5f,"f32",false,{{"exp",0.f}});
    head.sums.push_back(planarAlu(tile+".sink_exp",half,half,"multiply"));
  }
}

Tensor lowerPlanarRowSoftmax(const std::string &name, const Tensor *scores, float scale,
                             std::vector<Tensor> *bf16ProbabilityWords=nullptr,
                             const std::vector<Tensor> *keyMajorTiles=nullptr,I panelKeys=0) {
  if((scores==nullptr)!=panelSoftmaxColumns)
    throw std::runtime_error("missing row scores or unexpected column policy");
  const I word=target.memory().bytes_per_word;
  const I queries=scores?scores->shape[0]:word, keys=scores?scores->shape[1]:panelKeys;
  const I chunk=std::min(word,target.memory().words_per_bank);
  const auto &mem=target.memory();
  const I hemisphereWords=mem.slices_per_hemisphere*mem.banks_per_slice*
                          std::min(mem.words_per_bank,mem.sram_depth_rows);
  const bool replayScores=keys*8>hemisphereWords;
  if(panelSoftmaxColumns && (!keyMajorTiles || !bf16ProbabilityWords || queries!=word ||
       keys<=word || chunk!=word || replayScores || I(keyMajorTiles->size())!=1+(keys-1)/word))
    throw std::runtime_error("invalid key-major softmax panel extent");
  if(columnFlash && (!keyMajorTiles || !bf16ProbabilityWords || queries!=word ||
                     keys!=word || chunk!=word || replayScores))
    throw std::runtime_error("NVX2 FlashAttention needs a single full key-major tile");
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
          result.push_back(packedLongSoftmaxRow(name+".row"+std::to_string(r),*scores,r,chunk,scale));
        continue;
      }
      result.push_back(streamedScoreSoftmax(tile,*scores,first,live,chunk,scale,bf16ProbabilityWords));
      continue;
    }
    if(columnFlash) {
      const auto mark=[&](Tensor value) {
        nodes.back().function->setAttr("ftlpu.column_rows",mlir::UnitAttr::get(&context));
        if(columnQK && streamValueProjection)
          nodes.back().function->setAttr("ftlpu.column_compact_issue",mlir::UnitAttr::get(&context));
        return value;
      };
      auto score=keyMajorTiles->at(0);
      if(scale!=1.f) score=mark(planarImmediate(tile+".scale",score,"multiply",scale));
      auto high=mark(flashTimeOp(tile+".max",score,"multiply","f32",nullptr,1.f,"max"));
      // Preserve the FP16 LUT's underflow behaviour and the exact FP32 square.
      auto exp=mark(pointwiseChain(tile+".exp",score,high,"subtract",false,0.f,"f32",false,
          {{"multiply",.5f},{"exp",0.f},{"multiply",0.f,ChainRhs::Current}}));
      auto total=mark(planarAlu(tile+".sum",exp,exp,"multiply",true,1.f,"f32",true));
      Tensor inv;
      if(columnQK && streamValueProjection) {
        // Single feedback-free column chain. Preserve both the raw sum
        // and the exact LUT seed through their last FP32 multiplies.
        inv=mark(pointwiseChain(tile+".inverse",total,total,"reciprocal",true,0.f,"f32",false,
            {{"multiply",0.f,ChainRhs::Original},{"multiply",-1.f},{"add",2.f},
             {"multiply",0.f,ChainRhs::Intermediate,0}}));
      } else {
        auto seed=mark(planarImmediate(tile+".reciprocal",total,"reciprocal",0.f));
        inv=mark(pointwiseChain(tile+".inverse",seed,total,"multiply",false,0.f,"f32",false,
            {{"multiply",-1.f},{"add",2.f},{"multiply",0.f,ChainRhs::Original}}));
      }
      auto p=mark(planarAlu(tile+".prob",exp,inv,"multiply",false,0.f,"bf16"));
      auto packed=paddedWordTranspose(tile+".token_major",p,true);
      bf16ProbabilityWords->push_back(packed);
      result.push_back(packed);
      continue;
    }
    auto panel=[&](Tensor t) {
      return panelSoftmaxColumns ? markColumnRows(std::move(t)) : std::move(t);
    };
    std::vector<Tensor> blocks, maxima, exponentials, sums, columns;
    auto readScores=[&](I k,const std::string &key) {
      auto b=keyMajorTiles ? keyMajorTiles->at(k/chunk)
                           : transposeRectangle(key,*scores,first,live,k,std::min(chunk,keys-k));
      if(panelSoftmaxColumns && (b.shape!=V{std::min(chunk,keys-k),word} || b.dtype!="f32"))
        throw std::runtime_error("invalid FP32 score panel");
      return scale==1.f?b:panel(planarImmediate(key+".scale",b,"multiply",scale));
    };
    for (I k=0; k<keys; k+=chunk) {
      auto key=tile+".k"+std::to_string(k);
      auto b=readScores(k,key);
      blocks.push_back(b);
      maxima.push_back(panel(flashTimeOp(key+".max",b,"multiply","f32",nullptr,1.f,"max")));
    }
    // The partials are already ordered FP32 reductions over disjoint
    // key ranges. Feed them to the same NVX2 feedback operator in key
    // order. The identities are -inf and +0. A partial sum consists
    // exclusively of squares and is already canonicalized. No max,
    // exponent, reciprocal or BF16 rounding boundary moves.
    auto fold=[&](const std::string &tag,const std::vector<Tensor> &parts,bool high) {
      if(!panelSoftmaxColumns || !panelFeedbackFold || parts.size()<=4 ||
         I(parts.size())>word || !llvm::all_of(parts,[&](const Tensor &t){
           return t.dtype=="f32" && t.shape==V{1,word};
         }))return mhcSum(tag,parts,high?"max":"add");
      auto rows=concat(parts);
      return panel(high ? flashTimeOp(tag,rows,"multiply","f32",nullptr,1.f,"max")
                        : planarAlu(tag,rows,rows,"multiply",true,1.f,"f32",true));
    };
    auto maximum=fold(tile+".max",maxima,true);
    for (I i=0;i*chunk<keys;++i) {
      const auto key=tile+".block"+std::to_string(i);
      auto e=panelSoftmaxColumns
          ? markColumnRows(pointwiseChain(key+".exp",blocks[i],maximum,"subtract",false,0.f,"f32",false,
                {{"multiply",.5f},{"exp",0.f},{"multiply",0.f,ChainRhs::Current}}))
          : softmaxExponential(key+".half_exp",key+".exp",blocks[i],maximum);
      sums.push_back(panel(planarAlu(key+".sum",e,e,"multiply",true,1.f,"f32",true)));
      exponentials.push_back(e);
    }
    auto total=fold(tile+".sum",sums,false);
    auto inv=softmaxInverse(tile,total,keys);
    for (I i=0; i<I(exponentials.size()); ++i) {
      const auto label=tile+".prob"+std::to_string(i);
      if(!panelSoftmaxColumns) {
        columns.push_back(finishSoftmaxPage(label,exponentials[i],inv,live,bf16ProbabilityWords));
        continue;
      }
      auto p=markColumnRows(planarAlu(label,exponentials[i],inv,"multiply",false,0.f,"bf16"));
      auto packed=paddedWordTranspose(label+".token_major",p,true);
      bf16ProbabilityWords->push_back(packed);
    }
    if(panelSoftmaxColumns)return {};
    result.push_back(concat(columns,1));
  }
  return concat(result);
}
