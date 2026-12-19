// Select an image-wide policy only for independent head norms ending
// in a shape-only view and multi-axis rotation. Projected branches must
// agree on the physical row width before the view flattens their heads.
bool residentHeadRotary=false;
I residentProjectionWidth=0;
bool canUseResidentHeadRotary(mlir::func::FuncOp fn) {
  const I word=target.memory().bytes_per_word;
  // Honour the same function-over-module port preference as region extraction.
  auto module=fn->getParentOfType<mlir::ModuleOp>();
  auto spill=fn->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
  if(!spill)spill=module->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_bf16_spill");
  auto legacy=module->getAttrOfType<mlir::BoolAttr>("ftlpu.norm_distributed16");
  if((spill && !spill.getValue()) || (legacy && legacy.getValue()))return false;
  if(!supportsPlanarRmsNorm() || word<=32 || word!=target.throughput().mxm_rows ||
     word>target.memory().words_per_bank || word>target.memory().sram_depth_rows ||
     word>1023)return false;
  I projected=0;
  std::set<mlir::Operation*> covered;
  for(auto norm:fn.getOps<fc::kernel::RmsNormOp>()) {
    if(!llvm::isa<mlir::BlockArgument>(norm.getWeight()) ||
       !norm.getInput().getType().getElementType().isBF16() ||
       !norm.getWeight().getType().getElementType().isF32() ||
       !norm.getResult().getType().getElementType().isF32() ||
       !norm.getResult().hasOneUse())return false;
    const auto shape=norm.getInput().getType().getShape();
    const float eps=norm.getEpsilon().convertToFloat();
    if(shape.size()!=2 || shape[0]<=0 || shape[1]<=0 || shape[1]>=word ||
       !std::isfinite(eps) || eps<=0.f)return false;
    auto view=llvm::dyn_cast<fc::kernel::ReshapeOp>(*norm.getResult().getUsers().begin());
    if(!view || !view->getResult(0).hasOneUse())return false;
    auto rope=llvm::dyn_cast<fc::kernel::MultiAxisRopeOp>(*view->getResult(0).getUsers().begin());
    if(!rope || rope.getInput()!=view->getResult(0) ||
       !llvm::isa<mlir::BlockArgument>(rope.getPositions()))return false;
    const auto dims=rope.getInput().getType().getShape();
    if(dims.size()!=3 || dims[2]!=shape[1])return false;
    covered.insert({norm.getOperation(),view.getOperation(),rope.getOperation()});
    if(llvm::isa<mlir::BlockArgument>(norm.getInput())) {
      if(dims[0]!=shape[0] || dims[1]!=1)return false;
      continue;
    }
    // Follow the only BF16 boundary back through the row view. The
    // immediate cast names its input twice, but must be its only user.
    auto rows=norm.getInput().getDefiningOp<fc::kernel::ReshapeOp>();
    if(!rows || !norm.getInput().hasOneUse() || dims[0]<=0 || dims[0]>word ||
       dims[1]<=1 || shape[0]%dims[1] || shape[0]/dims[1]!=dims[0])return false;
    auto cast=rows->getOperand(0).getDefiningOp<fc::kernel::VectorAluOp>();
    if(!cast || cast.getKind()!="cast" || !cast.getUseImmediate() || cast.getReduce() ||
       cast.getLhs()!=cast.getRhs() || !cast.getResult().hasOneUse() ||
       !cast.getResult().getType().getElementType().isBF16())return false;
    auto mm=cast.getLhs().getDefiningOp<fc::kernel::MatmulOp>();
    if(!mm || !mm->hasAttr("rhs_block_scales") ||
       !llvm::isa<mlir::BlockArgument>(mm.getLhs()) ||
       !llvm::isa<mlir::BlockArgument>(mm.getRhs()) ||
       !mm.getLhs().getType().getElementType().isBF16() ||
       !mm.getRhs().getType().getElementType().isInteger(8) ||
       !mm.getResult().getType().getElementType().isF32())return false;
    for(auto *user:mm.getResult().getUsers())if(user!=cast.getOperation())return false;
    const auto matrix=mm.getResult().getType().getShape();
    if(matrix.size()!=2 || matrix[0]!=dims[0] || matrix[1]<=0 ||
       matrix[1]%dims[2] || matrix[1]/dims[2]!=dims[1] ||
       (projected && projected!=matrix[1]))return false;
    projected=matrix[1];
    covered.insert({rows.getOperation(),cast.getOperation(),mm.getOperation()});
  }
  // Also admit one complete query/key word, with two independent
  // external head norms and an external V. The rotations may be public.
  bool joint=false;
  for(auto flash:fn.getOps<fc::kernel::FlashAttentionOp>()) {
    auto precision=flash->getAttrOfType<mlir::StringAttr>("operand_precision");
    const auto type=flash.getQuery().getType();
    if(joint || projected || !precision || precision.getValue()!="bf16_qkp" ||
       flash.getCausal() || flash.getQueryPosition()!=0 ||
       !llvm::isa<mlir::BlockArgument>(flash.getValue()) ||
       !type.getElementType().isBF16() || type.getRank()!=4 ||
       type.getDimSize(0)!=1 || type.getDimSize(1)!=word ||
       type.getDimSize(2)!=1 || type.getDimSize(3)<=0 || type.getDimSize(3)>=word ||
       flash.getKey().getType()!=type || flash.getValue().getType()!=type ||
       flash->getResult(0).getType()!=type)return false;
    auto rotaryView=[&](mlir::Value input) -> mlir::Operation* {
      auto batch=input.getDefiningOp<fc::kernel::ReshapeOp>();
      if(!batch || !input.hasOneUse())return nullptr;
      auto rope=batch->getOperand(0).getDefiningOp<fc::kernel::MultiAxisRopeOp>();
      if(!rope || !covered.count(rope.getOperation()) ||
         rope->getResult(0).getType()!=mlir::RankedTensorType::get(
             type.getShape().drop_front(),type.getElementType()))return nullptr;
      covered.insert(batch.getOperation());
      return rope.getOperation();
    };
    auto *q=rotaryView(flash.getQuery());
    auto *k=rotaryView(flash.getKey());
    if(!q || !k || q==k)return false;
    joint=true;
    covered.insert(flash.getOperation());
  }
  for(auto &op:fn.front())
    if(!llvm::isa<mlir::func::ReturnOp>(op) && !covered.count(&op))return false;
  residentProjectionWidth=projected;
  return !covered.empty();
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
  V indices;
  for(I d=0;d<hidden;++d)for(I lane=0;lane<word;++lane)indices.push_back(d);
  auto gamma=view(gain,indices,{hidden,word});
  // The existing packed square matcher requires a multiple of 32 lanes.
  const bool fuse=word%32==0 && !std::getenv("FTLPU_DISABLE_RESIDENT_SQUARE_SUM");
  auto sum=planarProductSum(label+".partial",v,v,fuse);
  auto mean=planarImmediate(prefix+".mean",sum,"multiply",1.f/hidden);
  auto variance=planarImmediate(prefix+".epsilon",mean,"add",epsilon);
  auto seed=planarImmediate(prefix+".seed",variance,"rsqrt");
  auto product=planarAlu(prefix+".var_seed",variance,seed,"multiply");
  auto correction=planarAlu(prefix+".newton",product,seed,"multiply",false,0.f,
                            "f32",false,{{"multiply",-.5f},{"add",1.5f}});
  auto factor=planarAlu(prefix+".factor",seed,correction,"multiply");
  auto weighted=planarAlu(label+".weighted",v,gamma,"multiply");
  auto scaled=planarAlu(label+".scaled",weighted,factor,"multiply");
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
    auto rows=sliceRows(x,r,tile);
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
    tiles.push_back(concat(blocks,1));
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
