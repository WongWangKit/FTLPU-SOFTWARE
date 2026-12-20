// Transpose word-sized rectangles with the target FIFO, including ragged edges.
Tensor videoTranspose(const std::string &name, const Tensor &x) {
  const I word=target.memory().bytes_per_word;
  std::vector<Tensor> rows;
  for (I c=0;c<x.shape[1];c+=word) {
    std::vector<Tensor> cols;
    for (I r=0;r<x.shape[0];r+=word)
      cols.push_back(transposeRectangle(name+".r"+std::to_string(r)+".c"+std::to_string(c),
          x,r,std::min(word,x.shape[0]-r),c,std::min(word,x.shape[1]-c)));
    rows.push_back(concat(cols,1));
  }
  return concat(rows);
}

void useVideoFifo() {
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  policies=attrs.getDictionary(&context);
}

// Evaluate the blocked FIFO schedule against a lower bound for the scalar
// schedule (one open per input word and one capture per output word).
std::optional<Tensor> batchedChannelFirstUnpack(const std::string &name,const Tensor &x,
    const Tensor &out,llvm::ArrayRef<int64_t> grid,llvm::ArrayRef<int64_t> patch) {
  const I word=target.memory().bytes_per_word,span=patch[2],cols=x.shape[1];
  const I rasterWidth=out.shape[3],rasterHeight=out.shape[2],pixels=out.size()/out.shape[0];
  using Source=std::pair<I,I>; // token, feature word offset
  const I denseWords=(out.size()+word-1)/word;
  I bestTransactions=x.shape[0]*((cols+word-1)/word)+denseWords;
  std::vector<std::vector<Source>> bestSources;
  std::map<V,V> bestPatterns;
  const auto consider=[&](I width) {
    const I count=(out.size()+width-1)/width;
    std::vector<std::vector<Source>> sources(count);
    std::map<V,V> patterns;
    for (I i=0;i<count;++i) {
      V lanes;
      for (I j=i*width;j<std::min(out.size(),(i+1)*width);j+=span) {
        const I w=j%rasterWidth, h=j/rasterWidth%rasterHeight;
        const I f=j/(rasterWidth*rasterHeight)%out.shape[1];
        const I token=(f/patch[0]*grid[1]+h/patch[1])*grid[2]+w/span;
        const I feature=((j/pixels*patch[0]+f%patch[0])*patch[1]+h%patch[1])*span;
        lanes.push_back(feature%word);
        sources[i].emplace_back(token,feature/word*word);
      }
      patterns[lanes].push_back(i);
    }
    I transactions=0;
    for (const auto &[lanes,indices]:patterns) for (I b=0;b<I(indices.size());b+=word) {
      const I batch=std::min(word,I(indices.size())-b);
      std::set<std::vector<Source>> stripes;
      for (I k=0;k<I(lanes.size());++k) {
        std::vector<Source> column;
        for (I i=0;i<batch;++i) column.push_back(sources[indices[b+i]][k]);
        stripes.insert(std::move(column));
      }
      transactions+=1+I(stripes.size());
      if (transactions>=bestTransactions) return;
    }
    bestTransactions=transactions;
    bestSources=std::move(sources);
    bestPatterns=std::move(patterns);
  };
  consider(word);
  // Keep each output piece within a patch row if that reduces captures.
  // Bound planar padding to less than one extra physical word per piece.
  const I patchRow=patch[1]*rasterWidth;
  for (I width=word-span;2*width>word;width-=span)
    if (patchRow%width==0) { consider(width); break; }
  if (bestSources.empty()) return std::nullopt;
  // A FIFO capture can change its source word on each beat, but not
  // hemisphere. Keep the selected raster width and the original output
  // indices. Only regroup rows that use one bias word across all stripes.
  auto groupByDrain=[&]() {
    auto rne=policies.getAs<mlir::BoolAttr>("ftlpu.vxm_rne_boundaries");
    if(!rne || !rne.getValue() || target.memory().hemispheres!=2 ||
       x.refs.empty() || I(x.refs.size())!=x.size())return;
    const auto first=x.refs.front();
    if(first.node<0 || first.node>=I(nodes.size()))return;
    const auto &bias=nodes[first.node];
    if(!bias.projectionBias || bias.inputs.empty() || bias.inputs[0].shape!=x.shape ||
       bias.inputs[0].dtype!="f32" || I(bias.outputs.size())!=(cols+word-1)/word)return;
    const auto &acc=bias.inputs[0];
    if(I(acc.refs.size())!=acc.size())return;
    V side;
    for(I b=0;b<I(bias.outputs.size());++b) {
      const auto &y=bias.outputs[b];
      if(y.dtype!="bf16" || y.shape!=V{x.shape[0],word})return;
      const I col=b*word, live=std::min(word,cols-col);
      // Match projectionBiasDrain using the actual page-local accumulator
      // column. A different page can start a new physical stripe.
      for(I t=0;t<x.shape[0];++t) {
        const I at=t*cols+col;
        const auto ref=x.refs[at], src=acc.refs[at];
        if(ref.node!=first.node || ref.output!=b || ref.index!=t*word ||
           !fc::plan::fifoWordView(x.refs,at,live,x.shape[0],word,word,false,-1) ||
           src.node<0 || src.node>=first.node || src.output<0 ||
           src.output>=I(nodes[src.node].outputs.size()))return;
        const auto &page=nodes[src.node].outputs[src.output];
        if(page.dtype!="f32" || page.shape.size()!=2 || page.shape[1]<=0 ||
           page.shape[1]%(2*word) || src.index<0 || src.index%word ||
           src.index+live>page.size())return;
        const I owner=(src.index%page.shape[1])/word%2;
        if(!t)side.push_back(owner);
        else if(owner!=side.back())return;
      }
    }
    for(auto &[lanes,indices]:bestPatterns) {
      if(I(indices.size())<=word || lanes.empty())continue;
      std::map<std::pair<I,I>,V> buckets;
      I east=0;
      for(I index:indices) {
        const auto &row=bestSources[index];
        if(row.size()!=lanes.size())break;
        const auto [token,col]=row.front();
        if(col<0 || col>=cols || col%word || lanes.front()+span>cols-col)break;
        I k=0;
        for(;k<I(lanes.size());++k)
          if(lanes[k]!=lanes.front() || row[k]!=Source{token+k,col})break;
        if(k!=I(lanes.size()))break;
        const I owner=side[col/word];
        buckets[{owner,col}].push_back(index);
        if(!owner)++east;
      }
      // Only a complete east prefix leaves all old batch boundaries intact.
      if(!east || east%word || east==I(indices.size()))continue;
      V order;
      for(const auto &entry:buckets)
        order.insert(order.end(),entry.second.begin(),entry.second.end());
      if(order.size()==indices.size())indices.swap(order);
    }
  };
  groupByDrain();
  const auto &patterns=bestPatterns;
  const auto &sources=bestSources;
  std::vector<Tensor> words(sources.size());
  for (const auto &[lanes,indices]:patterns) for (I b=0;b<I(indices.size());b+=word) {
    const I batch=std::min(word,I(indices.size())-b);
    const auto label=name+".batch"+std::to_string(indices[b]);
    std::map<std::vector<Source>,Tensor> opened;
    std::vector<Tensor> spans;
    for (I k=0;k<I(lanes.size());++k) {
      std::vector<Source> column;
      I width=word;
      for (I i=0;i<batch;++i) {
        auto source=sources[indices[b+i]][k];
        column.push_back(source);
        width=std::min(width,cols-source.second);
      }
      auto it=opened.find(column);
      if (it==opened.end()) {
        std::vector<Tensor> rows;
        for (auto [token,offset]:column)
          rows.push_back(sliceColumns(sliceRows(x,token,1),offset,width));
        auto stripe=planarGatherTranspose(label+".open"+std::to_string(k),concat(rows),batch,false);
        it=opened.emplace(std::move(column),std::move(stripe)).first;
      }
      spans.push_back(sliceRows(it->second,lanes[k],span));
    }
    const I width=I(lanes.size())*span;
    auto packed=planarGatherTranspose(label+".raster",concat(spans),width,false,0,0,true);
    nodes.back().drainedFifoTile=true;
    for (I i=0;i<batch;++i) words[indices[b+i]]=sliceRows(packed,i,1);
  }
  auto result=concat(words,1);
  result.shape=out.shape;
  return result;
}

// Token rows can span multiple FIFO captures. A single word contains
// all K channels. Each immutable W8 projection must have
// one FP32 bias add and an explicit BF16 result. Check the entire image:
// VXM arithmetic policy cannot be inferred from a single video operation.
bool shortVideoIngress=false;
bool canPackShortVideo(mlir::func::FuncOp fn) const {
  const I word=target.memory().bytes_per_word;
  const bool moments=fn.getNumArguments()==3 && fn.front().getOperations().size()==5;
  const bool sequence=fn.getNumArguments()==6 && fn.front().getOperations().size()==7;
  if (word<=32 || word%64 || word!=target.throughput().mxm_rows ||
      target.streams().streams_per_direction<18 || target.memory().hemispheres!=2 ||
      (!moments && !sequence)) return false;
  auto it=fn.front().begin();
  auto pack=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(*it++);
  auto a=llvm::dyn_cast<fc::kernel::MatmulOp>(*it++);
  auto b=llvm::dyn_cast<fc::kernel::BiasAddOp>(*it++);
  if (!pack || !a || !b || pack.getUnpack() || pack->hasAttr("ftlpu.channel_first_patch") ||
      pack.getPatch().size()!=3 || llvm::any_of(pack.getPatch(),[](I p){return p!=1;}) ||
      pack.getGrid().size()!=3 || pack.getInput().getType().getRank()!=4 ||
      !pack.getInput().getType().getElementType().isBF16() ||
      pack.getInput().getType().getShape().drop_front()!=pack.getGrid()) return false;
  for (auto arg:fn.getArguments()) if (!arg.hasOneUse()) return false;
  const auto packed=pack.getResult().getType();
  if (packed.getRank()!=2 || !packed.getElementType().isBF16() ||
      !pack.getInput().getType().hasStaticShape()) return false;
  const I m=packed.getDimSize(0),k=packed.getDimSize(1);
  // The bias drain retains a full token column in one bank. A one-row
  // remainder cannot use the existing short-M activation gather contract.
  if (m<=1 || m>target.memory().words_per_bank || m%word==1 ||
      k<1 || k>=word || pack.getInput().getType().getDimSize(0)!=k ||
      llvm::any_of(pack.getGrid(),[](I p){return p<=0;}) ||
      pack.getInput().getType().getNumElements()!=m*k) return false;
  const auto linear=[&](fc::kernel::MatmulOp mm,fc::kernel::BiasAddOp bias,mlir::Value x,I n) {
    auto scales=mm->getAttrOfType<mlir::DenseF32ArrayAttr>("rhs_block_scales");
    auto w=mm.getRhs().getType(), acc=mm.getResult().getType(), y=bias.getResult().getType();
    auto v=bias.getBias().getType();
    return mm.getLhs()==x && bias.getInput()==mm.getResult() &&
        llvm::isa<mlir::BlockArgument>(mm.getRhs()) && llvm::isa<mlir::BlockArgument>(bias.getBias()) &&
        mm.getUnit()=="MXM" && mm.getRhsScale().convertToDouble()==1.0 &&
        !mm->hasAttr("linear_tiling") && !mm->hasAttr("mxm_precision") &&
        mm.getM()==m && mm.getK()==k && mm.getN()==n && scales && I(scales.size())==1+(n-1)/word &&
        llvm::all_of(scales.asArrayRef(),[](float s){return std::isfinite(s) && s>0;}) &&
        w.getShape()==llvm::ArrayRef<I>({k,n}) && w.getElementType().isInteger(8) &&
        acc.getShape()==llvm::ArrayRef<I>({m,n}) && acc.getElementType().isF32() &&
        v.getShape()==llvm::ArrayRef<I>({n}) && v.getElementType().isBF16() &&
        y.getShape()==acc.getShape() && y.getElementType().isBF16();
  };
  if (moments) {
    auto unpack=llvm::dyn_cast<fc::kernel::VideoPatchesOp>(*it++);
    auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(*it);
    return unpack && ret && ret->getNumOperands()==1 && ret->getOperand(0)==unpack.getResult() &&
        unpack.getUnpack() && !unpack->hasAttr("ftlpu.channel_first_patch") &&
        unpack.getGrid()==pack.getGrid() && unpack.getPatch()==pack.getPatch() &&
        unpack.getInput()==b.getResult() && unpack.getResult().getType()==pack.getInput().getType() &&
        llvm::isa<mlir::BlockArgument>(pack.getInput()) && linear(a,b,pack.getResult(),k);
  }
  auto c=llvm::dyn_cast<fc::kernel::MatmulOp>(*it++);
  auto e=llvm::dyn_cast<fc::kernel::BiasAddOp>(*it++);
  auto write=llvm::dyn_cast<fc::kernel::UpdateRowsOp>(*it++);
  auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(*it);
  if (!c || !e || !write || !ret || ret->getNumOperands()!=1 ||
      ret->getOperand(0)!=write.getResult() || write.getUpdate()!=e.getResult() ||
      write.getOffset()!=0) return false;
  const auto prior=write.getInput().getType();
  if (!llvm::isa<mlir::BlockArgument>(pack.getInput()) || !llvm::isa<mlir::BlockArgument>(write.getInput()) ||
      prior.getRank()!=2 || prior!=write.getResult().getType() || !prior.getElementType().isBF16())
    return false;
  const I n=prior.getDimSize(1),suffix=prior.getDimSize(0)-m;
  return n>word && suffix>0 && suffix<=target.memory().words_per_bank/(1+(n-1)/word) &&
      linear(a,b,pack.getResult(),k) && linear(c,e,b.getResult(),n);
}

Tensor videoPatches(const std::string &name,Tensor x,const Tensor &out,
                    llvm::ArrayRef<int64_t> grid,llvm::ArrayRef<int64_t> patch,bool unpack,
                    bool channelFirstPatch=false) {
  if (grid.size()!=3 || patch.size()!=3 || llvm::any_of(grid,[](I v){return v<=0;})
      || llvm::any_of(patch,[](I v){return v<=0;}))
    throw std::runtime_error("video patches require positive three-dimensional grid and patch sizes");
  const I tokens=grid[0]*grid[1]*grid[2], volume=patch[0]*patch[1]*patch[2];
  const auto &latent=unpack?out:x;
  if (latent.shape.size()!=4)throw std::runtime_error("video latent must be CTHW");
  const I channels=latent.shape[0], pixels=tokens*volume;
  const auto &matrix=unpack?x:out;
  if (matrix.shape!=V{tokens,channels*volume} || x.dtype!=out.dtype)
    throw std::runtime_error("video patch matrix shape or dtype mismatch");
  for(I i=0;i<3;++i)if(latent.shape[i+1]!=grid[i]*patch[i])
    throw std::runtime_error("video patch grid differs from latent axes");
  useVideoFifo();
  auto pixel=[&](I t,I p){
    I f=(t/grid[2]/grid[1])*patch[0]+p/patch[2]/patch[1];
    I h=(t/grid[2]%grid[1])*patch[1]+p/patch[2]%patch[1];
    I w=(t%grid[2])*patch[2]+p%patch[2];
    return (f*latent.shape[2]+h)*latent.shape[3]+w;
  };
  if (!unpack) {
    x.shape={channels,pixels};
    if (shortVideoIngress) {
      const I word=target.memory().bytes_per_word;
      if (!x.external() || x.dtype!="bf16" || volume!=1 || channels>=word ||
          pixels<=1 || pixels>target.memory().words_per_bank || pixels%word==1)
        throw std::runtime_error("short video capture differs from the selected ingress");
      // Slice the external [channel,pixel] matrix before ingress: each
      // capture reads one word per channel, including a short last stripe.
      std::vector<Tensor> stripes;
      for (I first=0;first<pixels;first+=word) {
        const I live=std::min(word,pixels-first);
        const std::string tag=pixels<=word?"":".t"+std::to_string(first);
        auto input=join(pixels<=word?x:sliceColumns(x,first,live),name+".latent"+tag,true);
        // The FIFO repeats the last channel. Keep the full physical word
        // for the zero-padded W8 K tile, exposing only real channels in SSA.
        auto full=planarGatherTranspose(name+".pixels"+tag,input,word,true);
        stripes.push_back(sliceColumns(full,0,channels));
      }
      return stripes.size()==1?std::move(stripes.front()):concat(stripes);
    }
    auto input=join(x,name+".latent",true);
    auto byPixel=videoTranspose(name+".pixels",input);
    if (volume==1) return byPixel;
    std::vector<Tensor> planes;
    for(I p=0;p<volume;++p) {
      std::vector<Tensor> rows;
      for(I t=0;t<tokens;++t)rows.push_back(sliceRows(byPixel,pixel(t,p),1));
      planes.push_back(videoTranspose(name+".offset"+std::to_string(p),
                         join(concat(rows),name+".gather"+std::to_string(p),true)));
    }
    std::vector<Tensor> features;
    for(I c=0;c<channels;++c)for(auto &plane:planes)features.push_back(sliceRows(plane,c,1));
    return videoTranspose(name+".tokens",join(concat(features),name+".kernel_order",true));
  }
  if (shortVideoIngress) {
    // Unit patches preserve t,h,w order. Read only the live channels from
    // each bias word and concatenate the transposed stripes along T*H*W.
    const I word=target.memory().bytes_per_word;
    if (channelFirstPatch || volume!=1 || x.external() || x.dtype!="bf16" ||
        channels<=0 || channels>=word || tokens<=1 || I(x.refs.size())!=x.size())
      throw std::runtime_error("invalid pointwise video unpack");
    const auto source=x.refs.front();
    if (source.node<0 || source.node>=I(nodes.size()) || source.output!=0 ||
        !nodes[source.node].projectionBias || nodes[source.node].outputs.size()!=1 ||
        nodes[source.node].outputs[0].dtype!="bf16" || nodes[source.node].outputs[0].shape!=V{tokens,word})
      throw std::runtime_error("pointwise video unpack requires one BF16 bias word per token");
    for (I t=0;t<tokens;++t) for (I c=0;c<channels;++c) {
      const auto ref=x.refs[t*channels+c];
      if (ref.node!=source.node || ref.output!=0 || ref.index!=t*word+c)
        throw std::runtime_error("pointwise video unpack lost its channel prefix");
    }
    std::vector<Tensor> stripes;
    for (I first=0;first<tokens;first+=word) {
      const I live=std::min(word,tokens-first);
      stripes.push_back(planarGatherTranspose(name+".channels.t"+std::to_string(first),
                                             sliceRows(x,first,live),live,false));
    }
    auto result=concat(stripes,1);
    result.shape=out.shape;
    return result;
  }
  if (channelFirstPatch) {
    // [token,channel,dt,dy,dx] to densely packed CTHW. Reuse opened source
    // words within each group. FIFO capture packs scalars from different
    // patch tokens into one destination word, including the last partial word.
    if (x.dtype!="bf16") throw std::runtime_error("channel-first video unpack requires BF16");
    const I word=target.memory().bytes_per_word, cols=matrix.shape[1];
    // Schedule output words by the source patch row containing their first
    // pixel. Logical offsets still determine CTHW order at the boundary.
    // This bounds the lifetime of expanded FIFO stripes across time/channels.
    const I rasterWidth=latent.shape[3], rasterHeight=latent.shape[2];
    const bool groupRows=tokens*word>target.memory().sram_depth_rows;
    if (groupRows) {
      mlir::NamedAttrList attrs(policies);
      attrs.set("ftlpu.native_output_pieces",mlir::BoolAttr::get(&context,true));
      policies=attrs.getDictionary(&context);
    }
    // Preserve adjacent patch pixels when several raster words can use
    // the same source-lane pattern in a pair of FIFO transposes.
    if (groupRows && !x.external() && word%patch[2]==0)
      if (auto result=batchedChannelFirstUnpack(name,x,out,grid,patch)) return *result;
    std::vector<V> patchRows(groupRows?grid[0]*grid[1]:1);
    for (I start=0; start<out.size(); start+=word) {
      const I y=(start/rasterWidth)%rasterHeight;
      const I frame=(start/(rasterWidth*rasterHeight))%latent.shape[1];
      patchRows[groupRows?(frame/patch[0])*grid[1]+y/patch[1]:0].push_back(start);
    }
    std::vector<Tensor> words((out.size()+word-1)/word);
    for (const auto &starts:patchRows) {
      std::map<std::pair<I,I>,Tensor> stripes;
      for (I start:starts) {
        const I n=std::min(word,out.size()-start);
        std::vector<Tensor> scalars;
        for (I j=start;j<start+n;++j) {
          const I c=j/pixels, f=j/latent.shape[3]/latent.shape[2]%latent.shape[1];
          const I h=j/latent.shape[3]%latent.shape[2], w=j%latent.shape[3];
          const I token=(f/patch[0]*grid[1]+h/patch[1])*grid[2]+w/patch[2];
          const I col=((c*patch[0]+f%patch[0])*patch[1]+h%patch[1])*patch[2]+w%patch[2];
          const I first=col/word*word;
          const auto key=std::make_pair(token,first);
          auto it=stripes.find(key);
          if (it==stripes.end()) {
            auto source=sliceColumns(sliceRows(x,token,1),first,std::min(word,cols-first));
            const auto label=name+".open"+std::to_string(token)+"_"+std::to_string(first);
            if (source.external()) source=join(std::move(source),label+".source");
            auto stripe=planarGatherTranspose(label,std::move(source),1,false);
            it=stripes.emplace(key,std::move(stripe)).first;
          }
          scalars.push_back(sliceRows(it->second,col-first,1));
        }
        words[start/word]=planarGatherTranspose(name+".raster"+std::to_string(start),concat(scalars),n,false);
        nodes.back().drainedFifoTile=groupRows;
      }
    }
    auto result=concat(words,1);
    result.shape=out.shape;
    return result;
  }
  auto features=videoTranspose(name+".features",x);
  std::vector<Tensor> ordered(pixels);
  for(I p=0;p<volume;++p) {
    auto byToken=videoTranspose(name+".offset"+std::to_string(p),sliceRows(features,p*channels,channels));
    for(I t=0;t<tokens;++t)ordered[pixel(t,p)]=sliceRows(byToken,t,1);
  }
  auto result=videoTranspose(name+".channels",join(concat(ordered),name+".pixel_order",true));
  result=join(result,name+".latent",true);
  result.shape=out.shape;
  return result;
}

// A FIFO capture streams a sequence of existing planar words. Reuse the
// transpose when later temporal windows refer to exactly the same rows.
std::map<V,Tensor> causalTapTransposes;
std::map<I,Tensor> causalSpatialPadding;
Tensor planarGatherTranspose(const std::string &name,Tensor rows,I width,bool mirrored,
                            I localSpan=0,I featureOffset=0,bool separateRows=false,I panelRows=0) {
  Node n; n.name=name; n.gatheredFifo=true; n.mirroredJoin=mirrored;
  const I channels=rows.shape[1];
  n.inputs.push_back(std::move(rows));
  for (I first=0;first<channels;) {
    I live=separateRows?1:channels-first;
    if (panelRows) live=std::min(live,panelRows);
    if (localSpan) {
      const I feature=first+featureOffset;
      live=std::min(live,localSpan-feature%localSpan);
      n.fifoOutputLocalMxm.push_back(feature/localSpan%target.throughput().mxms_per_hemisphere);
    }
    n.outputs.push_back(output(nodes.size(),n.outputs.size(),{live,width},"bf16"));
    first+=live;
  }
  auto result=n.outputs.size()==1?n.outputs.front():concat(n.outputs);
  nodes.push_back(std::move(n));
  return result;
}
Tensor causalTranspose(const std::string &name,Tensor rows,I width,bool tap) {
  const I count=rows.shape[0], channels=rows.shape[1];
  bool reuse=tap;
  V key;
  if (reuse) {
    key={count,channels,width};
    for (I i=0;i<count;++i) {
      const auto first=rows.refs[i*channels];
      key.insert(key.end(),{first.node,first.output,first.index});
      for (I c=1;c<channels;++c) {
        const auto r=rows.refs[i*channels+c];
        if (r.node!=first.node || r.output!=first.output || r.index!=first.index+c) {
          reuse=false;break;
        }
      }
      if (!reuse) break;
    }
    if (reuse) {
      auto it=causalTapTransposes.find(key);
      if (it!=causalTapTransposes.end()) return it->second;
    }
  }
  auto result=planarGatherTranspose(name,std::move(rows),width,!tap);
  if (reuse) causalTapTransposes.emplace(std::move(key),result);
  return result;
}

std::vector<Tensor> causalVideoWindows(const std::string &name,Tensor history,Tensor frames,
                                       const std::vector<Tensor> &out,llvm::ArrayRef<int64_t> kernel,
                                       const std::function<Tensor(const Tensor&,I)> &consume={},
                                       bool padReduction=false) {
  if(frames.shape.size()!=4 || kernel.size()!=3 || kernel[0]<2 ||
      kernel[1]<=0 || kernel[2]<=0 || !(kernel[1]%2) || !(kernel[2]%2))
    throw std::runtime_error("causal video windows require THWC frames and odd spatial kernels");
  const I t=frames.shape[0],h=frames.shape[1],w=frames.shape[2],c=frames.shape[3];
  const I past=kernel[0]-1, pixels=t*h*w, features=kernel[0]*kernel[1]*kernel[2]*c;
  if (t<1 || h<1 || w<1 || c<1 || frames.dtype!="bf16" || history.dtype!=frames.dtype ||
      history.shape!=V{past,h,w,c} || out[0].shape!=V{pixels,features} ||
      out[1].shape!=history.shape || out[0].dtype!=frames.dtype || out[1].dtype!=frames.dtype)
    throw std::runtime_error("incompatible causal video window or history tensor");
  const auto stateShape=history.shape;
  frames.shape={pixels,c}; history.shape={past*h*w,c};
  const I word=target.memory().bytes_per_word;
  if (c%word) useVideoFifo();
  const I stripe=std::min<I>(word,target.memory().words_per_bank/
                                ((c+word-1)/word));
  if (stripe<1) throw std::runtime_error("one causal video input pixel exceeds a planar bank");
  // The temporal history is an ordered view over existing rows. Keep its
  // producers alive, and materialize incoming frames in bank-sized stripes.
  auto inputRows=[&](const Tensor &x,const std::string &label) {
    if (!x.external()) return x;
    std::vector<Tensor> parts;
    for (I first=0;first<x.shape[0];first+=stripe)
      parts.push_back(join(sliceRows(x,first,std::min(stripe,x.shape[0]-first)),
                           label+std::to_string(first),true));
    return concat(parts);
  };
  auto stream=concat({inputRows(history,name+".past"),inputRows(frames,name+".frames")});
  // Spatial padding is a graph constant for all chunks of the same channel
  // width. Sharing its reference also preserves tap identity on image edges.
  auto pad=causalSpatialPadding.find(c);
  if (pad==causalSpatialPadding.end()) {
    Tensor zero; zero.constant=deltaConstantId++; zero.shape={1,c}; zero.dtype=frames.dtype;
    zero.data.resize(c*zero.bytes());
    pad=causalSpatialPadding.emplace(c,join(zero,name+".spatial_pad",true)).first;
  }
  const auto &zero=pad->second;
  std::vector<Tensor> tiles;
  for(I start=0;start<pixels;start+=word) {
    const I live=std::min(word,pixels-start);
    std::vector<Tensor> taps;
    for(I dt=0;dt<kernel[0];++dt)for(I dy=0;dy<kernel[1];++dy)for(I dx=0;dx<kernel[2];++dx) {
      std::vector<Tensor> rows;
      for(I p=start;p<start+live;++p) {
        I y=p/w%h+dy-kernel[1]/2, x=p%w+dx-kernel[2]/2;
        rows.push_back(y<0||y>=h||x<0||x>=w ? zero :
                       sliceRows(stream,((p/(h*w)+dt)*h+y)*w+x,1));
      }
      auto input=concat(rows);
      if (c%word==0) {
        taps.push_back(std::move(input));
      } else {
        for (I col=0;col<c;col+=word) {
          auto part=sliceColumns(input,col,std::min(word,c-col));
          auto tag=name+".p"+std::to_string(start)+".tap"+std::to_string(taps.size());
          taps.push_back(causalTranspose(tag,std::move(part),live,true));
        }
      }
    }
    Tensor patch;
    if (c%word==0) {
      patch=concat(taps,1);
    } else {
      // Feed the second FIFO directly from the tap rows. The unused clocks
      // of the final K word already carry defined data for zero-weight lanes.
      auto byFeature=concat(taps);
      std::vector<Tensor> blocks;
      for (I k=0;k<features;k+=word) {
        const I count=std::min(word,features-k);
        auto tag=name+".windows"+std::to_string(start)+".k"+std::to_string(k);
        blocks.push_back(causalTranspose(tag,sliceRows(byFeature,k,count),
                                         padReduction?word:count,false));
      }
      patch=concat(blocks,1);
    }
    tiles.push_back(consume ? consume(patch,start) : patch);
  }
  auto state=sliceRows(stream,pixels,past*h*w);
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.native_output_pieces",mlir::BoolAttr::get(&context,true));
  policies=attrs.getDictionary(&context);
  state.shape=stateShape;
  return {concat(tiles),state};
}

// Retile the existing MXM/BiasAdd operations with all original quantization
// attributes. Their common lowering owns weight paging, placement and issue.
Tensor lowerVideoTileOp(const std::string &name,mlir::Operation *op,
                        std::vector<Tensor> inputs,Tensor result) {
  mlir::OpBuilder builder(&context);
  auto loc=op->getLoc();
  mlir::OwningOpRef<mlir::ModuleOp> part=mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> types;
  for (const auto &x:inputs) types.push_back(type(&context,x));
  auto fn=mlir::func::FuncOp::create(loc,"video_tile",
      builder.getFunctionType(types,{type(&context,result)}));
  part->push_back(fn);
  builder.setInsertionPointToStart(fn.addEntryBlock());
  mlir::OperationState state(loc,op->getName());
  state.addOperands(fn.getArguments());
  state.addTypes(type(&context,result));
  mlir::NamedAttrList attrs(op->getAttrs());
  if (llvm::isa<fc::kernel::MatmulOp>(op)) {
    attrs.set("m",builder.getI64IntegerAttr(result.shape[0]));
    attrs.set("k",builder.getI64IntegerAttr(inputs[0].shape[1]));
  }
  state.addAttributes(attrs.getAttrs());
  auto tile=builder.create(state)->getResult(0);
  builder.create<mlir::func::ReturnOp>(loc,tile);
  std::string ir;
  llvm::raw_string_ostream stream(ir);
  part->print(stream);
  return lower(J{{"name",name},{"kernel",ir}},std::move(inputs),{result}).front();
}

#include "VideoGatherProjection.inc"

std::optional<std::vector<Tensor>> causalVideoProjection(
    const std::string &name,mlir::func::FuncOp fn,const std::vector<Tensor> &args) {
  auto &block=fn.front();
  if (block.getOperations().size()!=4) return std::nullopt;
  auto windows=llvm::dyn_cast<fc::kernel::CausalVideoWindowsOp>(block.front());
  if (!windows) return std::nullopt;
  auto mm=llvm::dyn_cast<fc::kernel::MatmulOp>(windows->getNextNode());
  if (!mm || mm.getLhs()!=windows.getWindows() ||
      !mm.getRhs().getType().getElementType().isInteger(8) ||
      !mm.getResult().getType().getElementType().isF32()) return std::nullopt;
  auto bias=llvm::dyn_cast<fc::kernel::BiasAddOp>(mm->getNextNode());
  if (!bias || bias.getInput()!=mm.getResult() || !bias.getResult().getType().getElementType().isBF16() ||
      !llvm::isa<mlir::BlockArgument>(mm.getRhs()) || !llvm::isa<mlir::BlockArgument>(bias.getBias()))
    return std::nullopt;
  for (auto value:block.getTerminator()->getOperands())
    if (value!=windows.getNextHistory() && value!=bias.getResult()) return std::nullopt;
  auto argument=[&](mlir::Value v)->const Tensor& {
    return args.at(llvm::cast<mlir::BlockArgument>(v).getArgNumber());
  };
  const auto &history=argument(windows.getHistory()),&weight=argument(mm.getRhs());
  const auto &offset=argument(bias.getBias());
  if (windows->hasAttr("ftlpu.gather_windows")) {
    auto [values,state] = causalGatherProjection(name,history,argument(windows.getFrames()),weight,offset,windows,mm,bias);
    std::vector<Tensor> ordered;
    for (auto v:block.getTerminator()->getOperands()) ordered.push_back(v==windows.getNextHistory()?state:values);
    return ordered;
  }
  Tensor windowType;
  windowType.shape={I(mm.getM()),I(mm.getK())};
  windowType.dtype="bf16";
  const I word=target.memory().bytes_per_word;
  const bool pad=I(mm.getK())%word && weight.external() &&
      word==target.throughput().mxm_rows && !mm->hasAttr("rhs_block_scales");
  auto weights=weight;
  if (pad) {
    weights.shape[0]=((weights.shape[0]+word-1)/word)*word;
    weights.data.resize(weights.size(),0);
    weights.sourceContiguous=false;
    weights.sourceView+="/causal_k_pad"+std::to_string(weights.shape[0]);
  }
  const auto firstNode=nodes.size();
  auto output=causalVideoWindows(name,history,argument(windows.getFrames()),{windowType,history},
      windows.getKernel(),[&](const Tensor &patch,I start) {
        auto tag=name+".pixels"+std::to_string(start);
        Tensor y; y.shape={patch.shape[0],I(mm.getN())}; y.dtype="f32";
        auto sum=lowerVideoTileOp(tag+".projection",mm,{patch,weights},y);
        y.dtype="bf16";
        return lowerVideoTileOp(tag+".bias",bias,{sum,offset},y);
      },pad);
  for (size_t i=firstNode;i<nodes.size();++i) nodes[i].causalWindowProjection=true;
  std::vector<Tensor> ordered;
  for (auto value:block.getTerminator()->getOperands())
    ordered.push_back(output[value==windows.getNextHistory()?1:0]);
  return ordered;
}

Tensor timeFourier(const std::string &name,Tensor time,const Tensor &out) {
  if(time.shape.size()!=2 || time.shape[1]!=1 || time.dtype!="f32" || out.shape.size()!=2 ||
     (out.shape[0]!=time.shape[0] && time.shape[0]!=1) || out.shape[0]<1 ||
     out.shape[1]<2 || out.shape[1]%2 || out.dtype!="f32")
    throw std::runtime_error("time_fourier requires FP32 [tokens,1] to [tokens,even_width]");
  useVideoFifo();
  const I word=target.memory().bytes_per_word, half=out.shape[1]/2;
  std::vector<Tensor> batches;
  for(I r=0;r<time.shape[0];r+=word) {
    I live=std::min(word,time.shape[0]-r);
    auto t=sliceRows(time,r,live); t.shape={1,live};
    t=join(t,name+".t"+std::to_string(r),true);
    std::vector<Tensor> cosines,sines;
    for(I f=0;f<half;f+=word) {
      const I count=std::min(word,half-f);
      const auto prefix=name+".r"+std::to_string(r)+".f"+std::to_string(f);
      std::vector<float> freq(count*live);
      for(I i=0;i<count;++i)
        std::fill_n(freq.begin()+i*live,live,float(std::pow(10000.,-double(f+i)/half)/2048.));
      auto a=planarAlu(prefix+".phase",deltaConstant({count,live},freq),t,"multiply");
      auto z=planarAlu(prefix+".square",a,a,"multiply");
      auto poly=[&](const std::string &tag,std::initializer_list<float> cs) {
        auto it=cs.begin();auto y=planarImmediate(prefix+tag+".lead",z,"multiply",*it++);
        for(I i=1;it!=cs.end();++i){
          y=planarImmediate(prefix+tag+".add"+std::to_string(i),y,"add",*it++);
          if(it!=cs.end())y=planarAlu(prefix+tag+".mul"+std::to_string(i),y,z,"multiply");
        }
        return y;
      };
      // |a| <= 1000/2048. Reconstruct the full angle in eleven doublings.
      auto s=planarAlu(prefix+".sin",a,poly(".sp",{-1.f/5040,1.f/120,-1.f/6,1.f}),"multiply");
      auto c=poly(".cp",{1.f/40320,-1.f/720,1.f/24,-.5f,1.f});
      for(I j=0;j<11;++j) {
        const auto tag=prefix+".double"+std::to_string(j);
        auto next=planarAlu(tag+".sin",s,c,"multiply",false,0,"f32",false,{{"multiply",2.f}});
        // cos(2a) from BOTH components avoids magnifying cancellation at small angles.
        auto plus=planarAlu(tag+".plus",c,s,"add"), minus=planarAlu(tag+".minus",c,s,"subtract");
        c=planarAlu(tag+".cos",plus,minus,"multiply");s=next;
      }
      cosines.push_back(c);
      sines.push_back(s);
    }
    cosines.insert(cosines.end(),sines.begin(),sines.end());
    auto features=join(concat(cosines),name+".features"+std::to_string(r),true);
    batches.push_back(videoTranspose(name+".output"+std::to_string(r),features));
  }
  auto result=concat(batches);
  if (time.shape[0]==1 && out.shape[0]>1)
    return join(deltaBroadcast(result,out.shape),name+".broadcast",true);
  return result;
}
