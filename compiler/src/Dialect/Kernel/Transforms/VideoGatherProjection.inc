// Direct convolution on 16-bit planar input. Each word-sized K block is
// read by the physical tiles in cyclic order. Rotate W8 rows by the same
// amount within each block; all output channels retain their logical order.
std::pair<Tensor,Tensor> causalGatherProjection(const std::string &name,Tensor history,
    Tensor frames,const Tensor &weight,const Tensor &bias,fc::kernel::CausalVideoWindowsOp win,
    fc::kernel::MatmulOp mm,fc::kernel::BiasAddOp addBias) {
  const I word=target.memory().bytes_per_word,lanes=target.throughput().lanes_per_tile;
  const I sl=word/lanes,h=frames.shape.at(1),w=frames.shape.at(2),c=frames.shape.at(3);
  const I pixels=h*w,g=c/lanes,features=27*c,n=mm.getN();
  if (lanes<2 || sl*lanes!=word || target.streams().streams_per_direction<14 ||
      frames.dtype!="bf16" || history.dtype!="bf16" || weight.dtype!="i8" ||
      sl!=target.throughput().tile_rows || word!=target.throughput().mxm_rows ||
      !frames.external() || frames.shape!=V{1,h,w,c} || history.shape!=V{2,h,w,c} ||
      c%lanes || (w*c)%word || mm.getK()!=features || weight.shape!=V{features,n} ||
      !weight.external() || mm->hasAttr("rhs_block_scales") ||
      !llvm::equal(win.getKernel(),V{3,3,3}))
    throw std::runtime_error("causal Gather requires one frame, whole channel segments and packed scanlines, and per-tensor W8");
  const I rowWords=w*c/word;
  const I bandRows=std::min(h,(target.memory().sram_depth_rows-1)/(gatherFrameBudget*rowWords)-2);
  if (bandRows<1) throw std::runtime_error("one causal Gather scanline band exceeds SRAM");
  const I firstNode=nodes.size();
  auto frame=[&](Tensor input,I chain,I time) {
    input.shape={pixels,c};
    Node f; f.name=name+".frame"+std::to_string(time);
    f.videoGather=CausalGatherView{chain,time,h,w,c,bandRows,-1,{}};
    f.inputs.push_back(std::move(input));auto value=output(nodes.size(),0,{pixels,c},"bf16");
    f.outputs.push_back(value);nodes.push_back(std::move(f));return value;
  };
  std::vector<Tensor> source;
  I chain=firstNode,start=0;
  if (history.external()) {
    history.shape={2*pixels,c};
    for (I i=0;i<2;++i) source.push_back(frame(sliceRows(history,i*pixels,pixels),chain,i));
  } else {
    history.shape={2*pixels,c};
    for (I i=0;i<2;++i) {
      auto part=sliceRows(history,i*pixels,pixels);
      if(part.refs.empty())throw std::runtime_error("missing native frame in causal Gather history");
      const auto ref=part.refs.front();const auto &f=nodes.at(ref.node).videoGather;
      if (!f || f->band>=0 || !part.refs.isWholeProducer(ref,part.size()))
        throw std::runtime_error("causal Gather history needs its native frame layout");
      if (!i) {chain=f->chain;start=f->time;}
      if (f->chain!=chain || f->time!=start+i || f->h!=h || f->w!=w || f->c!=c)
        throw std::runtime_error("inconsistent causal Gather history");
      source.push_back(std::move(part));
    }
  }
  source.push_back(frame(std::move(frames),chain,start+2));
  const I padded=((features+word-1)/word)*word;
  std::vector<Tensor> outputRows(pixels);
  for (I phase=0;phase<sl;++phase) {
    const I phaseBegin=nodes.size();
    Tensor rotated=weight; rotated.shape={padded,n};rotated.data.assign(padded*n,0);
    rotated.sourceContiguous=false;rotated.sourceView+="/gather"+std::to_string(word)+"."+std::to_string(phase);
    for (I k=0;k<features;++k) {
      const I dest=(k/word)*word+((k/lanes+phase)%sl)*lanes+k%lanes;
      std::copy_n(weight.data.begin()+k*n,n,rotated.data.begin()+dest*n);
    }
    for (I y0=0;y0<h;y0+=bandRows) {
      V positions;
      for (I p=y0*w;p<std::min(h,y0+bandRows)*w;++p) {
        const I shift=g*(9*start+3*(p/w-1)+(p%w-1));
        if ((shift%sl+sl)%sl==phase) positions.push_back(p);
      }
      for (I first=0;first<I(positions.size());first+=word) {
        const I m=std::min(word,I(positions.size())-first);
        V active(positions.begin()+first,positions.begin()+first+m);
        const auto tile=name+".phase"+std::to_string(phase)+".row"+std::to_string(active.front());
        Node window;window.name=tile+".gather";window.inputs=source;
        window.videoGather=CausalGatherView{chain,start,h,w,c,bandRows,y0,active};
        auto words=output(nodes.size(),0,{m,padded},"bf16");window.outputs.push_back(words);
        nodes.push_back(std::move(window));
        Tensor result;result.shape={m,n};result.dtype="f32";
        auto sum=lowerVideoTileOp(tile+".projection",mm,{words,rotated},result);
        result.dtype="bf16";auto values=lowerVideoTileOp(tile+".bias",addBias,{sum,bias},result);
        for (I i=0;i<m;++i) outputRows[active[i]]=sliceRows(values,i,1);
      }
    }
    for(size_t i=phaseBegin;i<nodes.size();++i)nodes[i].videoWeightPhase=phase;
  }
  for(size_t i=firstNode;i<nodes.size();++i)nodes[i].causalWindowProjection=true;
  auto state=concat({source[1],source[2]});state.shape={2,h,w,c};
  mlir::NamedAttrList attrs(policies);
  attrs.set("ftlpu.native_output_pieces",mlir::BoolAttr::get(&context,true));
  policies=attrs.getDictionary(&context);
  return {concat(outputRows),state};
}
