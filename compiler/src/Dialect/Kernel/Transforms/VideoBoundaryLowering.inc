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

Tensor videoPatches(const std::string &name,Tensor x,const Tensor &out,
                    llvm::ArrayRef<int64_t> grid,llvm::ArrayRef<int64_t> patch,bool unpack) {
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
    auto input=join(x,name+".latent",true);
    auto byPixel=videoTranspose(name+".pixels",input);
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
      auto a=mhcAlu(prefix+".phase",deltaConstant({count,live},freq),t,"multiply");
      auto z=mhcAlu(prefix+".square",a,a,"multiply");
      auto poly=[&](const std::string &tag,std::initializer_list<float> cs) {
        auto it=cs.begin();auto y=mhcUnary(prefix+tag+".lead",z,"multiply",*it++);
        for(I i=1;it!=cs.end();++i){
          y=mhcUnary(prefix+tag+".add"+std::to_string(i),y,"add",*it++);
          if(it!=cs.end())y=mhcAlu(prefix+tag+".mul"+std::to_string(i),y,z,"multiply");
        }
        return y;
      };
      // |a| <= 1000/2048. Reconstruct the full angle in eleven doublings.
      auto s=mhcAlu(prefix+".sin",a,poly(".sp",{-1.f/5040,1.f/120,-1.f/6,1.f}),"multiply");
      auto c=poly(".cp",{1.f/40320,-1.f/720,1.f/24,-.5f,1.f});
      for(I j=0;j<11;++j) {
        const auto tag=prefix+".double"+std::to_string(j);
        auto next=mhcAlu(tag+".sin",s,c,"multiply",false,0,"f32",false,{{"multiply",2.f}});
        // cos(2a) from BOTH components avoids magnifying cancellation at small angles.
        auto plus=mhcAlu(tag+".plus",c,s,"add"), minus=mhcAlu(tag+".minus",c,s,"subtract");
        c=mhcAlu(tag+".cos",plus,minus,"multiply");s=next;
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
