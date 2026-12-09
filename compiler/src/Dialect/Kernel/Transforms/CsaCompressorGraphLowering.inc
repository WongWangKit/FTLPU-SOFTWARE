// CSA equations are decomposed before physical planning. Reuse native MXM,
// pointwise VXM and RMSNorm lowering; the model introduces no CModel operation.
std::vector<Tensor> lowerCsaCompressor(const std::string &name,
    const std::vector<Tensor> &a,I start,float epsilon) {
  const I tokens=a[0].shape[0],hidden=a[0].shape[1],width=a[1].shape[0];
  const I batch=a[4].shape[0],pending=start%2, pairsPerRequest=(pending+tokens/batch)/2;
  const I groups=pairsPerRequest*batch;
  Tensor weights;
  if(a[1].external() && a[2].external()) {
    weights=a[1];weights.constant=deltaConstantId++;weights.sourceOffset=0;
    weights.data.insert(weights.data.end(),a[2].data.begin(),a[2].data.end());
  } else weights=concat({a[1],a[2]});
  weights.shape={2,width,hidden};
  std::vector<Tensor> kvTiles,scoreTiles;
  for(I first=0;first<tokens;first+=32) {
    const I live=std::min<I>(32,tokens-first);V indices;
    for(I side=0;side<2;++side)for(I d=0;d<hidden;++d)for(I t=0;t<32;++t)
      indices.push_back((first+std::min(t,live-1))*hidden+d);
    auto rhs=view(a[0],indices,{2,hidden,32});
    Tensor out;out.shape={2,width,32};out.dtype="f32";
    auto projected=lowerActivationBatchMatmul(name+".projection.t"+std::to_string(first),
        weights,rhs,out,false,nullptr,nullptr,true,true,true);
    // Convert the complete tile once, before selecting alternating tokens.
    // Pooling uses feature lanes; a MEM-only view cannot swap token lanes.
    // SXM moves both FP32 byte pairs without a precision conversion.
    indices.clear();
    for(I t=0;t<32;++t)for(I d=0;d<2*width;++d)indices.push_back(d*32+t);
    auto tokenRows=join(view(projected,indices,{32,2*width}),
        name+".projection.token_rows"+std::to_string(first));
    for(I side=0;side<2;++side) {
      indices.clear();
      for(I t=0;t<live;++t)for(I d=0;d<width;++d)indices.push_back(t*2*width+side*width+d);
      (side?scoreTiles:kvTiles).push_back(view(tokenRows,indices,{live,width}));
    }
  }
  auto kv=concat(kvTiles),score=concat(scoreTiles);
  // Keep the final time step's FP32 value and score for each request so the
  // following decode step can complete a pair across the call boundary.
  auto nextKv=sliceRows(kv,tokens-batch,batch),nextScore=sliceRows(score,tokens-batch,batch);
  Tensor result;result.shape={0,width};result.dtype="bf16";
  Tensor pooled;pooled.shape={0,width};pooled.dtype="f32";
  if(groups) {
    const auto pairs=[&](Tensor current,const Tensor &prior,I parity,const std::string &label) {
      std::vector<Tensor> rows;
      for(I g=0;g<pairsPerRequest;++g) {
        const I index=2*g+parity-pending;
        rows.push_back(index<0?join(prior,label+".pending"):sliceRows(current,index*batch,batch));
      }
      auto tensor=concat(rows);tensor.shape={groups*width/32,32};return tensor;
    };
    auto k0=pairs(kv,a[4],0,name+".kv"),k1=pairs(kv,a[4],1,name+".kv");
    auto s0=pairs(score,a[5],0,name+".score"),s1=pairs(score,a[5],1,name+".score");
    auto maximum=planarAlu(name+".pool.max",s0,s1,"max");mhcDrain();
    auto e0=planarAlu(name+".pool.exp0",s0,maximum,"subtract",false,0.f,"f32",false,{{"exp",0.f}});mhcDrain();
    auto e1=planarAlu(name+".pool.exp1",s1,maximum,"subtract",false,0.f,"f32",false,{{"exp",0.f}});mhcDrain();
    auto inverse=planarAlu(name+".pool.inverse",e0,e1,"add",false,0.f,"f32",false,{{"reciprocal",0.f}});mhcDrain();
    auto w0=planarAlu(name+".pool.weight0",e0,inverse,"multiply");mhcDrain();
    auto w1=planarAlu(name+".pool.weight1",e1,inverse,"multiply");mhcDrain();
    auto p0=planarAlu(name+".pool.value0",k0,w0,"multiply");mhcDrain();
    auto p1=planarAlu(name+".pool.value1",k1,w1,"multiply");mhcDrain();
    pooled=planarAlu(name+".pool.sum",p0,p1,"add");mhcDrain();
    auto narrow=planarImmediate(name+".pool.bf16",pooled,"multiply",1.f,"bf16");mhcDrain();
    pooled.shape={groups,width};narrow.shape={groups,width};
    // A full normalization tile also covers the one-group decode case.
    // Padding consists solely of duplicate independent rows in compiler IR.
    const I normRows=std::max<I>(32,groups);V indices;
    for(I t=0;t<normRows;++t)for(I d=0;d<width;++d)indices.push_back(std::min(t,groups-1)*width+d);
    narrow=view(narrow,indices,{normRows,width});
    const auto str=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
    const auto nt=str(narrow),wt=str(a[3]);
    std::ostringstream eps;eps<<std::scientific<<std::setprecision(9)<<epsilon;
    const auto source="module { func.func @norm(%x: "+nt+", %w: "+wt+") -> "+nt+
        " { %y = ftlpu.kernel.rms_norm %x, %w {axis=1:i64, epsilon="+eps.str()+":f32} : ("+nt+", "+wt+") -> "+nt+" return %y : "+nt+" } }";
    result=lower(J{{"name",name+".norm"},{"kernel",source}},{narrow,a[3]},{narrow})[0];
    result=sliceRows(result,0,groups);
  }
  return {result,nextKv,nextScore,kv,score,pooled};
}
