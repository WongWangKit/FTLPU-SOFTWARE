// Planar token lanes, reusing the same arithmetic and projection consumers as mHC.
Tensor engramProductSum(const std::string &name,Tensor a,Tensor b) {
  // Keep the narrow operand on the fixed LHS port and FP32 on RHS port 4.
  if(a.dtype=="f32" && b.dtype=="bf16")std::swap(a,b);
  auto product=a;product.dtype="f32";
  auto result=product;result.shape={1,a.shape[1]};
  const auto str=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  const auto source="module { func.func @product_sum(%a: "+str(a)+", %b: "+str(b)+") -> "+str(result)+
      " attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule} { "
      "%p = ftlpu.kernel.vector_alu %a, %b {kind=\"multiply\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+str(a)+", "+str(b)+") -> "+str(product)+
      " %s = ftlpu.kernel.vector_alu %p, %p {kind=\"multiply\", use_immediate=true, immediate=1.0:f32, reduce=true, reduction_axis=0:i64, reduction_kind=\"add\", ftlpu.vector_require_fp32} : ("+str(product)+", "+str(product)+") -> "+str(result)+
      " return %s : "+str(result)+" } }";
  return add(name,source,{a,b},{result})[0];
}
// A page is a producer domain, not a post-schedule instruction split. Prepare
// its native K view once and consume it for both FP32 reductions in one node.
std::vector<Tensor> engramPageStatistics(const std::string &name, const Tensor &x,
    const Tensor &k, const Tensor &qw, const Tensor &kw) {
  auto product=x;product.dtype="f32";
  auto sum=product;sum.shape={1,x.shape[1]};
  const auto str=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  const auto xt=str(x),pt=str(product),st=str(sum);
  std::string body;
  const auto mul=[&](const std::string &out,const std::string &a,const std::string &b,
                     const std::string &at,const std::string &bt) {
    body+=" %"+out+" = ftlpu.kernel.vector_alu %"+a+", %"+b+
        " {kind=\"multiply\", use_immediate=false, immediate=0.0:f32, reduce=false, ftlpu.vector_require_fp32} : ("+at+", "+bt+") -> "+pt;
  };
  const auto reduce=[&](const std::string &out,const std::string &a) {
    body+=" %"+out+" = ftlpu.kernel.vector_alu %"+a+", %"+a+
        " {kind=\"multiply\", use_immediate=true, immediate=1.0:f32, reduce=true, reduction_axis=0:i64, reduction_kind=\"add\", ftlpu.vector_require_fp32} : ("+pt+", "+pt+") -> "+st;
  };
  mul("weight","qw","kw",xt,xt);
  mul("weighted","x","weight",xt,pt);
  mul("x2","x","x",xt,xt);reduce("xs","x2");
  mul("k2","k","k",xt,xt);reduce("ks","k2");
  mul("dot","k","weighted",xt,pt);reduce("ds","dot");
  const auto source="module { func.func @page_statistics(%x: "+xt+", %k: "+xt+", %qw: "+xt+", %kw: "+xt+
      ") -> ("+st+", "+st+", "+st+") attributes {ftlpu.vector_bf16_spill=true, ftlpu.vector_independent_ports=true, ftlpu.tight_serial_schedule, ftlpu.projection_page_statistics} {"+
      body+" return %xs, %ks, %ds : "+st+", "+st+", "+st+" } }";
  return add(name,source,{x,k,qw,kw},{sum,sum,sum});
}
std::vector<Tensor> lowerEngramGate(const std::string &name,
    const std::vector<Tensor> &a,float epsilon,float clampMin) {
  const I tokens=a[0].shape[0],heads=a[0].shape[1],hidden=a[0].shape[2];
  std::vector<Tensor> outputs,gates;
  const I block=std::min<I>(hidden,target.memory().words_per_bank/32*32);
  const auto pagePolicy=policies.getAs<mlir::BoolAttr>("ftlpu.projection_page_statistics");
  const bool pageStatistics=pagePolicy && pagePolicy.getValue() && !a[1].refs.empty();
  for(I token=0;token<tokens;token+=32) {
    std::vector<Tensor> headOutputs,headGates;
    std::map<std::pair<I,I>,Tensor> sharedValues;
    for(I h=0;h<heads;++h) {
      const auto prefix=name+".t"+std::to_string(token)+".h"+std::to_string(h);
      std::vector<Tensor> xs,ks,vs,dots,xsums,ksums;
      for(I first=0;first<hidden;) {
        I width=std::min(block,hidden-first);
        bool page=false;
        if(pageStatistics) {
          const I begin=token*heads*hidden+h*hidden+first;
          const auto ref=a[1].refs[begin];
          page=ref.node>=0 && nodes[ref.node].projectionPageFamily>=0 && ref.output==0;
          if(page) {
            I available=0;
            while(available<width && a[1].refs[begin+available].node==ref.node)++available;
            width=available/32*32;
            page=width>0;
            for(I t=0;page && t<32;++t)for(I d=0;page && d<width;++d) {
              const auto r=a[1].refs[begin+t*heads*hidden+d];
              page=r.node==ref.node && r.output==0;
            }
            if(!page)width=std::min(block,hidden-first);
          }
        }
        const auto n=prefix+".d"+std::to_string(first);
        auto x=mhcTokenBlock(n+".x",a[0],token,h*hidden+first,width);
        Tensor k;
        if(page) {
          V order;for(I d=0;d<width;++d)for(I t=0;t<32;++t)
            order.push_back((token+t)*heads*hidden+h*hidden+first+d);
          k=view(a[1],order,{width,32});
        } else k=mhcTokenBlock(n+".k",a[1],token,h*hidden+first,width);
        const auto valueKey=std::make_pair(first,width);
        if(!sharedValues.count(valueKey))sharedValues[valueKey]=mhcTokenBlock(n+".v",a[2],token,first,width);
        auto v=sharedValues.at(valueKey);
        xs.push_back(x);ks.push_back(k);vs.push_back(v);
        V order;for(I d=0;d<width;++d)for(I t=0;t<32;++t)order.push_back(h*hidden+first+d);
        auto qw=view(a[3],order,{width,32}),kw=view(a[4],order,{width,32});
        if(page) {
          auto statistics=engramPageStatistics(n+".page_statistics",x,k,qw,kw);
          xsums.push_back(statistics[0]);ksums.push_back(statistics[1]);dots.push_back(statistics[2]);
        } else {
          xsums.push_back(mhcSquareSum(n+".x_sum",x));
          ksums.push_back(mhcSquareSum(n+".k_sum",k));
          auto weight=mhcAlu(n+".weight",qw,kw,"multiply");
          auto weighted=mhcAlu(n+".weighted_x",x,weight,"multiply");
          dots.push_back(engramProductSum(n+".dot",k,weighted));
        }
        mhcDrain();
        first+=width;
      }
      const auto inverseRms=[&](const std::string &label,const std::vector<Tensor> &sums) {
        auto sum=mhcSum(label+".sum",sums);
        return mhcAlu(label,sum,sum,"multiply",true,1.f/hidden,"f32",false,{{"add",epsilon},{"rsqrt",0.f}});
      };
      auto xr=inverseRms(prefix+".x_rms",xsums);
      auto kr=inverseRms(prefix+".k_rms",ksums);
      auto dot=mhcSum(prefix+".dot_sum",dots);
      auto score=mhcAlu(prefix+".score0",dot,xr,"multiply");
      score=mhcAlu(prefix+".score",score,kr,"multiply",false,0.f,"f32",false,{{"multiply",1.f/std::sqrt(float(hidden))}});
      // Recover sign without a new opcode. Clamping before reciprocal avoids
      // FP16 overflow. Its signed-zero/FTZ behavior preserves sign at zero.
      // The factor two gives margin against the existing reciprocal LUT error.
      auto sign=mhcAlu(prefix+".sign_rcp",score,score,"max",true,-1.f,"f32",false,
          {{"negate",0.f},{"max",-1.f},{"negate",0.f},{"reciprocal",0.f}});
      sign=mhcAlu(prefix+".sign_clamp",sign,sign,"multiply",true,2.f,"f32",false,
          {{"max",-1.f},{"negate",0.f},{"max",-1.f},{"negate",0.f}});
      auto neg=mhcUnary(prefix+".negative",score,"negate");
      // Scale the sqrt domain above FP16 FTZ before the special ALU. The
      // reciprocal of rsqrt is sqrt; undo the power-of-two scale afterwards.
      auto magnitude=mhcAlu(prefix+".sqrt_inverse",score,neg,"max",false,0.f,"f32",false,
          {{"max",clampMin},{"multiply",64.f},{"rsqrt",0.f}});
      magnitude=mhcAlu(prefix+".sqrt",magnitude,magnitude,"reciprocal",true,0.f,"f32",false,{{"multiply",1.f/8.f}});
      auto gate=mhcAlu(prefix+".sigmoid",magnitude,sign,"multiply",false,0.f,"f32",false,{{"sigmoid",0.f}});
      headGates.push_back(gate);mhcDrain();
      std::vector<Tensor> updated;
      for(size_t b=0;b<xs.size();++b) {
        updated.push_back(mhcScaleAdd(prefix+".residual"+std::to_string(b),vs[b],gate,xs[b],"bf16"));
        mhcDrain();
      }
      headOutputs.push_back(concat(updated));
    }
    auto result=deltaTranspose(concat(headOutputs));result.shape={32,heads,hidden};outputs.push_back(result);
    gates.push_back(deltaTranspose(concat(headGates)));
  }
  auto result=concat(outputs);result.shape={tokens,heads,hidden};
  auto gate=concat(gates);gate.shape={tokens,heads};return {result,gate};
}
