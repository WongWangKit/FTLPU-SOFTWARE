// Included inside Planner. Semantic tiling precedes physical allocation and
// raw-macro scheduling; no host-computed scores/probabilities are consumed.
Tensor flashUnary(const std::string &name, const Tensor &a,
                  const std::string &kind, float immediate,
                  bool reduce=false, bool maximum=false, const std::string &dtype="f32") {
  Tensor out; out.shape=reduce?V{a.shape[0],1}:a.shape; out.dtype=dtype;
  const auto ty=[&](const Tensor &t) {
    std::string s; llvm::raw_string_ostream os(s); type(&context,t).print(os); return s;
  };
  std::string imm; llvm::raw_string_ostream stream(imm);
  mlir::FloatAttr::get(mlir::Float32Type::get(&context),immediate).print(stream);
  const auto at=ty(a),ot=ty(out);
  const auto source="module { func.func @stage(%a: "+at+") -> "+ot+
      " attributes {ftlpu.vector_bf16_spill = false, ftlpu.vector_scalar_layout = true} { %r = ftlpu.kernel.vector_alu %a, %a {kind = \""+
      kind+"\", use_immediate = true, immediate = "+imm+", reduce = "+(reduce?"true":"false")+
      (maximum?", reduction_kind = \"max\", reduction_seed_first = true":"")+
      "} : ("+at+", "+at+") -> "+ot+" return %r : "+ot+" } }";
  return add(name,source,{a},{out})[0];
}

Tensor flashBinary(const std::string &name, const Tensor &a, const Tensor &b,
                   const std::string &kind, const std::string &dtype="f32",
                   bool packedUpdate=false) {
  Tensor out;out.shape=a.shape;out.dtype=dtype;
  const auto ty=[&](const Tensor &t) {std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  const auto at=ty(a),bt=ty(b),ot=ty(out);
  const std::string layout=packedUpdate?"ftlpu.vector_packed_update":"ftlpu.vector_scalar_layout";
  const auto source="module { func.func @stage(%a: "+at+", %b: "+bt+") -> "+ot+
      " attributes {ftlpu.vector_bf16_spill = false, "+layout+" = true} { %r = ftlpu.kernel.vector_alu %a, %b {kind = \""+
      kind+"\", use_immediate = false, immediate = 0.0 : f32, reduce = false} : ("+at+", "+bt+") -> "+ot+
      " return %r : "+ot+" } }";
  return add(name,source,{a,b},{out})[0];
}

// Time-major words carry independent query rows in lanes. An axis-0
// reduction consumes successive keys in order without exchanging lanes.
Tensor flashTimeOp(const std::string &name, const Tensor &x, const std::string &kind,
                   const std::string &dtype, const Tensor *rhs=nullptr,
                   float imm=0.f, const char *reduction=nullptr) {
  Tensor out;out.shape=x.shape;out.dtype=dtype;
  if(reduction)out.shape[0]=1;
  const auto ty=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  std::string literal;llvm::raw_string_ostream os(literal);
  mlir::FloatAttr::get(mlir::Float32Type::get(&context),imm).print(os);
  const bool secondInput=rhs && rhs!=&x;
  const auto xt=ty(x),rt=rhs?ty(*rhs):xt,ot=ty(out);
  const std::string reduceAttrs=!reduction?"":std::string(", reduction_axis = 0 : i64, reduction_kind = \"")+reduction+
      (llvm::StringRef(reduction)=="max"?"\", reduction_seed_first = true":"\"");
  const auto source="module { func.func @stage(%x: "+xt+(secondInput?", %y: "+rt:"")+") -> "+ot+
      " attributes {ftlpu.vector_bf16_spill = "+(reduction?"false":"true")+
      (secondInput?", ftlpu.vector_independent_ports = true":"")+"} { %r = ftlpu.kernel.vector_alu %x, "+
      (secondInput?"%y":"%x")+" {kind = \""+kind+"\", use_immediate = "+(rhs?"false":"true")+
      ", immediate = "+literal+", reduce = "+(reduction?"true":"false")+reduceAttrs+
      (reduction && x.dtype=="f32"?", ftlpu.vector_require_fp32":"")+
      "} : ("+xt+", "+rt+") -> "+ot+" return %r : "+ot+" } }";
  return add(name,source,secondInput?std::vector<Tensor>{x,*rhs}:std::vector<Tensor>{x},{out})[0];
}

// Both operations retain FP32 results. The public vector chain selects
// compatible ALUs, removing a MEM round trip without moving BF16 boundaries.
Tensor flashBinaryThenUnary(const std::string &name, const Tensor &x, const Tensor &y,
    const std::string &binary, const std::string &unary) {
  Tensor out;out.shape=x.shape;out.dtype="f32";
  const auto ty=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  const auto xt=ty(x),yt=ty(y),ot=ty(out);
  const auto source="module { func.func @stage(%x: "+xt+", %y: "+yt+") -> "+ot+
      " attributes {ftlpu.vector_bf16_spill = true, ftlpu.vector_independent_ports = true} { "
      "%shift = ftlpu.kernel.vector_alu %x, %y {kind = \""+binary+"\", use_immediate = false, "
      "immediate = 0.0 : f32, reduce = false} : ("+xt+", "+yt+") -> "+ot+
      " %r = ftlpu.kernel.vector_alu %shift, %shift {kind = \""+unary+"\", use_immediate = true, "
      "immediate = 0.0 : f32, reduce = false} : ("+ot+", "+ot+") -> "+ot+
      " return %r : "+ot+" } }";
  return add(name,source,{x,y},{out})[0];
}

Tensor flashExpDifference(const std::string &name, const Tensor &x, const Tensor &y) {
  return flashBinaryThenUnary(name,x,y,"subtract","exp");
}

Tensor flashSumInverse(const std::string &name, const Tensor &x) {
  Tensor out;out.shape={1,x.shape[1]};out.dtype="f32";
  const auto ty=[&](const Tensor &t){std::string s;llvm::raw_string_ostream os(s);type(&context,t).print(os);return s;};
  const auto xt=ty(x),ot=ty(out);
  const auto source="module { func.func @stage(%x: "+xt+") -> "+ot+
      " attributes {ftlpu.vector_bf16_spill = false} { "
      "%sum = ftlpu.kernel.vector_alu %x, %x {kind = \"multiply\", use_immediate = true, "
      "immediate = 1.0 : f32, reduce = true, reduction_axis = 0 : i64, reduction_kind = \"add\"} : ("+xt+", "+xt+") -> "+ot+
      " %inverse = ftlpu.kernel.vector_alu %sum, %sum {kind = \"reciprocal\", use_immediate = true, "
      "immediate = 0.0 : f32, reduce = false} : ("+ot+", "+ot+") -> "+ot+
      " return %inverse : "+ot+" } }";
  return add(name,source,{x},{out})[0];
}

// A value-channel word shares one query's coefficient across all its lanes.
Tensor flashRowCoefficients(const std::string &name, Tensor x, I live, I tile,
                            const std::string &dtype="f32") {
  x.shape={2*tile,1};
  auto scalar=flashUnary(name,x,"multiply",1.f,false,false,dtype);
  V ids; for(I s=0;s<2;++s)for(I r=0;r<live;++r)ids.push_back(s*tile+r);
  return view(scalar,ids,{2*live,1});
}

Tensor lowerFlashAttention(const std::string &name, const Tensor &q,
    const Tensor &k, const Tensor &v, const Tensor &out,
    float scale, bool causal, I position, mlir::DenseF32ArrayAttr sinks={}) {
  // Keep the public row-major tensor interface at ingress. Otherwise repeated
  // MXM operand views turn one external Q/KV tensor into many pre-transposed
  // fixture bindings, which cannot be filled by runtime-selected DDR rows.
  // All slicing/transposes below are then ordinary compiler-owned transports.
  // A resident query can use the same per-request MXM row ownership as
  // external Q. Prove lane adjacency before choosing a word-only gather.
  // Keep the query alive once per pair across all heads and KV stripes.
  const auto residentPair=[&]() {
    if(q.external() || q.refs.empty() || q.dtype!="bf16" || q.shape.size()!=4 ||
       q.shape[1]!=1 || q.shape[0]%2 || q.shape[2]%32 || q.shape[3]%32 ||
       q.shape[3]<=32 || k.shape[2]!=1 || !policies.get("ftlpu.vxm_rne_boundaries") ||
       target.memory().bytes_per_word!=32 || target.throughput().mxm_rows!=32 ||
       target.throughput().mxm_weight_buffers<2 || !target.supports_mxm_weight_activation_overlap() ||
       q.shape[2]*(q.shape[3]/32)>target.memory().sram_depth_rows ||
       nativeFlashTileEligible(q,k,v,position)) return false;
    bool striped=false;
    for(I i=0;i<q.size();i+=32) {
      const auto ref=q.refs[i];
      if(ref.node<0 || !fc::plan::isAlignedChannelWord(q.refs,i,32)) return false;
      const auto &src=nodes[ref.node];
      if(src.partitionQueryIngress || src.outputs[ref.output].shape.size()!=2 ||
         src.outputs[ref.output].shape[1]%32) return false;
      if(src.gatheredFifo && src.mirroredJoin)continue;
      if(!src.module || ref.output>=I(src.out.size()) || !src.out[ref.output] ||
         text(src.out[ref.output],"kind")!="fp16_hemisphere_pair_planar")return false;
      striped=true;
    }
    return striped;
  }();
  if(q.external() || k.external() || v.external() || residentPair) {
    const auto retain=[&](Tensor x,const std::string& role) {
      if(!x.external())return x;
      const auto shape=x.shape;
      x.shape={shape[0]*shape[1],shape[2]*shape[3]};
      x=join(x,name+role);x.shape=shape;return x;
    };
    Tensor query;
    const I tile=target.throughput().mxm_rows;
    // Each decode request owns one contiguous head matrix. Store a
    // request pair in its consuming hemisphere order at C2C ingress.
    // This is a contiguous subrange of the original Q argument.
    if((residentPair || (q.external() && q.sourceContiguous)) && q.dtype=="bf16" && tile==32 &&
       q.shape[0]%2==0 && q.shape[1]==1 && k.shape[2]==1 && q.shape[2]%tile==0 &&
       q.shape[3]>tile && q.shape[3]%tile==0 &&
       q.shape[2]*(q.shape[3]/tile)<=target.memory().sram_depth_rows &&
       target.throughput().mxm_weight_buffers>=2 && target.supports_mxm_weight_activation_overlap() &&
       !nativeFlashTileEligible(q,k,v,position)) {
      auto rows=q;rows.shape={q.shape[0]*q.shape[2],q.shape[3]};
      std::vector<Tensor> pairs;
      for(I first=0;first<rows.shape[0];first+=2*q.shape[2]) {
        pairs.push_back(join(sliceRows(rows,first,2*q.shape[2]),
            name+".query_pair"+std::to_string(first/q.shape[2]),true));
        nodes.back().partitionQueryIngress=true;
      }
      query=concat(pairs);query.shape=q.shape;
    } else query=retain(q,".query_ingress");
    auto key=retain(k,".key_ingress");
    const bool same=k.external() && v.external() && k.constant==v.constant &&
        k.sourceOffset==v.sourceOffset && k.shape==v.shape && k.dtype==v.dtype && k.data==v.data;
    auto value=same?key:retain(v,".value_ingress");
    return lowerFlashAttention(name,query,key,value,out,scale,causal,position,sinks);
  }
  if(nativeFlashTileEligible(q,k,v,position))
    return lowerNativeFlashTile(name,q,k,v,out,scale,causal,position,sinks);
  const I firstNode=nodes.size();
  const I batch=q.shape[0], qt=q.shape[1], qh=q.shape[2], kd=q.shape[3];
  const I kt=k.shape[1], kh=k.shape[2], vd=v.shape[3], group=qh/kh;
  const I tile=target.throughput().mxm_rows;
  if(tile!=32) throw std::runtime_error("flash attention currently requires a 32-lane MXM target");
  const I groups=batch*kh, queryRows=qt*group;
  // A shared cache tile serves as the activation for KQ and the weight
  // operand for PV. Prove identity from tensor references, including order.
  const bool sameKv=kd>tile && kd==vd && k.shape==v.shape && !k.refs.empty() &&
      k.refs.size()==v.refs.size() && std::equal(k.refs.begin(),k.refs.end(),v.refs.begin(),
          [](const Ref &a,const Ref &b){return a.node==b.node && a.output==b.output && a.index==b.index;});
  std::vector<std::vector<Tensor>> grouped(groups);
  bool residentAttention=true;
  for(I pair=0;pair<groups;pair+=2) {
    // Query blocks revisit the same K/V tile. Retain its prepared planar
    // words, bounded by one mirrored slice-pair's capacity; tensor references
    // extend the real SRAM lifetime instead of reloading/repacking each time.
    const bool retainKv=2*((kt+tile-1)/tile)*tile*(kd+vd)/tile <= target.memory().sram_depth_rows;
    std::map<I,ActivationLhsTiles> sharedKeys;
    std::map<I,ActivationRhsTiles> sharedValues;
    std::map<I,Tensor> sharedKvRows;
    // A complete decode window fits in one resident reduction domain.
    // Keep score words across KQ tiles, then do one global softmax and
    // one FP32 MXM contraction per V column. Longer windows retain the
    // online recurrence with explicit partial-sum boundaries.
    const bool residentWindow=qt==1 && !causal && pair+1<groups &&
        queryRows%tile==0 && kt>tile && kt%tile==0 && kt<=1023 &&
        retainKv && sameKv && kt<=target.memory().words_per_bank/4 &&
        target.throughput().mxms_per_hemisphere==1 &&
        target.throughput().mxm_weight_buffers>=2 && target.supports_mxm_weight_activation_overlap() &&
        policies.get("ftlpu.vxm_rne_boundaries") && policies.get("ftlpu.vxm_output_each");
    // Per physical MXM, a raw BF16 tile uses Load, Dequant, Compute and
    // Backend. Keep whole pairs together; only durable, fully drained
    // boundaries may be selected by the device-task image writer.
    const auto overlap=policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
    const bool pipeline=residentWindow && sinks && (!overlap || overlap.getValue()) &&
        policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each").getValue() &&
        kd%tile==0 && vd%tile==0 && (kt/tile==2 || kt/tile==4);
    residentAttention &= pipeline;
    const I runsPerPair=pipeline ? 4*(queryRows/tile)*(kt/tile)*((kd+vd)/tile) : 0;
    const I pairsPerImage=runsPerPair ? ftlpu::kMxmProgramMaxRuns/runsPerPair : 0;
    const bool overlapPairs=pairsPerImage>1 && pair+3<groups &&
        ((pair/2+1)%pairsPerImage)!=0;
    ActivationRhsTiles windowValues;
    // The first accumulator is scaled once before adding the second PV.
    // The fixed VXM writes that scale to the opposite hemisphere. Give the
    // initial PV the reverse ownership so both addends meet there. Later
    // scale/add pairs have two crossings and preserve this alignment.
    // Keep the decision per group pair so shared V tiles have one physical
    // orientation across all query blocks, including causal prefix blocks.
    // When the last KV group has no partner, put two disjoint head tiles
    // for the same token on its two hemispheres. They share the causal
    // cutoff and KV data, while Q, head sinks and outputs stay independent.
    const bool pairHeads=pair+1==groups && group%(2*tile)==0;
    const bool reverseInitialPv=(pair+1<groups || pairHeads) && kt>tile && (!causal || position+qt>tile);
    for(I qr=0;qr<queryRows;qr+=pairHeads?2*tile:tile) {
      const I live=std::min<I>(tile,queryRows-qr);
      const auto queryRow=[&](I side,I r) {
        return qr+(pairHeads?side*tile:0)+std::min(r,live-1);
      };
      V qi;
      for(I side=0;side<2;++side) {
        const I g=std::min<I>(pair+side,groups-1), b=g/kh, h=g%kh;
        for(I r=0;r<tile;++r) {
          const I x=queryRow(side,r);
          for(I d=0;d<kd;++d) qi.push_back(((b*qt+x/group)*qh+h*group+x%group)*kd+d);
        }
      }
      const auto query=view(q,qi,{2,tile,kd});
      // The same prepared Q serves every KV tile in this query block.
      // Keep its lifetime explicit so the memory planner protects the home.
      ActivationRhsTiles sharedQuery;
      Tensor maximum, denominator, numerator, inverse;
      std::vector<Tensor> scoreTiles;
      Tensor sink;
      if(sinks) {
        std::vector<float> values;
        for(I side=0;side<2;++side) {
          const I h=std::min<I>(pair+side,groups-1)%kh;
          for(I r=0;r<tile;++r)
            values.push_back(sinks.asArrayRef()[h*group+queryRow(side,r)%group]);
        }
        sink=deltaConstant({1,2*tile},values);
      }
      for(I first=0;first<kt;first+=tile) {
        if(causal && first>position+(qr+live-1)/group) break;
        const auto prefix=name+".group"+std::to_string(pair)+".q"+
            std::to_string(qr)+".kv"+std::to_string(first);
        const I keys=std::min(tile,kt-first);
        V ki,vi; std::vector<float> mask;
        for(I side=0;side<2;++side) {
          const I g=std::min<I>(pair+side,groups-1), b=g/kh, h=g%kh;
          for(I r=0;r<tile;++r) {
            const I token=std::min<I>(first+r,kt-1);
            for(I d=0;d<kd;++d) ki.push_back(((b*kt+token)*kh+h)*kd+d);
            for(I d=0;d<vd;++d) vi.push_back(((b*kt+token)*kh+h)*vd+d);
          }
        }
        // K Q^T has the same dot products and reduction order as Q K^T.
        // Each packed word is already one key across 32 query rows.
        Tensor scoreType;scoreType.shape={2,tile,tile};scoreType.dtype="bf16";
        auto keyTile=view(k,ki,{2,tile,kd});
        auto valueTile=view(v,vi,{2,tile,vd});
        if(sameKv && retainKv && keys>1) {
          auto it=sharedKvRows.find(first);
          if(it==sharedKvRows.end()) {
            keyTile.shape={2*tile,kd};
            const auto head=keyTile.refs.front();
            bool direct=head.node>=0 && nodes[head.node].attentionCacheIngress &&
                head.output==0 && nodes[head.node].outputs[0].shape==keyTile.shape;
            for(I i=0;direct && i<keyTile.size();++i) {
              const auto ref=keyTile.refs[i];
              direct=ref.node==head.node && ref.output==0 && ref.index==i;
            }
            auto physical=direct?keyTile:join(keyTile,prefix+".kv_rows",true);
            if (!direct) nodes.back().pairedMatrixRows=true;
            if(!direct && first==0 && keys==tile && qt==1 && kh==1 && pair+1<groups)
              nodes.back().attentionKeyPrefix=true;
            physical.shape={2,tile,kd};
            it=sharedKvRows.emplace(first,std::move(physical)).first;
          }
          keyTile=valueTile=it->second;
        }
        auto dots=lowerActivationBatchMatmul(prefix+".kqt",keyTile,
            query,scoreType,true,retainKv?&sharedKeys[first]:nullptr,&sharedQuery,true,
            false,false,residentWindow);
        V timeOrder;
        for(I t=0;t<keys;++t)for(I side=0;side<2;++side)for(I r=0;r<tile;++r) {
          timeOrder.push_back((side*tile+t)*tile+r);
          const I queryToken=queryRow(side,r)/group;
          mask.push_back(!causal || first+t<=position+queryToken?0.f:-1.e30f);
        }
        auto scores=view(dots,timeOrder,{keys,2*tile});
        if(residentWindow) {
          // Materialize one scaled window shared by max and shift-exp.
          // Assembling the scaled tiles twice would duplicate both reads.
          scoreTiles.push_back(std::move(scores));
          if(first+tile<kt) continue;
          scores=concat(scoreTiles);
        }
        auto score=flashTimeOp(prefix+".scale",scores,"multiply","bf16",nullptr,scale);
        if(llvm::any_of(mask,[](float x){return x!=0.f;})) {
          const auto m=deltaConstant(score.shape,mask);
          score=flashTimeOp(prefix+".mask",score,"add","bf16",&m);
        }
        const bool update=first && !residentWindow;
        // Each time-major column is one independent group of queries.
        // scale -> max and scale -> shift have a common reader. The result
        // of shift is read on the opposite side by both sum and conversion.
        const auto pairColumns=[&](I reader,bool mirror) {
          if(!residentWindow || !sinks) return;
          auto &node=nodes.back();
          node.pairedColumnReader=reader;
          node.replicateColumns=mirror;
          node.function->setAttr("ftlpu.paired_column_reader",mlir::IntegerAttr::get(
              mlir::IntegerType::get(&context,64),reader));
        };
        pairColumns(0,false);
        auto blockMax=flashTimeOp(prefix+".row_max",score,"multiply","f32",nullptr,1.f,"max");
        pairColumns(1,true);
        auto nextMax=update?flashTimeOp(prefix+".max_update",maximum,"max","f32",&blockMax):blockMax;
        if(!update && sinks)nextMax=flashTimeOp(prefix+".sink_max",nextMax,"max","f32",&sink);
        auto probability=flashExpDifference(prefix+".shift_exp",score,nextMax);
        pairColumns(1,false);
        // A one-key tile already is its FP32 column sum; reuse the producer.
        const bool singleBlock=first==0 && (first+tile>=kt ||
            (causal && first+tile>position+(qr+live-1)/group));
        Tensor blockSum;
        if(singleBlock && keys>1 && !sinks)
          inverse=flashSumInverse(prefix+".row_sum_inverse",probability);
        else blockSum=keys==1?probability:
            flashTimeOp(prefix+".row_sum",probability,"multiply","f32",nullptr,1.f,"add");
        pairColumns(0,true);
        if(!update && sinks) {
          auto sinkProbability=flashExpDifference(prefix+".sink_exp",sink,nextMax);
          blockSum=flashTimeOp(prefix+".sink_sum",blockSum,"add","f32",&sinkProbability);
        }
        Tensor product;
        if (keys == 1) {
          // A single key contributes the outer product P[:,0] * V[0,:].
          // Round P once here, at the same BF16 boundary used by the MXM.
          auto coefficients=flashRowCoefficients(prefix+".pv.probability_rows",probability,live,tile,"bf16");
          // Materialize each key's V row once per hemisphere. READ3D
          // repeats that address for the query rows; no expanded V matrix.
          V uniqueRows;
          for(I side=0;side<2;++side)
            uniqueRows.insert(uniqueRows.end(),vi.begin()+side*tile*vd,vi.begin()+side*tile*vd+vd);
          auto values=join(view(v,uniqueRows,{2,vd}),prefix+".pv.values",true);
          V valueRows;
          for(I side=0;side<2;++side)for(I r=0;r<live;++r)
            for(I d=0;d<vd;++d)valueRows.push_back(side*vd+d);
          product=flashBinary(prefix+".pv.outer",view(values,valueRows,{2*live,vd}),coefficients,
                              "multiply","f32",true);
        } else {
          auto packed=flashTimeOp(prefix+".probability_bf16",probability,"multiply","bf16",nullptr,1.f);
          pairColumns(0,true);
          if(keys<tile) {
            // Only PV needs padding; do not feed padded keys into m or l.
            auto zero=flashTimeOp(prefix+".zero_probability",sliceRows(packed,0,1),"multiply","bf16",nullptr,0.f);
            V indices;for(I t=keys;t<tile;++t)for(I c=0;c<2*tile;++c)indices.push_back(c);
            packed=concat({packed,view(zero,indices,{tile-keys,2*tile})});
          }
          Tensor productType;productType.shape={2,live,vd};productType.dtype="f32";
          if(residentWindow) {
            V order;
            std::vector<Tensor> values;
            for(I s=0;s<2;++s) {
              for(I r=0;r<tile;++r)for(I t=0;t<kt;++t)
                order.push_back(t*2*tile+s*tile+r);
              for(const auto &entry:sharedKvRows) {
                auto rows=entry.second;rows.shape={2*tile,vd};
                values.push_back(sliceRows(rows,s*tile,tile));
              }
            }
            // Expose V columns to the same native weight-column planner
            // as Q. The shared RHS keeps this transpose across head tiles.
            V columns;
            for(I s=0;s<2;++s)for(I d=0;d<vd;++d)for(I t=0;t<kt;++t)
              columns.push_back((s*kt+t)*vd+d);
            auto window=view(concat(values),columns,{2,vd,kt});
            ActivationLhsTiles probabilities;
            product=lowerActivationBatchMatmul(prefix+".pv",view(packed,order,{2,tile,kt}),
                window,productType,true,&probabilities,&windowValues,true);
          } else {
            V pt; for(I s=0;s<2;++s)for(I key=0;key<tile;++key)for(I row=0;row<tile;++row)
              pt.push_back(key*2*tile+s*tile+row);
            product=lowerTimeMajorProbabilityValue(prefix+".pv",view(packed,pt,{2,tile,tile}),
                valueTile,live,productType,retainKv?&sharedValues[first]:nullptr,
                reverseInitialPv && first==0);
          }
          product.shape={2*live,vd};
        }
        if(update) {
          auto alpha=flashExpDifference(prefix+".rescale",maximum,nextMax);
          denominator=flashTimeOp(prefix+".denominator_scale",denominator,"multiply","f32",&alpha);
          const bool last=first+tile>=kt || (causal && first+tile>position+(qr+live-1)/group);
          if(last)
            inverse=flashBinaryThenUnary(prefix+".denominator_normalizer",denominator,blockSum,"add","reciprocal");
          else
            denominator=flashTimeOp(prefix+".denominator_add",denominator,"add","f32",&blockSum);
          // Four FP32 byte planes retain independent value channels in the
          // lanes. Only alpha is broadcast across a 32-channel word.
          numerator=flashBinary(prefix+".numerator_scale",numerator,flashRowCoefficients(prefix+".alpha_rows",alpha,live,tile),"multiply","f32",true);
          numerator=flashBinary(prefix+".numerator_add",numerator,product,"add","f32",true);
        } else { denominator=blockSum; numerator=product; }
        maximum=nextMax;
        // Independent inverse and coefficient packing can occupy the PV
        // window. The normalized result still depends on every FP32 column.
        // Keep the terminal PV cut as well: the following pair's MEM
        // preparation can extend back across the normalization marker.
        if(!pipeline || !pairsPerImage || (!overlapPairs && qr+tile>=queryRows))
          nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
      }
      const auto prefix=name+".group"+std::to_string(pair)+".q"+std::to_string(qr);
      if(inverse.shape.empty())inverse=flashTimeOp(prefix+".inverse",denominator,"reciprocal","f32");
      // Normalize in the same value-lane layout and write final BF16 words
      // directly. This also applies when a single KV tile supplied U.
      auto result=flashBinary(prefix+".normalize",numerator,flashRowCoefficients(prefix+".inverse_rows",inverse,live,tile),"multiply","bf16",true);
      // Reserve the reload point at the last head of a complete image.
      // Otherwise independent KV gathers may start under the context tail.
      if(!residentWindow || (qr+tile>=queryRows && !overlapPairs))
        nodes.back().function->setAttr("ftlpu.imem_drain_after",mlir::UnitAttr::get(&context));
      const I liveSides=pairHeads?2:std::min<I>(2,groups-pair);
      for(I side=0;side<liveSides;++side)
        grouped[pair+(pairHeads?0:side)].push_back(sliceRows(result,side*live,live));
    }
  }
  std::vector<Tensor> matrices;for(auto &parts:grouped)matrices.push_back(concat(parts));
  auto groupedOutput=concat(matrices); V order;
  for(I b=0;b<batch;++b)for(I t=0;t<qt;++t)for(I h=0;h<qh;++h)for(I d=0;d<vd;++d)
    order.push_back(((b*kh+h/group)*queryRows+t*group+h%group)*vd+d);
  for(I ni=firstNode;ni<I(nodes.size());++ni)
    if(nodes[ni].module)
      nodes[ni].function->setAttr("ftlpu.tight_serial_schedule",mlir::UnitAttr::get(&context));
  if(residentAttention)
    for(I ni=firstNode;ni<I(nodes.size());++ni)nodes[ni].residentAttention=true;
  return view(groupedOutput,order,out.shape);
}
