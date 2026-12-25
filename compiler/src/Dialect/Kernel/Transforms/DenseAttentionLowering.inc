// Included in Planner. Preserve the native dense attention subgraph as one
// scheduling unit per independent request; batching never aliases KV state.
Tensor lowerDenseAttention(const std::string &name, const Tensor &query,
    const Tensor &key, const Tensor &value, const Tensor &output,
    float scale, bool causal, I position,
    mlir::DenseF32ArrayAttr sinks = {}, I window = 0, I liveQueries = 0,
    I globalPrefixStride = 0) {
  const I batches=query.shape[0], tokens=query.shape[1], heads=query.shape[2];
  const I width=query.shape[3], kvTokens=key.shape[1], kvHeads=key.shape[2];
  if(std::getenv("FTLPU_GRAPH_PROGRESS")) llvm::errs()<<"native dense attention: D="<<width<<" heads="<<heads<<" sinks="<<(sinks?sinks.size():0)<<"\n";
  const I tile=target.throughput().mxm_rows;
  // Cold prefill with two causal KV sources. The logical table consists of
  // local rows followed by one global row per completed compression group.
  // Keep the entire table resident once; query-specific selections are views
  // of these producers. Preserve the local-then-global online reduction order.
  if(globalPrefixStride) {
    if(globalPrefixStride<1 || !causal || position!=0 || window<=0 ||
       batches!=1 || kvHeads!=1 || kvTokens!=tokens+tokens/globalPrefixStride)
      throw std::runtime_error("global_prefix_stride requires a cold single-request local/global causal KV table");
    const auto resident=[&](Tensor t,const std::string &label) {
      t.shape={kvTokens,width};
      return t.external()?join(t,name+label):t;
    };
    const auto keys=resident(key,".shared_key");
    const bool tied=key.external() && value.external() && key.constant==value.constant &&
        key.sourceOffset==value.sourceOffset && key.sourceView==value.sourceView && key.data==value.data;
    const auto values=tied?keys:resident(value,".shared_value");
    std::vector<Tensor> contexts;
    for(I token=0;token<tokens;++token) {
      const I begin=std::max<I>(0,token+1-window);
      const I local=token+1-begin, global=(token+1)/globalPrefixStride;
      auto indices=range(local*width,begin*width);
      const auto suffix=range(global*width,tokens*width);
      indices.insert(indices.end(),suffix.begin(),suffix.end());
      const V shape={1,local+global,1,width};
      auto k=view(keys,indices,shape), v=tied?k:view(values,indices,shape);
      auto q=view(query,range(heads*width,token*heads*width),{1,1,heads,width});
      auto o=output;o.shape=q.shape;
      auto context=lowerFlashAttention(name+".token"+std::to_string(token),q,k,v,o,scale,false,0,sinks);
      context.shape={1,heads*width};
      contexts.push_back(std::move(context));
    }
    auto result=concat(contexts);result.shape=output.shape;return result;
  }
  if (tile>32)
    return lowerWideBf16Attention(name,query,key,value,output,scale,causal,position,true,sinks,window);
  const bool partialWindowTile = tile == 32 && causal && window > 0 &&
      tokens > 1 && tokens % tile != 0;
  if(tile!=32 || (tokens!=1 && tokens%tile && !partialWindowTile) || position%tile ||
      (width!=32 && width!=64 && width!=128 && width!=256 && width!=512))
    throw std::runtime_error("native dense attention supports Tq=1 or 32-aligned Tq, aligned positions, head width 32/64/128/256/512");
  if(window && (position+tokens>window || partialWindowTile)) {
    // Exact bounded-window fallback using the existing attention core.
    // Each query sees only its causal KV interval, so no extra mask ISA or
    // host-side attention computation is required. RoPE positions remain
    // those of the original producers; these are immutable address views.
    const auto retain=[&](Tensor tensor,const std::string &label) {
      if(!tensor.external())return tensor;
      tensor.shape={tensor.shape[0]*tensor.shape[1],tensor.shape[2]*tensor.shape[3]};
      return join(tensor,name+label);
    };
    auto residentQ=retain(query,".window_query");
    auto residentK=retain(key,".window_key");
    const bool sameKV=key.external() && value.external() && key.constant==value.constant &&
        key.sourceOffset==value.sourceOffset && key.shape==value.shape &&
        key.dtype==value.dtype && key.data==value.data;
    auto residentV=sameKV?residentK:retain(value,".window_value");
    std::vector<Tensor> rows;
    // Before the first eviction, the ordinary causal core already expresses
    // the exact window. Preserve its aligned batched work instead of issuing
    // one core invocation per query throughout the whole prefill.
    const I beforeEviction=std::min(tokens,std::max<I>(0,window-position));
    const I prefix=causal?beforeEviction:beforeEviction/tile*tile;
    for(I batch=0;batch<batches;++batch) {
      for(I first=0;first<prefix;first+=tile) {
        // Each M tile has its own result lifetime. A later window query must
        // not pin the entire pre-eviction context while output projection
        // waits for all tokens of its input.
        const I count=std::min<I>(tile,prefix-first);
        const I rowWidth=heads*width;
        auto qRows=range(count*rowWidth,(batch*tokens+first)*rowWidth);
        if(count<tile) {
          // Fill inactive query lanes with an address view of the last real row.
          // Valid query lanes are independent; never insert dummy keys into softmax.
          const auto last=range(rowWidth,(batch*tokens+first+count-1)*rowWidth);
          for(I row=count;row<tile;++row)qRows.insert(qRows.end(),last.begin(),last.end());
        }
        auto q=view(residentQ,qRows,{1,tile,heads,width});
        const I end=std::min<I>(kvTokens,position+first+count);
        auto k=view(residentK,range(end*kvHeads*width,batch*kvTokens*kvHeads*width),{1,end,kvHeads,width});
        auto v=view(residentV,range(end*kvHeads*width,batch*kvTokens*kvHeads*width),k.shape);
        auto o=output;o.shape=q.shape;
        auto result=lowerDenseAttention(name+".prefix"+std::to_string(batch)+"_"+std::to_string(first),q,k,v,o,
            scale,causal,position+first,sinks,0,count);
        result.shape={tile,rowWidth};
        if(count<tile)result=view(result,range(count*rowWidth),{count,rowWidth});
        rows.push_back(result);
      }
      for(I token=prefix;token<tokens;++token) {
        const I absolute=position+token;
        const I begin=std::max<I>(0,absolute-window+1);
        const I end=std::min<I>(kvTokens,absolute+1);
        if(end<=begin)throw std::runtime_error("SWA query has no resident keys in its window");
        auto q=view(residentQ,range(heads*width,(batch*tokens+token)*heads*width),{1,1,heads,width});
        auto k=view(residentK,range((end-begin)*kvHeads*width,(batch*kvTokens+begin)*kvHeads*width),{1,end-begin,kvHeads,width});
        auto v=view(residentV,range((end-begin)*kvHeads*width,(batch*kvTokens+begin)*kvHeads*width),k.shape);
        auto o=output;o.shape=q.shape;
        auto result=lowerDenseAttention(name+".window"+std::to_string(batch)+"_"+std::to_string(token),
            q,k,v,o,scale,false,0,sinks,0);
        result.shape={1,heads*width};rows.push_back(result);
      }
    }
    auto result=concat(rows);result.shape=output.shape;return result;
  }
  // Keep the same ordered reduction as the decode path. The query
  // padding above is an SSA view and must never extend the key prefix.
  return lowerFlashAttention(name,query,key,value,output,scale,causal,position,sinks);
}
