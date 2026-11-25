// A FIFO consumes one physical matrix. Repeating its final source row
// defines padding in every output word. A zero row is used on one side of
// a ragged reduction so padded lanes contribute exactly zero.
std::map<std::pair<std::string,I>,Tensor> attentionZeroRows;
Tensor paddedWordTranspose(const std::string &name, Tensor matrix, bool zeroPad) {
  const I word=target.memory().bytes_per_word, cols=matrix.shape[1];
  if (zeroPad && matrix.shape[0]<word) {
    auto key=std::make_pair(matrix.dtype,cols);
    if (!attentionZeroRows.count(key)) {
      Tensor zero; zero.constant=deltaConstantId++; zero.shape={1,cols}; zero.dtype=matrix.dtype;
      zero.data.resize(cols*zero.bytes(),0);
      attentionZeroRows[key]=join(zero,name+".zeros",true);
    }
    if (matrix.dtype=="bf16") {
      Node node; node.name=name; node.zeroPaddedFifo=true;
      node.inputs={matrix,attentionZeroRows.at(key)};
      auto result=output(nodes.size(),0,{cols,word},matrix.dtype);
      node.outputs={result}; nodes.push_back(std::move(node));
      return result;
    }
    matrix=join(concat({matrix,attentionZeroRows.at(key)}),name+".with_zero",true);
  }
  V order;order.reserve(cols*word);
  for (I c=0; c<cols; ++c)
    for (I r=0; r<word; ++r) order.push_back(std::min(matrix.shape[0]-1,r)*cols+c);
  return join(view(matrix,order,{cols,word}),name,true);
}

Tensor wideProduct(const std::string &name,const std::vector<Tensor> &a,
                   const std::vector<Tensor> &b,const std::string &dtype) {
  Node node; node.name=name; node.planarBf16Product=true;
  for (size_t k=0; k<a.size(); ++k) {
    node.inputs.push_back(a[k]); node.inputs.push_back(b[k]);
  }
  auto product=output(nodes.size(),0,{a[0].shape[0],b[0].shape[0]},dtype);
  node.outputs={product};nodes.push_back(std::move(node));return product;
}

Tensor lowerWideBf16Attention(const std::string &name,Tensor q,Tensor k,Tensor v,
                              const Tensor &out,float scale) {
  const I word=target.memory().bytes_per_word;
  const I batch=q.shape[0],qt=q.shape[1],heads=q.shape[2],dk=q.shape[3],
          kt=k.shape[1],kvHeads=k.shape[2],dv=v.shape[3];
  if (word!=target.throughput().mxm_rows ||
      target.streams().streams_per_direction<28)
    throw std::runtime_error("BF16 attention requires matching FIFO and MXM widths and two WS input streams");
  mlir::NamedAttrList attr(policies);
  attr.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  // A multiword head may need compute iMEM reloads even with all inputs
  // resident. Select the drain-aware link protocol independently of C2C paging.
  if ((dk>word || dv>word) && target.icu_memory().common_barrier_encoding_version==1 &&
      target.icu_memory().common_barrier_capacity>0)
    attr.set("ftlpu.common_barrier_protocol",mlir::BoolAttr::get(&context,true));
  policies=attr.getDictionary(&context);
  using Pages=std::vector<std::vector<Tensor>>;
  auto featurePages=[&](const std::string &label,Tensor x,I batchIndex,bool padTokens) {
    const I tokens=x.shape[1],width=x.shape[2]*x.shape[3];
    x.shape={batch*tokens,width};Pages pages;
    for (I t=0; t<tokens; t+=word) {
      const I rows=std::min(word,tokens-t);
      std::vector<Tensor> columns;
      for (I c=0; c<width; c+=word) {
        const auto part=label+".t"+std::to_string(t)+".c"+std::to_string(c);
        auto tile=join(sliceColumns(sliceRows(x,batchIndex*tokens+t,rows),c,std::min(word,width-c)),part+".rows",true);
        auto features=padTokens?paddedWordTranspose(part,tile,false):
            transposeRectangle(part,tile,0,rows,0,tile.shape[1]);
        if (features.dtype=="f32") features=mhcUnary(part+".bf16",features,"multiply",1.f,"bf16");
        columns.push_back(features);
      }
      pages.push_back(std::move(columns));
    }
    return pages;
  };
  auto headRows=[&](const std::vector<Tensor> &pages,I start,I width,const std::string &label) {
    std::vector<Tensor> parts;
    for (I i=start; i<start+width;) {
      const I c=i%word, n=std::min(start+width-i,word-c);
      parts.push_back(sliceRows(pages.at(i/word),c,n));i+=n;
    }
    return join(concat(parts),label,true);
  };
  std::vector<Tensor> batches;
  for (I b=0; b<batch; ++b) {
    const auto prefix=name+".b"+std::to_string(b);
    auto queries=featurePages(prefix+".query",q,b,false);
    auto keys=featurePages(prefix+".key",k,b,false);
    auto values=featurePages(prefix+".value",v,b,true);
    std::vector<std::vector<Tensor>> outputHeads(queries.size());
    for (I h=0; h<heads; ++h) {
      const I kv=h/(heads/kvHeads);
      auto head=prefix+".h"+std::to_string(h);
      // QK reduces across feature words, PV reduces across token words.
      Pages keyWords(keys.size()),valueWords((dv+word-1)/word);
      auto featureName=[&](const std::string &prefix,I offset,I width) {
        return width<=word?prefix:prefix+".f"+std::to_string(offset);
      };
      for (I t=0; t<I(keys.size()); ++t) {
        auto tile=head+".kv"+std::to_string(t);
        for (I f=0; f<dk; f+=word) {
          auto kPart=headRows(keys[t],kv*dk+f,std::min(word,dk-f),featureName(tile+".k",f,dk));
          keyWords[t].push_back(paddedWordTranspose(featureName(tile+".weights",f,dk),kPart,true));
        }
        for (I f=0; f<dv; f+=word)
          valueWords[f/word].push_back(headRows(values[t],kv*dv+f,std::min(word,dv-f),featureName(tile+".v",f,dv)));
      }
      for (I t=0; t<I(queries.size()); ++t) {
        auto tile=head+".q"+std::to_string(t);
        std::vector<Tensor> queryWords;
        for (I f=0; f<dk; f+=word) {
          auto part=headRows(queries[t],h*dk+f,std::min(word,dk-f),featureName(tile+".q",f,dk));
          queryWords.push_back(paddedWordTranspose(featureName(tile+".activation",f,dk),part,false));
        }
        std::vector<Tensor> scores,prob;
        for (I j=0; j<I(keyWords.size()); ++j)
          scores.push_back(wideProduct(tile+".qk"+std::to_string(j),queryWords,keyWords[j],"f32"));
        lowerPlanarRowSoftmax(tile+".softmax",concat(scores,1),scale,&prob);
        std::vector<Tensor> contextParts;
        for (I f=0; f<dv; f+=word) {
          auto context=wideProduct(featureName(tile+".pv",f,dv),prob,valueWords[f/word],out.dtype);
          contextParts.push_back(transposeRectangle(featureName(tile+".context_features",f,dv),context,
                                                    0,context.shape[0],0,context.shape[1]));
        }
        outputHeads[t].push_back(contextParts.size()==1?contextParts.front():concat(contextParts));
      }
    }
    std::vector<Tensor> rows;
    for (I t=0; t<I(queries.size()); ++t) {
      std::vector<Tensor> columns;
      for (I c=0; c<heads*dv; c+=word) {
        const I n=std::min(word,heads*dv-c);
        std::vector<Tensor> features;
        for (I i=c; i<c+n;) {
          const I count=std::min(c+n-i,dv-i%dv);
          features.push_back(sliceRows(outputHeads[t].at(i/dv),i%dv,count));i+=count;
        }
        auto part=prefix+".output.t"+std::to_string(t)+".c"+std::to_string(c);
        auto packed=join(concat(features),part+".features",true);
        columns.push_back(transposeRectangle(part,packed,0,n,0,packed.shape[1]));
      }
      rows.push_back(concat(columns,1));
    }
    batches.push_back(concat(rows));
  }
  auto result=concat(batches);result.shape=out.shape;return result;
}
