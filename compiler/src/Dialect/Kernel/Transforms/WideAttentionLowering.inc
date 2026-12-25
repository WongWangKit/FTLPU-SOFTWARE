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
      auto result=planarGatherTranspose(name,std::move(matrix),word,true);
      nodes.back().inputs.push_back(attentionZeroRows.at(key));
      return result;
    }
    matrix=join(concat({matrix,attentionZeroRows.at(key)}),name+".with_zero",true);
  }
  if (matrix.dtype=="bf16" && matrix.shape[0]<=word && cols<=word)
    return planarGatherTranspose(name,std::move(matrix),word,true);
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
                              const Tensor &out,float scale,bool causal,I position,
                              bool flash=false,mlir::DenseF32ArrayAttr sinks={},I window=0) {
  const I word=target.memory().bytes_per_word;
  const I batch=q.shape[0],qt=q.shape[1],heads=q.shape[2],dk=q.shape[3],
          kt=k.shape[1],kvHeads=k.shape[2],dv=v.shape[3];
  if (flash && (q.dtype!="bf16" || k.dtype!="bf16" || v.dtype!="bf16" ||
                (sinks && sinks.size()!=heads) || (window && !causal) || !(scale>0)))
    throw std::runtime_error("wide Flash needs BF16 Q/K/V, positive scale and per-head sinks");
  // V features are read by both hemispheres when independent short heads
  // share a wave. The FIFO already supports tapping the one result stream.
  const bool mirrorValues=mxmBufferOverlap && heads>1 && kt<=word && qt<=word;
  if (word!=target.throughput().mxm_rows ||
      target.streams().streams_per_direction<28)
    throw std::runtime_error("BF16 attention requires matching FIFO and MXM widths and two WS input streams");
  // At the first QK/softmax boundary all scores are live in east SRAM.
  // A second query tile reuses every mirrored, word-padded K and V operand.
  // Check this necessary bound before expanding a quadratic schedule.
  if (qt>word) {
    const auto &mem=target.memory();
    const I keyWords=kt*((dk+word-1)/word)*2;
    const I valueWords=((kt+word-1)/word)*dv*2;
    const I scoreWords=kt*4; // word queries, kt FP32 scores per query
    const I available=mem.slices_per_hemisphere*mem.banks_per_slice*
                      std::min(mem.words_per_bank,mem.sram_depth_rows);
    if (keyWords+valueWords+scoreWords>available)
      throw std::runtime_error("resident BF16 attention exceeds east MEM before softmax: K="+
          std::to_string(keyWords*word)+" V="+std::to_string(valueWords*word)+
          " scores>="+std::to_string(scoreWords*word)+" available="+std::to_string(available*word)+
          " bytes; this schedule requires streamed KV tiles");
  }
  mlir::NamedAttrList attr(policies);
  attr.set("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
  // Even a single key word has independent SXM and NVX1 stores.
  // A MEM-only QCTL image cannot represent their synchronization.
  if (target.icu_memory().common_barrier_encoding_version==1 &&
      target.icu_memory().common_barrier_capacity>0)
    attr.set("ftlpu.common_barrier_protocol",mlir::BoolAttr::get(&context,true));
  policies=attr.getDictionary(&context);
  using Pages=std::vector<std::vector<Tensor>>;
  auto featurePages=[&](const std::string &label,Tensor x,I batchIndex,bool padTokens) {
    const I tokens=x.shape[1],headCount=x.shape[2],headWidth=x.shape[3],width=headCount*headWidth;
    // Consecutive heads go east, west, then to the next local MXM. Route
    // the existing FIFO output beats to separate slice pairs for those
    // local readers. GQA peers sharing one KV head keep its original home.
    const I localSpan=mirrorValues && padTokens && heads==headCount &&
        target.throughput().mxms_per_hemisphere>1?target.memory().hemispheres*headWidth:0;
    x.shape={batch*tokens,width};Pages pages;
    // A producer can place each head in a separate planar word. Read those
    // rows into the FIFO directly before joining features across head boundaries.
    bool headWords=x.dtype=="bf16" && !x.external() && headCount>1 && headWidth<word;
    for (I i=batchIndex*tokens*width;headWords && i<(batchIndex+1)*tokens*width;i+=headWidth) {
      const auto first=x.refs[i],last=x.refs[i+headWidth-1];
      if (first.node<0) {headWords=false;break;}
      const auto &src=nodes[first.node].outputs[first.output];
      headWords=src.shape.size()==2 && src.shape[1]==headWidth && first.index%headWidth==0 &&
                last.node==first.node && last.output==first.output && last.index==first.index+headWidth-1;
    }
    for (I t=0; t<tokens; t+=word) {
      const I rows=std::min(word,tokens-t);
      std::vector<Tensor> columns;
      if (headWords) {
        std::vector<Tensor> heads;
        auto tokenRows=sliceRows(x,batchIndex*tokens+t,rows);
        for (I h=0;h<headCount;++h) {
          auto part=sliceColumns(tokenRows,h*headWidth,headWidth);
          heads.push_back(planarGatherTranspose(label+".t"+std::to_string(t)+".head"+std::to_string(h),
                                                std::move(part),padTokens?word:rows,!padTokens || mirrorValues,
                                                localSpan,h*headWidth));
        }
        auto features=concat(heads);
        for (I c=0;c<width;c+=word) columns.push_back(sliceRows(features,c,std::min(word,width-c)));
        pages.push_back(std::move(columns));
        continue;
      }
      for (I c=0; c<width; c+=word) {
        const auto part=label+".t"+std::to_string(t)+".c"+std::to_string(c);
        auto tile=sliceColumns(sliceRows(x,batchIndex*tokens+t,rows),c,std::min(word,width-c));
        // The gathered FIFO resolves resident BF16 row homes per beat; an
        // external tensor still needs a binding before its first capture.
        // Compact rotary already captured each token-major column tile
        // in one mirrored FIFO output. Keep its full view for the next
        // FIFO, including a short last column tile. Padding of individual
        // reduction heads is still decided by paddedWordTranspose.
        bool residentRows=padTokens && tile.dtype=="bf16" && !tile.external();
        if (!padTokens && tile.dtype=="bf16" && !tile.external() && !tile.refs.empty()) {
          const auto ref=tile.refs.front();
          if (ref.node>=0 && ref.index==0 && tile.refs.isWholeProducer(ref,tile.size())) {
            const auto &writer=nodes.at(ref.node);
            residentRows=writer.gatheredFifo && writer.mirroredJoin &&
                         writer.outputs.at(ref.output).shape==tile.shape;
          }
        }
        if (!residentRows)
          tile=join(std::move(tile),part+".rows",true);
        auto features=padTokens && tile.dtype=="bf16"?planarGatherTranspose(part,tile,word,mirrorValues,localSpan,c):
                      padTokens?paddedWordTranspose(part,tile,false):
                      tile.dtype=="bf16"?planarGatherTranspose(part,tile,rows,true):
                      transposeRectangle(part,tile,0,rows,0,tile.shape[1]);
        if (features.dtype=="f32") features=planarImmediate(part+".bf16",features,"multiply",1.f,"bf16");
        columns.push_back(features);
      }
      pages.push_back(std::move(columns));
    }
    return pages;
  };
  auto headRows=[&](const std::vector<Tensor> &pages,I start,I width,const std::string &label,bool viewOnly=false) {
    std::vector<Tensor> parts;
    for (I i=start; i<start+width;) {
      const I c=i%word, n=std::min(start+width-i,word-c);
      parts.push_back(sliceRows(pages.at(i/word),c,n));i+=n;
    }
    auto result=concat(parts);
    return viewOnly?result:join(std::move(result),label,true);
  };
  // Only widen a logical head when its producer established the padding.
  // Arbitrary row-aligned activations can have live data past the head.
  auto hasReductionWords=[&](const Tensor &x) {
    const I width=x.shape.back();
    if (x.external() || x.dtype!="bf16" || width>word || x.refs.empty()) return false;
    for (I i=0;i<x.size();i+=width) {
      const auto r=x.refs[i];
      if (r.node<0 || r.index%word) return false;
      const auto &n=nodes[r.node];
      const auto &src=n.outputs[r.output];
      if (src.shape.size()!=2 || src.shape[1]!=word ||
          (width!=word && !(n.gatheredFifo && n.inputs.size()==2 && n.inputs[0].shape[0]==width))) return false;
      for (I c=1;c<width;++c) {
        const auto next=x.refs[i+c];
        if (next.node!=r.node || next.output!=r.output || next.index!=r.index+c) return false;
      }
    }
    return true;
  };
  auto reductionRows=[&](const Tensor &x,I batch,I head,I t) {
    const I seq=x.shape[1],count=std::min(word,seq-t),width=x.shape[3];
    Tensor rows;rows.shape={count,word};rows.dtype=x.dtype;
    for (I i=0;i<count;++i) {
      const auto r=x.refs[((batch*seq+t+i)*x.shape[2]+head)*width];
      rows.refs.append(nodes[r.node].outputs[r.output].refs,r.index,word);
    }
    return rows;
  };
  const bool directQ=hasReductionWords(q),directK=hasReductionWords(k);
  // Each score tile has the same causal frontier for every head and batch.
  // Keep a single planar mask per distinct frontier, in the MXM output order.
  std::map<std::tuple<I,I,I,bool>,Tensor> causalMasks;
  auto maskScores=[&](const std::string &label,Tensor score,I queryTile,I keyTile,bool keyMajor) {
    const I keyStart=keyTile*word, queryStart=queryTile*word;
    const I keys=score.shape[keyMajor?0:1], queries=score.shape[keyMajor?1:0];
    if (!causal || (keyStart+keys-1-queryStart<=position &&
                    (!window || position+queryStart+queries-1-keyStart<window))) return score;
    const I frontier=std::max(-queries,position+queryStart-keyStart);
    const auto key=std::make_tuple(frontier,queries,keys,keyMajor);
    auto &mask=causalMasks[key];
    if (mask.shape.empty()) {
      std::vector<float> values(queries*keys,0.f);
      for (I row=0;row<queries;++row)
        for (I col=0;col<keys;++col)
          if (col>frontier+row || (window && col<=frontier+row-window))
            values[keyMajor?col*queries+row:row*keys+col]=-1.e30f;
      mask=join(deltaConstant(score.shape,values),label+".mask_words",true);
    }
    return planarAlu(label+".causal",score,mask,"add");
  };
  const I firstAttentionNode=nodes.size();
  std::vector<Tensor> batches;
  for (I b=0; b<batch; ++b) {
    const auto prefix=name+".b"+std::to_string(b);
    auto queries=directQ?Pages{}:featurePages(prefix+".query",q,b,false);
    auto keys=directK?Pages{}:featurePages(prefix+".key",k,b,false);
    auto values=featurePages(prefix+".value",v,b,true);
    const I queryTiles=(qt+word-1)/word,keyTiles=(kt+word-1)/word;
    std::vector<std::vector<Tensor>> outputHeads(queryTiles);
    std::vector<std::vector<Tensor>> outputColumns(queryTiles);
    auto packReadyColumns=[&](I t,I readyFeatures) {
      I c=I(outputColumns[t].size())*word;
      for (;c<readyFeatures && (c+word<=readyFeatures || readyFeatures==heads*dv);c+=word) {
        const I n=std::min(word,heads*dv-c);
        std::vector<Tensor> features;
        for (I i=c; i<c+n;) {
          const I count=std::min(c+n-i,dv-i%dv);
          features.push_back(sliceRows(outputHeads[t].at(i/dv),i%dv,count));i+=count;
        }
        auto part=prefix+".output.t"+std::to_string(t)+".c"+std::to_string(c);
        auto packed=concat(features);
        if (packed.dtype=="bf16") {
          // Capture feature rows directly from their PV homes. The FIFO's
          // output is tapped into both MEMs for the following projection.
          auto words=planarGatherTranspose(part,std::move(packed),word,true);
          outputColumns[t].push_back(n==word?words:sliceColumns(words,0,n));
        } else {
          packed=join(std::move(packed),part+".features",true);
          outputColumns[t].push_back(transposeRectangle(part,packed,0,n,0,packed.shape[1]));
        }
      }
    };

    // Independent query rows share a VXM word. Each lane still reduces
    // over the keys of its own head in the original hardware order.
    const I bankRows=std::min(target.memory().words_per_bank,target.memory().sram_depth_rows);
    const I featureWords=(dk+word-1)/word;
    const I residentHeads=std::max<I>(1,bankRows/((kt+qt)*featureWords));
    // Full query words cannot pack additional heads in VXM lanes. Their
    // QK and PV tiles can still issue in parallel on independent MXMs.
    const bool fullWave=mirrorValues && ((qt==word && kt==word && directQ && directK) ||
                                           (flash && qt<=word && kt<=word));
    // A key-major QK result feeds each FP32 reduction without a packed
    // FP32 row join. Each head still sees every key in the sequence.
    const I headGroup=shortBiasedAttention?1:fullWave?std::min({heads,residentHeads,I(target.memory().hemispheres*
                                      target.throughput().mxms_per_hemisphere)}):
        !flash && !causal && kt<=word && qt<word?std::min({heads,word/qt,residentHeads}):1;
    for (I first=0;first<heads;first+=headGroup) {
      const I count=std::min(headGroup,heads-first);
      std::vector<Pages> valueByHead(count),keysByHead(count);
      auto featureName=[&](const std::string &prefix,I offset,I width) {
        return width<=word?prefix:prefix+".f"+std::to_string(offset);
      };
      for (I h=first;h<first+count;++h) {
        const I kv=h/(heads/kvHeads);
        const auto head=prefix+".h"+std::to_string(h);
        auto &keyWords=keysByHead[h-first];keyWords.resize(keyTiles);
        auto &valueWords=valueByHead[h-first];valueWords.resize((dv+word-1)/word);
        // Consecutive GQA readers have identical K/V features. Retain
        // their shared FIFO result rather than transposing K for every head.
        if (fullWave && h>first && (h-1)/(heads/kvHeads)==kv) {
          keyWords=keysByHead[h-first-1];
          valueWords=valueByHead[h-first-1];
          continue;
        }
        for (I t=0; t<keyTiles; ++t) {
          auto tile=head+".kv"+std::to_string(t);
          if (directK) keyWords[t].push_back(reductionRows(k,b,kv,t*word));
          else for (I f=0; f<dk; f+=word) {
            auto kPart=headRows(keys[t],kv*dk+f,std::min(word,dk-f),featureName(tile+".k",f,dk),true);
            keyWords[t].push_back(paddedWordTranspose(featureName(tile+".weights",f,dk),kPart,true));
          }
          for (I f=0; f<dv; f+=word)
            valueWords[f/word].push_back(headRows(values[t],kv*dv+f,std::min(word,dv-f),featureName(tile+".v",f,dv),true));
        }
      }
      for (I t=0;t<queryTiles;++t) {
        std::vector<Tensor> groupScores;
        // A single head can send K Q^T directly to the key-axis softmax.
        // Packed short heads still share query lanes in the original order.
        const bool keyMajor=(count==1 || fullWave) && bankRows>=word &&
            kt*8<=target.memory().slices_per_hemisphere*target.memory().banks_per_slice*bankRows;
        std::vector<Tensor> keyMajorTiles;
        // Stage the whole wave before any QK issue. A mask or a FIFO
        // transpose between products breaks adjacent MXM allocation.
        Pages queriesByHead(count);
        for (I h=first;h<first+count;++h) {
          const auto head=prefix+".h"+std::to_string(h);
          auto tile=head+".q"+std::to_string(t);
          auto &queryWords=queriesByHead[h-first];
          if (directQ) queryWords.push_back(reductionRows(q,b,h,t*word));
          else for (I f=0; f<dk; f+=word) {
            auto part=headRows(queries[t],h*dk+f,std::min(word,dk-f),featureName(tile+".q",f,dk),true);
            queryWords.push_back(paddedWordTranspose(featureName(tile+".activation",f,dk),part,false));
          }
        }
        Pages products(count);
        for (I h=first;h<first+count;++h) {
          const auto &queryWords=queriesByHead[h-first];
          const auto &keyWords=keysByHead[h-first];
          auto tile=prefix+".h"+std::to_string(h)+".q"+std::to_string(t);
          for (I j=0;j<I(keyWords.size());++j) {
            auto label=tile+".qk"+std::to_string(j);
            products[h-first].push_back(keyMajor ? wideProduct(label,keyWords[j],queryWords,"f32")
                                                  : wideProduct(label,queryWords,keyWords[j],"f32"));
          }
        }
        for (I h=first;h<first+count;++h) {
          auto tile=prefix+".h"+std::to_string(h)+".q"+std::to_string(t);
          std::vector<Tensor> scores;
          for (I j=0; j<I(products[h-first].size()); ++j) {
            const auto label=tile+".qk"+std::to_string(j);
            if (keyMajor) {
              auto result=maskScores(label,products[h-first][j],t,j,true);
              keyMajorTiles.push_back(result);
              scores.push_back(deltaTranspose(result));
            } else scores.push_back(maskScores(label,products[h-first][j],t,j,false));
          }
          groupScores.push_back(concat(scores,1));
        }
        const I queryRows=std::min(word,qt-t*word);
        const auto tag=prefix+".h"+std::to_string(first)+".q"+std::to_string(t)+".softmax";
        std::vector<Tensor> packedProb, inverse(count);
        auto normalize=[&](const std::string &label,const Tensor &scores,I i,
                           const std::vector<Tensor> *pages) {
          const float *sink=sinks ? &sinks.asArrayRef()[first+i] : nullptr;
          lowerPlanarRowSoftmax(label,scores,scale,&packedProb,pages,sink,flash?&inverse[i]:nullptr);
        };
        if (fullWave && count>1) {
          for (I i=0;i<count;++i) {
            const auto softmax=prefix+".h"+std::to_string(first+i)+".q"+std::to_string(t)+".softmax";
            std::vector<Tensor> keysForHead;
            if (keyMajor) keysForHead.push_back(keyMajorTiles.at(i));
            normalize(softmax,groupScores[i],i,keyMajor?&keysForHead:nullptr);
          }
        } else {
          auto scores=concat(groupScores);
          if (count>1) scores=join(std::move(scores),tag+".rows",true);
          normalize(tag,scores,0,keyMajor?&keyMajorTiles:nullptr);
        }
        Pages contexts(count);
        for (I h=first;h<first+count;++h) {
          const auto tile=prefix+".h"+std::to_string(h)+".q"+std::to_string(t);
          const auto &valueWords=valueByHead[h-first];
          std::vector<Tensor> prob;
          if (fullWave && count>1) prob.push_back(packedProb.at(h-first));
          else for (const auto &p:packedProb) prob.push_back(sliceRows(p,(h-first)*queryRows,queryRows));
          auto &contextParts=contexts[h-first];
          for (I f=0; f<dv; f+=word) {
            const auto product=featureName(tile+".pv",f,dv);
            if (flash || keyTiles==1 || dv<=word) {
              // The consumer stitches features from several heads. Emitting
              // V^T P^T gives it feature rows directly, with identical K order.
              auto pv=wideProduct(product,valueWords[f/word],prob,flash?"f32":out.dtype);
              contextParts.push_back(pv);
            } else {
              auto context=wideProduct(product,prob,valueWords[f/word],out.dtype);
              contextParts.push_back(transposeRectangle(featureName(tile+".context_features",f,dv),context,
                                                        0,context.shape[0],0,context.shape[1]));
            }
          }
        }
        for (I h=first;h<first+count;++h) {
          auto &contextParts=contexts[h-first];
          if (flash) for (I f=0;f<dv;f+=word) {
            auto tile=prefix+".h"+std::to_string(h)+".q"+std::to_string(t);
            auto label=featureName(tile+".pv",f,dv)+".normalize";
            auto &pv=contextParts[f/word];
            pv=planarBinaryResult(label,pv,inverse[h-first],"multiply",out.dtype);
          }
          outputHeads[t].push_back(contextParts.size()==1?contextParts.front():concat(contextParts));
        }
        // Keep each MXM wave together, then expose all newly completed words
        // to the projection. A full token tile follows the same ownership rule.
        if (mirrorValues && out.dtype=="bf16")
          packReadyColumns(t,(first+count)*dv);
      }
    }
    std::vector<Tensor> rows;
    for (I t=0;t<queryTiles;++t) {
      packReadyColumns(t,heads*dv);
      rows.push_back(concat(outputColumns[t],1));
    }
    batches.push_back(concat(rows));
  }
  // Short resident attention has the same SRAM/page ownership rules as a
  // full word. The placement pass checks page slices, queues and live ranges
  // before allowing a ready PV pack to overlap the remaining head products.
  if (mxmBufferOverlap && !q.external() && !k.external() && !v.external() &&
      ((qt==word && kt==word) || mirrorValues))
    for (I i=firstAttentionNode;i<I(nodes.size());++i) nodes[i].residentComputeRegion=true;
  auto result=concat(batches);result.shape=out.shape;return result;
}
