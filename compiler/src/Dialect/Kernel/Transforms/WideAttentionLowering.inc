// A feedback fold is a symbolic choice. Preserve the pointwise chain
// when loading a Plan that predates this policy.
bool panelFeedbackFold=false;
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
          kvHeads=k.shape[2],dv=v.shape[3];
  // The union of all causal windows is known before binding. Drop whole
  // invisible KV panels at both ends, preserving the original panel
  // boundaries and key order within the visible interval. This bounds
  // sliding-window SRAM independently of the length of the prefix.
  if (flash && causal && window>0 && position>=0 && position<=k.shape[1]-qt) {
    const I first=std::max<I>(0,position+1-window)/word*word;
    const I end=std::min(k.shape[1],((position+qt+word-1)/word)*word);
    if (first || end<k.shape[1]) {
      auto visible=[&](const Tensor &x) {
        const I width=x.shape[2]*x.shape[3];
        V offsets;
        offsets.reserve(batch*(end-first)*width);
        for (I b=0;b<batch;++b) {
          const auto part=range((end-first)*width,(b*x.shape[1]+first)*width);
          offsets.insert(offsets.end(),part.begin(),part.end());
        }
        return view(x,offsets,{batch,end-first,x.shape[2],x.shape[3]});
      };
      k=visible(k);v=visible(v);
      position-=first;
    }
  }
  const I kt=k.shape[1];
  if (flash && (q.dtype!="bf16" || k.dtype!="bf16" || v.dtype!="bf16" ||
                (sinks && sinks.size()!=heads) || (window && !causal) || !(scale>0)))
    throw std::runtime_error("wide Flash needs BF16 Q/K/V, positive scale and per-head sinks");
  // V features are read by both hemispheres when independent short heads
  // share a wave. The FIFO already supports tapping the one result stream.
  const bool mirrorValues=mxmBufferOverlap && heads>1 && qt<=word &&
      (kt<=word || (flash && fc::target::NativeProjectionTiming::fits(target)));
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
  // Even a single key word has independent SXM and NVX3 stores.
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
  if(columnFlash && streamValueProjection) {
    if(flash || sinks || window || batch!=1 || qt!=word || kt!=word || causal ||
       projectedAttentionBegin>=0 ||
       q.external() || k.external() || v.external() || !firstAttentionNode)
      throw std::runtime_error("unsupported projected column attention boundary");
    projectedAttentionBegin=firstAttentionNode;
  }
  std::vector<Tensor> batches;
  for (I b=0; b<batch; ++b) {
    const auto prefix=name+".b"+std::to_string(b);
    auto queries=directQ?Pages{}:featurePages(prefix+".query",q,b,false);
    auto keys=(directK || paddedPanelKeyWords)?Pages{}:featurePages(prefix+".key",k,b,false);
    if (paddedPanelKeyWords) {
      // K used to go through two transposes, using a literal +0 row on
      // the second. Produce exactly those words in the physical upload.
      // Q still repeats its last feature; the final K tile has no extra rows.
      if (!panelSoftmaxColumns || directK || flash || causal || sinks || window ||
          batch!=1 || heads!=1 || kvHeads!=1 || kt<=word || dk<=0 || dk>=word ||
          !isArgument(k) || !k.sourceContiguous || !k.sourceView.empty() ||
          k.sourceOffset || k.dtype!="bf16" || k.shape!=V{1,kt,1,dk})
        throw std::runtime_error("invalid external K reduction word layout");
      auto flat=k;
      flat.shape={kt,dk};
      for (I offset=0;offset<kt;offset+=word) {
        const I live=std::min(word,kt-offset);
        // For external tensors sliceColumns(pad=true) materializes the
        // missing columns as zero bytes. Never trust unused DMA lanes.
        auto rows=sliceColumns(sliceRows(flat,offset,live),0,word,true);
        if (!k.hasUnboundPayload()) {
          if (I(rows.data.size())!=live*word*rows.bytes())
            throw std::runtime_error("incomplete physical K image");
          for (I r=0;r<live;++r) {
            auto end=rows.data.begin()+(r+1)*word*rows.bytes();
            if (std::any_of(end-(word-dk)*rows.bytes(),end,[](uint8_t x){return x!=0;}))
              throw std::runtime_error("nonzero reduction padding in physical K image");
          }
        }
        keys.push_back({join(std::move(rows),prefix+".key.t"+std::to_string(offset)+".rows",true)});
      }
    }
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
    // Each KV panel has its own FIFO allocation. Shared K/V are retained
    // once per GQA group; budget the live score pages for the entire wave.
    const I panelRows=mirrorValues?std::min(kt,word):kt;
    const I scoreWords=target.memory().slices_per_hemisphere*target.memory().banks_per_slice*bankRows;
    const I residentHeads=std::max<I>(1,std::min<I>(bankRows/((panelRows+qt)*featureWords),
                                                   scoreWords/(8*kt)));
    // Full query words cannot pack additional heads in VXM lanes. Their
    // QK and PV tiles can still issue in parallel on independent MXMs.
    const bool fullWave=mirrorValues && ((qt==word && kt==word && directQ && directK) ||
                                           (flash && qt<=word));
    // Only a closed projected one-word QK wave may use a score before
    // the matching PV group. Shared KV, Flash and causal masks stay on
    // the ordinary panel path with their own SRAM and recompute budget.
    const bool projected=columnFlash && columnQK && streamValueProjection &&
        splitMxmResults && fullWave && !flash && !causal && !sinks && !window &&
        directQ && directK && qt==word && kt==word &&
        heads==kvHeads && dk==dv && out.dtype=="bf16";
    const I residentLimit=projected
        ?std::max<I>(1,std::min<I>(bankRows/(kt*featureWords),scoreWords/(8*kt)))
        :residentHeads;
    const I headGroup=shortBiasedAttention?1:fullWave?std::min({heads,residentLimit,I(target.memory().hemispheres*
                                      target.throughput().mxms_per_hemisphere)}):
        !flash && !causal && kt<=word && qt<word?std::min({heads,word/qt,residentHeads}):1;
    // A pair of feature words is a complete set of five D=128 heads
    // on MAX. That consumption boundary is independent of the number
    // of physical engines. Do not create a singleton fifth MXM wave.
    const I panelHeads=dv>0 && (2*word)%dv==0 ? 2*word/dv : 0;
    const bool grouped=projected && groupedHeadPipeline && headGroup==4 &&
        panelHeads==headGroup+1 && heads%headGroup==0 && residentLimit>headGroup;
    // Retain a bounded window of independent, key-major scores. The
    // limit is per physical engine. All scores still get ordinary SRAM
    // homes (including explicit queue and live interval checks). Keeping
    // the early waves small lets already projected heads feed the tail
    // of the QKV projection. The last window can then issue QK ahead
    // of any context that is waiting for the next output page.
    const bool ahead=projected && scoreLookahead && !grouped && headGroup>1 &&
        !(heads%headGroup) && residentLimit>=headGroup && heads>residentLimit*headGroup;
    const I trailing=ahead?headGroup*residentLimit:0;
    std::vector<Tensor> readyScores;
    std::vector<Tensor> nextScores;
    for (I first=0;first<heads;first+=headGroup) {
      const I count=std::min(headGroup,heads-first);
      // A single head can send K Q^T directly to the key-axis softmax.
      // Packed short heads still share query lanes in the original order.
      const bool keyMajor=(count==1 || fullWave) && bankRows>=word &&
          (flash || kt*8<=scoreWords);
      if (flash && (!keyMajor || columnFlash))
        throw std::runtime_error("wide Flash needs key-major NVX3 words and resident row statistics");
      if(ahead && keyMajor && first==heads-trailing)
        for(I j=first;j<heads;++j) {
          auto label=prefix+".h"+std::to_string(j)+".q0.qk0";
          readyScores.push_back(wideProduct(label,{reductionRows(k,b,j,0)},
              {reductionRows(q,b,j,0)},"f32"));
        }
      if(!readyScores.empty()) {
        const I off=first-(heads-trailing);
        nextScores.assign(readyScores.begin()+off,readyScores.begin()+off+count);
      }
      const bool scored=!nextScores.empty();
      if (scored && ((!grouped && !ahead) || !keyMajor || I(nextScores.size())!=count))
        throw std::runtime_error("incomplete lookahead score wave");
      // A complete lookahead wave already consumed K. PV still needs V.
      std::vector<Pages> valueByHead(count),keysByHead(count);
      auto featureName=[&](const std::string &prefix,I offset,I width) {
        return width<=word?prefix:prefix+".f"+std::to_string(offset);
      };
      for (I h=first;h<first+count;++h) {
        const I kv=h/(heads/kvHeads);
        const auto head=prefix+".h"+std::to_string(h);
        auto &keyWords=keysByHead[h-first];
        if (!scored) keyWords.resize(keyTiles);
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
          if (!scored && directK) keyWords[t].push_back(reductionRows(k,b,kv,t*word));
          else if (!scored && paddedPanelKeyWords) keyWords[t].push_back(keys.at(t).at(0));
          else if (!scored) for (I f=0; f<dk; f+=word) {
            auto kPart=headRows(keys[t],kv*dk+f,std::min(word,dk-f),featureName(tile+".k",f,dk),true);
            keyWords[t].push_back(paddedWordTranspose(featureName(tile+".weights",f,dk),kPart,true));
          }
          for (I f=0; f<dv; f+=word)
            valueWords[f/word].push_back(headRows(values[t],kv*dv+f,std::min(word,dv-f),featureName(tile+".v",f,dv),true));
        }
      }
      // A complete lookahead KQ^T word is independent of the current
      // Softmax and PV. Give its storage a real SSA lifetime across both
      // consumers. Keep the logical K order and the original query tail.
      const bool advanceQuery = panelQueryPipeline && queryTiles>1 &&
          count==1 && !scored && !flash && !causal && !sinks && !window &&
          keyMajor && paddedPanelKeyWords && keyTiles>1 &&
          fc::plan::canRetainScoreWord(target,kt,dk,qt,panelFeedbackFold);
      auto bindQuery=[&](I t) {
        // Stage the whole wave before any QK issue. A mask or a FIFO
        // transpose between products breaks adjacent MXM allocation.
        Pages queriesByHead(count);
        for (I h=first;!scored && h<first+count;++h) {
          const auto head=prefix+".h"+std::to_string(h);
          auto tile=head+".q"+std::to_string(t);
          auto &queryWords=queriesByHead[h-first];
          if (directQ) queryWords.push_back(reductionRows(q,b,h,t*word));
          else for (I f=0; f<dk; f+=word) {
            auto part=headRows(queries[t],h*dk+f,std::min(word,dk-f),featureName(tile+".q",f,dk),true);
            queryWords.push_back(paddedWordTranspose(featureName(tile+".activation",f,dk),part,false));
          }
        }
        const I queryRows=std::min(word,qt-t*word);
        if(panelSoftmaxColumns && queryRows<word) {
          // nativePanelReads fills unused RHS columns by repeating the
          // final query row. Expose that existing physical read to the
          // column ALU. Never pad K/V or extend the softmax reduction.
          if(!keyMajor || count!=1 || scored || causal || flash || t+1!=queryTiles)
            throw std::runtime_error("unsupported query tail for column softmax");
          for(auto &a:queriesByHead.front()) {
            if(a.shape!=V{queryRows,word} || a.dtype!="bf16" || a.external())
              throw std::runtime_error("expected resident BF16 query rows");
            const auto last=sliceRows(a,queryRows-1,1);
            for(I r=queryRows;r<word;++r)a.refs.append(last.refs,0,word);
            a.shape[0]=word;
          }
        }
        return queriesByHead;
      };
      Pages preparedScores;
      for (I t=0;t<queryTiles;++t) {
        std::vector<Tensor> groupScores;
        std::vector<Tensor> keyMajorTiles;
        const I queryRows=std::min(word,qt-t*word);
        auto queriesByHead=preparedScores.empty() ? bindQuery(t) : Pages{};
        // Keep the peer heads of one KV page adjacent so that they can
        // multicast its activation words. Retain key order within each head.
        auto label=[&](I i) {return prefix+".h"+std::to_string(first+i)+".q"+std::to_string(t);};
        auto qk=[&](I i,I j,bool replay) {
          return label(i)+".qk"+std::to_string(j)+(replay?".replay":"");
        };
        auto wave=[&](I j,bool replay) {
          std::vector<Tensor> panel;
          for (I i=0;i<count;++i) {
            const auto &a=queriesByHead[i], &b=keysByHead[i][j];
            panel.push_back(keyMajor?wideProduct(qk(i,j,replay),b,a,"f32"):
                                     wideProduct(qk(i,j,replay),a,b,"f32"));
          }
          return panel;
        };
        // Keep the score scratch of a Flash wave within one bank depth
        // per FP32 plane. Above that budget recompute each QK wave after
        // the max pass. PV still accumulates consecutive panels on NMX2.
        const bool recompute=flash && keyTiles>1 && kt*count>bankRows;
        Pages panels;
        if (!preparedScores.empty()) {
          if (!advanceQuery || !t || I(preparedScores.size())!=keyTiles)
            throw std::runtime_error("invalid prefetched query scores");
          panels.swap(preparedScores);
        } else if (scored) {
          panels.emplace_back();
          panels.back().swap(nextScores);
        } else if (!recompute) {
          for (I j=0;j<keyTiles;++j) panels.push_back(wave(j,false));
          for (I i=0;i<count;++i) for (I j=0;j<keyTiles;++j)
            panels[j][i]=maskScores(qk(i,j,false),panels[j][i],t,j,keyMajor);
        }
        if (advanceQuery && t+1<queryTiles) {
          auto next=bindQuery(t+1);
          const auto base=prefix+".h"+std::to_string(first)+".q"+std::to_string(t+1);
          for(I j=0;j<keyTiles;++j)
            preparedScores.push_back({wideProduct(base+".qk"+std::to_string(j),
                                       keysByHead.front().at(j),next.front(),"f32")});
        }
        std::vector<FlashHead> states(count);
        if (flash) {
          for (I i=0;i<count;++i) states[i].label=label(i)+".softmax.q0";
          auto finish=[&](I i,bool normalize) {
            const float *sink=sinks?&sinks.asArrayRef()[first+i]:nullptr;
            finishFlashPass(states[i],sink,kt,normalize);
          };
          if (recompute) {
            for (bool normalize:{false,true}) {
              for (I j=0;j<keyTiles;++j) {
                auto panel=wave(j,normalize);
                for (I i=0;i<count;++i) {
                  auto logits=maskScores(qk(i,j,normalize),panel[i],t,j,true);
                  consumeFlashPanel(states[i],logits,j,scale,false,normalize);
                }
              }
              for (I i=0;i<count;++i) finish(i,normalize);
            }
          } else for (I i=0;i<count;++i) for (bool normalize:{false,true}) {
            for (I j=0;j<keyTiles;++j)
              consumeFlashPanel(states[i],panels[j][i],j,scale,keyTiles==1,normalize);
            finish(i,normalize);
          }
        } else if(panelSoftmaxColumns) {
          // The consumer takes key-major panels directly. Avoid constructing
          // a dense transposed SSA view and a second joined probability view.
          if(!keyMajor || count!=1 || I(panels.size())!=keyTiles)
            throw std::runtime_error("missing key-major score panels");
          for(auto &panel:panels) keyMajorTiles.push_back(std::move(panel.front()));
          std::vector<Tensor> packed;
          lowerPlanarRowSoftmax(label(0)+".softmax",nullptr,scale,&packed,&keyMajorTiles,kt);
          for(auto &part:packed)states[0].probabilities.push_back(sliceRows(part,0,queryRows));
        } else {
          for (I i=0;i<count;++i) {
            std::vector<Tensor> scores;
            for (const auto &panel:panels) {
              if (keyMajor) keyMajorTiles.push_back(panel[i]);
              scores.push_back(keyMajor?deltaTranspose(panel[i]):panel[i]);
            }
            groupScores.push_back(concat(scores,1));
          }
          if (fullWave && count>1) {
            for (I i=0;i<count;++i) {
              // Drain the first context wave promptly. Thereafter, if the
              // current feature pair needs another score wave, start that
              // whole wave as soon as the outstanding rows fit. Always
              // follow the new scores with their older, ready vector work.
              const I h=first+i, next=first+count;
              if (grouped && first && i>0 && keyMajor && nextScores.empty() &&
                  next+headGroup<=heads && count-i+headGroup<=residentLimit &&
                  (h/panelHeads+1)*panelHeads>next) {
                for (I j=next;j<next+headGroup;++j) {
                  const auto scoreName=label(j-first)+".qk0";
                  nextScores.push_back(wideProduct(scoreName,{reductionRows(k,b,j,0)},
                      {reductionRows(q,b,j,0)},"f32"));
                }
              }
              std::vector<Tensor> keysForHead{keyMajorTiles.at(i)};
              lowerPlanarRowSoftmax(label(i)+".softmax",&groupScores[i],scale,
                                    &states[i].probabilities,&keysForHead);
            }
          } else {
            auto scores=concat(groupScores);
            if (count>1) scores=join(std::move(scores),label(0)+".softmax.rows",true);
            std::vector<Tensor> packed;
            lowerPlanarRowSoftmax(label(0)+".softmax",&scores,scale,&packed,keyMajor?&keyMajorTiles:nullptr);
            for (I i=0;i<count;++i) for (auto &p:packed)
              states[i].probabilities.push_back(sliceRows(p,i*queryRows,queryRows));
          }
        }
        Pages contexts(count);
        for (I h=first;h<first+count;++h) {
          const auto tile=prefix+".h"+std::to_string(h)+".q"+std::to_string(t);
          const auto &valueWords=valueByHead[h-first];
          const auto &prob=states[h-first].probabilities;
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
            pv=planarBinaryResult(label,pv,states[h-first].inverse,"multiply",out.dtype);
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
