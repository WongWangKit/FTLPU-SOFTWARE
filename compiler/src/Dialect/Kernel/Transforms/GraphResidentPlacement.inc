// Linker methods for the physical binding stage.
  // Whole-subgraph placement, analogous to the dense attention memory plan:
  // native operator tasks receive final storage before their ICU domains exist.
  // NVX1 reads both operands in one beat. A different bank still
  // shares the slice's reader, so exclude every bank of a peer slice.
  void reserveScanReaders(I ni,I input,std::vector<mlir::DictionaryAttr> &busy) {
    auto &node=planner.nodes[ni];
    if (!node.recurrent || input>=5) return;
    auto exclude=[&](mlir::DictionaryAttr home) {
      for (I bank=0;bank<s.target.memory().banks_per_slice;++bank)
        busy.push_back(s.change(home,J{{"bank",bank}}));
    };
    if (input==0 || input==3) exclude(recurrentStates.at(ni));
    else for (auto home:node.workspaces) exclude(home);
  }
  void reserveRecurrentStates() {
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if (!node.recurrent)
        continue;
      const auto &state = node.inputs[5];
      auto read=serialMatrixReads.find({ni,5});
      if (read!=serialMatrixReads.end() && read->second.contract=="read_serial_identity") {
        const I prior=state.refs.front().node;
        if (!recurrentStates.count(prior) || last.at({prior,1})!=ni)
          throw GraphSramAllocationFailure("saved in-place GDN State would overwrite a live result at "+node.name);
        recurrentStates[ni]=recurrentStates.at(prior);
      } else {
        // Reserve carried FP32 state before scalar vectors fragment a bank.
        // Branches and externally retained snapshots need separate storage.
        recurrentStates[ni] =
            allocate({-4, ni}, node.outputs[1], text(node.in[5],"hemisphere"), 1, node.out[1]);
        last[{-4, ni}] = planner.nodes.size() + 1;
      }
    }
  }
  // A long-lived normalized tensor can occupy the consumers' native input
  // area after RMSNorm has finished. Its final transpose still needs a
  // separate bank from the normalization scratch, so retain the native drain
  // area for that phase and plan an explicit on-chip transfer afterwards.
  bool planRetainedRmsNorm(I ni, I oi) {
    auto &node = planner.nodes[ni];
    const Key key{ni, oi};
    if (!llvm::isa<fc::tensor::RmsNormTaskOp>(node.outputSlots[oi].op)
        || node.parallel >= 0 || last[key] <= ni) return false;
    if (auto config=node.outputSlots[oi].op->getAttrOfType<mlir::DictionaryAttr>("config"))
      if (auto planar=config.getAs<mlir::BoolAttr>("planar_streaming"); planar && planar.getValue())
        return false;
    const auto rowsOverlap = [](mlir::DictionaryAttr a, mlir::DictionaryAttr b) {
      return overlap(a,b)
          && field(a,"base_row") < field(b,"base_row") + field(b,"instruction_count")
          && field(b,"base_row") < field(a,"base_row") + field(a,"instruction_count");
    };
    const auto consumesWholeResult = [&](const Tensor &t) {
      if (t.shape != node.outputs[oi].shape || t.refs.size() != size_t(t.size())) return false;
      for (I j=0; j<t.size(); ++j)
        if (t.refs[j].node != ni || t.refs[j].output != oi || t.refs[j].index != j)
          return false;
      return true;
    };
    auto drain = node.out[oi];
    for (I ci=ni+1; ci<=last[key] && ci<I(planner.nodes.size()); ++ci) {
      auto &consumer = planner.nodes[ci];
      bool attentionInput = false;
      if (consumer.function)
        consumer.function.walk([&](fc::tensor::ProjectionTaskOp projection) {
          attentionInput |= projection.getKind() == "query";
        });
      if (!consumer.ffn && !attentionInput) continue;
      for (I ai=0; ai<I(consumer.in.size()); ++ai) {
        auto home = consumer.in[ai];
        if (!consumesWholeResult(consumer.inputs[ai])
            || text(home,"kind") != text(drain,"kind")
            || text(home,"hemisphere") != text(drain,"hemisphere")
            || slices(home).size() != slices(drain).size()
            || field(home,"instruction_count") != field(drain,"instruction_count")
            || overlap(home,drain)) continue;
        bool safe = true;
        for (const auto &entry : live) {
          const auto use = last.find(entry.first);
          if (use == last.end() || use->second > ni)
            safe &= !rowsOverlap(home,entry.second) && !rowsOverlap(drain,entry.second);
        }
        // The native drain must remain independent of the final transpose's
        // source. Earlier RMSNorm feedback storage may be reused at this point.
        auto rms = llvm::cast<fc::tensor::RmsNormTaskOp>(node.outputSlots[oi].op);
        auto normalized = llvm::cast<mlir::DictionaryAttr>(rms.getScratchAllocations()[1])
            .getAs<mlir::DictionaryAttr>("placement");
        safe &= !overlap(drain,normalized);
        for (I future=ni+1; safe && future<=last[key]
             && future<I(planner.nodes.size()); ++future) {
          const auto &next = planner.nodes[future];
          for (auto workspace : next.workspaces) {
            bool alias = false;
            for (I operand=0; operand<I(next.in.size()); ++operand) {
              const bool movableStaging = !next.inputs[operand].external()
                  && llvm::all_of(next.inputSlots[operand], [](const auto &slot) {
                       return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
                     });
              alias |= workspace == next.in[operand]
                  && (consumesWholeResult(next.inputs[operand]) || movableStaging);
            }
            if (!alias && rowsOverlap(home,workspace)) { safe=false; break; }
          }
        }
        if (!safe) continue;
        cache[key] = live[key] = home;
        retainedOutputHomes[key] = home;
        return true;
      }
    }
    return false;
  }
  bool planRetainedAttention(I ni, I oi) {
    auto &node = planner.nodes[ni];
    const Key key{ni,oi};
    auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
    if (!projection || projection.getKind() != "output" || last[key] <= ni
        || node.outputs[oi].shape[0] < s.target.throughput().mxm_rows) return false;
    const auto drain = node.out[oi];
    bool overwritten = false;
    for (I future=ni+1; future<=last[key] && future<I(planner.nodes.size()); ++future)
      for (auto p : planner.nodes[future].workspaces)
        overwritten |= overlap(drain,p)
            && field(drain,"base_row") < field(p,"base_row") + field(p,"instruction_count")
            && field(p,"base_row") < field(drain,"base_row") + field(drain,"instruction_count");
    if (!overwritten) return false;
    for (const auto &entry : live)
      if (overlap(drain,entry.second)
          && field(drain,"base_row") < field(entry.second,"base_row") + field(entry.second,"instruction_count")
          && field(entry.second,"base_row") < field(drain,"base_row") + field(drain,"instruction_count"))
        throw std::runtime_error("attention native result overlaps a retained graph value");
    const I tile=s.target.throughput().mxm_rows;
    const auto &shape=node.outputs[oi].shape;
    const I rows=((shape[0]+tile-1)/tile)*(shape[1]/tile)*s.target.throughput().tile_rows;
    // Retain partial O results in the standard distributed layout. The copy
    // runs after O drains, before another head batch reuses native scratch.
    auto prototype=s.placement("fp16_mxm_distributed_16",range(16,s.target.memory().slices_per_hemisphere-16),"west",1,0,rows);
    mlir::DictionaryAttr home;
    try { home=allocate(key,node.outputs[oi],"west",1,prototype,{drain}); }
    catch (const std::runtime_error &) {
      prototype=s.change(prototype,J{{"hemisphere","east"}});
      home=allocate(key,node.outputs[oi],"east",1,prototype,{drain});
    }
    retainedOutputHomes[key]=home;
    return true;
  }
  bool planInPlacePointwise(I ni, I oi) {
    auto &node=planner.nodes[ni];
    if (node.parallel>=0 || !llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op)) return false;
    auto output=llvm::cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
    if (output.getReduce()) return false;
    // A two-plane native result is already its retained home. Archiving it
    // into a dead four-/sixteen-slice operand adds a layout conversion and
    // a full tensor copy; let the allocator keep the producer's own layout.
    if(text(node.out[oi],"kind")=="fp16_pair_planar" && slices(node.out[oi]).size()==2)
      return false;
    const Key key{ni,oi};
    for (const auto &input : node.inputs) {
      if (input.external() || input.shape!=node.outputs[oi].shape || input.refs.empty()) continue;
      const auto first=input.refs.front();
      const Key parent{first.node,first.output};
      auto home=cache.at(parent);
      if (text(home,"kind")!="fp16_mxm_distributed_16" &&
          !(text(home,"kind")=="fp16_pair_planar" && slices(home).size()>=4)) continue;
      bool contiguous=true;
      for (I i=0;i<input.size();++i)
        contiguous &= input.refs[i].node==first.node && input.refs[i].output==first.output && input.refs[i].index==first.index+i;
      if (!contiguous) continue;
      // Only overwrite elements whose old version has no remaining reader.
      const auto usesOldElements=[&](const Tensor &v) {
        return llvm::any_of(v.refs,[&](const Ref &r) {return r.node==first.node && r.output==first.output &&
            r.index>=first.index && r.index<first.index+input.size();});
      };
      bool safe=true;
      for (I future=ni+1;safe && future<I(planner.nodes.size());++future)
        for (const auto &value : planner.nodes[future].inputs) safe &= !usesOldElements(value);
      for (const auto &value : finals) safe &= !usesOldElements(value);
      for (auto h : {"east","west"})
        if (text(home,"hemisphere")==h || text(home,"hemisphere")=="both")
          for (I slice : slices(home))
            for (auto r : nativeTimed[{h,slice}])
              if (r.node>ni && r.node<=last[key] && field(home,"base_row")<r.end &&
                  r.begin<field(home,"base_row")+field(home,"instruction_count")) safe=false;
      if (!safe) continue;
      V physical=planner.nodes[first.node].outputs[first.output].shape;
      if (auto shape=home.getAs<mlir::ArrayAttr>("storage_shape")) {
        physical.clear();
        for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
      }
      home=s.change(home,J{{"storage_shape",s.array(physical)},
          {"storage_offset",field(home,"storage_offset")+first.index}});
      // Drain to a short-lived planar scratch, then commit this row view.
      // The next chunk can reuse the scratch after this copy retires.
      const Key scratch{ni,-100-oi};
      last[scratch]=ni;
      auto busy=node.in;
      busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
      auto drain=allocate(scratch,node.outputs[oi],text(node.out[oi],"hemisphere"),1,node.out[oi],busy);
      node.out[oi]=drain;
      node.outputSlots[oi].set(drain);
      cache[key]=live[key]=home;
      retainedOutputHomes[key]=home;
      return true;
    }
    return false;
  }
  bool planGroupedPointwise(I ni, I oi) {
    auto &node=planner.nodes[ni];
    const I word=s.target.memory().bytes_per_word;
    if (node.pointwiseGroup<0 || node.outputs.size()!=1 || node.outputs[oi].dtype!="bf16" ||
        node.pointwiseShape.size()!=2 || node.pointwiseShape[1]%(8*word)) return false;
    // A following RMSNorm can consume each native row tile directly. A
    // multi-pair grouped archive would force a distributed16 conversion
    // and pin all activation queues during the reduction.
    for(auto &consumer:planner.nodes) {
      if(!consumer.module || consumer.inputs.empty() ||
         !llvm::any_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
      bool norm=false;
      consumer.function.walk([&](fc::tensor::RmsNormTaskOp){norm=true;});
      if(norm)return false;
    }
    const Key key{ni,oi}, group{node.pointwiseGroup,oi};
    mlir::DictionaryAttr home;
    if (pointwiseHomes.count(group)) home=pointwiseHomes.at(group);
    else {
      auto tensor=node.outputs[oi]; tensor.shape=node.pointwiseShape;
      I finalUse=last[key];
      for (I i=ni;i<I(planner.nodes.size());++i)
        if (planner.nodes[i].pointwiseGroup==node.pointwiseGroup)
          finalUse=std::max(finalUse,last[{i,oi}]);
      const Key reservation{-4,ni};
      last[reservation]=finalUse;
      auto prototype=s.placement("fp16_pair_planar",range(8),"both",1,0,tensor.size()/(8*word));
      home=allocate(reservation,tensor,"both",1,prototype);
      pointwiseHomes[group]=home;
    }
    home=s.change(home,J{{"storage_shape",s.array(node.pointwiseShape)},
        {"storage_offset",node.pointwiseRow*node.pointwiseShape[1]}});
    const Key scratch{ni,-100-oi}; last[scratch]=ni;
    auto busy=node.in;
    busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
    auto drain=allocate(scratch,node.outputs[oi],text(node.out[oi],"hemisphere"),1,node.out[oi],busy);
    node.out[oi]=drain; node.outputSlots[oi].set(drain);
    cache[key]=live[key]=home; retainedOutputHomes[key]=home;
    return true;
  }
  std::vector<mlir::DictionaryAttr> projectionSolveQueues(I ni) {
    const auto& node=planner.nodes[ni];
    auto queues=node.in;
    queues.insert(queues.end(),node.out.begin(),node.out.end());
    queues.insert(queues.end(),node.workspaces.begin(),node.workspaces.end());
    for(I operand=0;operand<I(node.inputs.size());++operand) {
      if(auto external=externalVectorHomes.find({ni,operand});external!=externalVectorHomes.end())
        queues.push_back(external->second);
      for(const auto& ref:node.inputs[operand].refs)
        if(auto home=cache.find({ref.node,ref.output});home!=cache.end()
            && std::find(queues.begin(),queues.end(),home->second)==queues.end())
          queues.push_back(home->second);
    }
    return queues;
  }
  void reserveProjectionConvQueues(I ni, std::vector<mlir::DictionaryAttr>& busy) {
    const I page=planner.nodes[ni].projectionConvGroup;
    if(page<0)return;
    if(ni==page) {
      // A completed projection page feeds the concurrent depthwise wave.
      // Distinct SRAM rows on the same slice and bank still share an ICU.
      for(I j=page+1;j<I(planner.nodes.size()) && planner.nodes[j].projectionConvGroup==page;++j) {
        const auto& conv=planner.nodes[j];
        if(conv.projectionVectorMember) {
          auto used=projectionSolveQueues(j);
          busy.insert(busy.end(),used.begin(),used.end());
          // Layout copies may temporarily route through the linker scratch.
          if(!s.planarTransport())for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
            busy.push_back(s.placement("reserved_linker_queue",range(4,s.linkerScratchSlice()),"both",bank,0,1));
          continue;
        }
        if(auto tap=externalVectorHomes.find({j,1});tap!=externalVectorHomes.end())
          busy.push_back(tap->second);
        for(const auto& ref:conv.inputs.front().refs) {
          auto home=cache.find({ref.node,ref.output});
          if(home!=cache.end() && !llvm::is_contained(busy,home->second))busy.push_back(home->second);
        }
        for(auto p:conv.workspaces)busy.push_back(p);
      }
      return;
    }
    const auto& projection=planner.nodes[page];
    busy.insert(busy.end(),projection.out.begin(),projection.out.end());
    busy.insert(busy.end(),projection.in.begin(),projection.in.end());
    if(weightPingPong && !weightSlotSlices.empty()) {
      const V slot(weightSlotSlices.begin(),weightSlotSlices.end());
      for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
        busy.push_back(s.placement("reserved_weight_queue",slot,"both",bank,0,1));
    }
  }
  // A following independent MXM can read resident operands while a packed
  // scale drains. Rank homes away from those queues, including the extra
  // coefficient taps and output stripes. The scheduler still proves overlap.
  void indexMatrixOverlapPorts() {
    spreadQueries=!pairedWindows.empty() && spreadQueryIngress(planner);
    scaleTapSources.clear();
    scaleTemporaries.clear();
    scaleStripePeers.clear();
    scaleOverlapHomes.clear();
    matrixAlternates.clear();
    auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
    if(enabled && !enabled.getValue())return;
    const auto matrix=[&](I i) {
      const auto &node=planner.nodes[i];
      if(node.inputSlots.size()!=2 || node.inputSlots[1].size()!=1)return false;
      auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[1][0].op);
      return op && op.getKind()=="head_matmul";
    };
    // For a train of independent mirrored gathers followed by matmuls,
    // alternate activation queues and keep the result off the next source.
    // These are preferences, never a relaxation of concurrent-port checks.
    for(I i=1;i+2<I(planner.nodes.size());++i) {
      if(!matrix(i) || !matrix(i+2))continue;
      const auto &prior=planner.nodes[i-1], &next=planner.nodes[i+1];
      if(!prior.mirroredJoin || !next.mirroredJoin || next.inputs.size()!=1 ||
         !joinedRegions.count({i-1,0}) || !joinedRegions.count({i+1,0}))continue;
      const auto &lhs=planner.nodes[i].inputs[0], &following=planner.nodes[i+2].inputs[0];
      if(lhs.refs.empty() || following.refs.empty() || lhs.refs.front().node!=i-1 ||
         following.refs.front().node!=i+1)continue;
      auto reads=next.inputs.front().refs.producers();
      if(reads.empty() || llvm::any_of(reads,[&](Key k){return k.first>=i;}))continue;
      prefetchPeers[{i+1,0}].push_back({i-1,0});
      prefetchPeers[{i+1,0}].push_back({i,0});
      matrixAlternates.emplace(i+1,0);
      matrixAlternates.emplace(i,0);
      auto &avoid=prefetchPeers[{i,0}];
      avoid.insert(avoid.end(),reads.begin(),reads.end());
    }
    for(const auto &[n,spec]:packedChains) {
      if(!pairedWindows.empty() && spec.scalar.first>=0) {
        std::set<Key> ports,drains;
        for(auto entry:spec.columns) {
          if(entry.first.first<0 || !matrix(entry.first.first))continue;
          drains.insert(entry.first);
          for(auto &t:planner.nodes[entry.first.first].inputs)
            for(auto p:t.refs.producers())ports.insert(p);
        }
        if(!ports.empty()) {
          scaleTapSources[spec.scalar]=ports;
          for(I c=1;c<spec.count;++c)scaleTapSources[{spec.scalar.first,-100-c}]=ports;
          for(const auto &operand:planner.nodes[spec.scalar.first].inputs)
            for(Key source:operand.refs.producers()) {
              auto &avoid=scaleTapSources[source];
              avoid.insert(ports.begin(),ports.end());
              avoid.insert(drains.begin(),drains.end());
            }
        }
      }
      std::set<Key> sources;
      for(I i=n+1;i<I(planner.nodes.size());++i) {
        const auto &next=planner.nodes[i];
        if(!matrix(i))break;
        std::set<Key> operands;
        for(const auto &input:next.inputs)
          for(Key source:input.refs.producers())operands.insert(source);
        if(operands.empty() || operands.rbegin()->first>=n)break;
        sources.insert(operands.begin(),operands.end());
      }
      if(sources.empty())continue;
      const auto prefer=[&](Key key) {
        scaleOverlapHomes.insert(key);
        auto &peers=prefetchPeers[key];
        peers.insert(peers.end(),sources.begin(),sources.end());
      };
      prefer({n,0});
      for(auto entry:spec.columns)prefer(entry.first);
      for(I c=0;c<spec.count;++c) {
        scaleTemporaries.emplace(n,-17-c);
        prefer({n,-17-c});
      }
      prefer(spec.scalar);
      for(I c=1;c<spec.count;++c) {
        scaleStripePeers.emplace(n,-200-c);
        prefer({n,-200-c});
        prefer({spec.scalar.first,-100-c});
      }
    }
  }
  // Roles in one reusable softmax/FIFO/context region. These preferences
  // use producer identity and physical planes, never operation names. All
  // unpreferred candidates still undergo the normal allocation search.
  struct PanelPortChoice {
    enum Role { Value, Probability, Normalizer, Conversion, Score, Rows, Partial, Query };
    Role role;
    I ordinal;
  };
  std::map<Key,PanelPortChoice> panelPorts;
  // A FIFO drain and the immediately following vector reads coexist.
  // Meanwhile the previous probability word is read in reverse order
  // by the raw MXM weight port. Rank only already allocated neighbors:
  // address and timing legality remain with the ordinary allocators.
  std::map<Key,std::set<Key>> panelQueuePeers;
  template<class Product> void indexProbabilityQueues(const Product &product) {
    const auto words=I(product.inputs.size())/2;
    for(I j=0;j<words;++j) {
      auto targets=product.inputs[2*j+1].refs.producers();
      if(targets.size()!=1)continue;
      auto key=*targets.begin();
      auto &near=panelQueuePeers[key];
      if(j)for(auto previous:product.inputs[2*j-1].refs.producers())
        near.insert(previous);
      if(j+1==words)continue;
      for(auto next:product.inputs[2*j+3].refs.producers()) {
        const auto &fifo=planner.nodes.at(next.first);
        if(!fifo.gatheredFifo || fifo.inputs.size()!=1)continue;
        for(auto converted:fifo.inputs[0].refs.producers())
          for(const auto &arg:planner.nodes.at(converted.first).inputs)
            for(auto src:arg.refs.producers())near.insert(src);
      }
    }
  }
  std::map<Key,std::pair<I,I>> panelLookahead;
  I panelPairs=0,panelValuePairs=0,panelWidth=0;
  // Two independent time reductions can share a VXM frame only when
  // both of the matrix ports and their sources are available together.
  // Scalar destinations are short, ordered writes into a gather range.
  // Keep these contiguous. Never reserve a queue for the hint itself.
  std::map<Key,std::set<Key>> panelCompanions;
  void indexPanelCompanions(I word) {
    auto matrix=[&](I id,I rows) {
      auto &n=planner.nodes[id];
      if(!n.function || !n.function->hasAttr("ftlpu.column_rows") ||
         n.outputs.size()!=1 || n.inputs.empty())return false;
      const auto &t=n.outputs.front();
      return t.dtype=="f32" && t.shape.size()==2 &&
             t.shape[0]==rows && t.shape[1]==word;
    };
    panelCompanions.clear();
    for(I i=0;i+3<I(planner.nodes.size());++i) {
      auto feedback=[&](I a) {
        if(!matrix(a,word) || !matrix(a+1,1))return false;
        auto &input=planner.nodes[a+1].inputs.front().refs;
        return !input.empty() && input.front().node==a && !input.front().output;
      };
      if(!feedback(i) || !feedback(i+2))continue;
      std::set<Key> group={{i,0},{i+2,0}};
      for(auto a:{i,i+2})
        for(auto &operand:planner.nodes[a].inputs)
          for(auto ref:operand.refs.producers())
            group.insert(ref);
      for(auto dest:{i,i+2})panelCompanions[{dest,0}]=group;
      i+=3;
    }
  }
  void indexPanelPorts() {
    using Role=PanelPortChoice;
    const auto &mem=s.target.memory();
    const I depth=std::min<I>(mem.sram_depth_rows,mem.words_per_bank);
    const I word=mem.bytes_per_word;
    panelPorts.clear();
    panelQueuePeers.clear();
    panelLookahead.clear();
    panelPairs=panelValuePairs=panelWidth=0;
    if(!planner.panelQueryPipeline || !planner.panelDirectFifo || weightPingPong ||
       word<=0 || depth<word || !mem.banks_per_slice)return;
    I words=0,features=0,chains=0;
    for(I i=0;i<I(planner.nodes.size());++i) {
      const auto &n=planner.nodes[i];
      if(!n.planarBf16Product || n.inputs.empty() || n.outputs.size()!=1)continue;
      if(n.inputs.size()==2 && n.outputs[0].dtype=="f32") {
        panelPorts[{i,0}]={Role::Score,i};
        for(auto q:n.inputs[1].refs.producers())panelPorts[q]={Role::Query,0};
        continue;
      }
      if(n.outputs[0].dtype!="bf16" || n.inputs.size()<4 || n.inputs.size()%2 ||
         n.outputs[0].shape.size()!=2)continue;
      ++chains;
      if(planner.panelFifoQueues)indexProbabilityQueues(n);
      words=std::max<I>(words,n.inputs.size()/2);
      features=std::max<I>(features,n.outputs[0].shape[0]);
      for(I j=0;j<I(n.inputs.size())/2;++j) {
        const auto &a=n.inputs[2*j],&b=n.inputs[2*j+1];
        if(a.refs.empty() || b.refs.empty())continue;
        for(auto src:a.refs.producers())panelPorts[src]={Role::Value,j};
        for(auto src:b.refs.producers()) {
          panelPorts[src]={Role::Probability,j};
          const auto &f=planner.nodes.at(src.first);
          if(!f.gatheredFifo || f.inputs.empty())continue;
          for(auto x:f.inputs.front().refs.producers()) {
            panelPorts[x]={Role::Conversion,j};
            const auto &alu=planner.nodes.at(x.first);
            for(const auto &in:alu.inputs)
              for(auto r:in.refs.producers()) {
                auto &t=planner.nodes.at(r.first).outputs.at(r.second);
                if(t.dtype=="f32")panelPorts[r]={t.shape[0]==1?Role::Normalizer:Role::Rows,j};
              }
          }
        }
      }
    }
    if(words<=0 || features<=0 || features>word)return;
    indexPanelCompanions(word);
    // For a previous query's scale/max train only, prefer homes outside
    // the immediately preceding independent QK wave. Timing permission is
    // still decided by the physical calendar after placement.
    // Short queues have a bank per active query. When sharing those
    // banks, favor the FIFO train unless the basic residency bound is
    // exceeded and the extra score generation needs a separate home.
    const I singleFormat=fc::plan::panelQueryWords(s.target,words*word,features);
    if(planner.mxmBufferOverlap &&
       (chains<=mem.banks_per_slice || chains>singleFormat)) {
      auto score=[&](I id) {
        auto it=panelPorts.find({id,0});
        return it!=panelPorts.end() && it->second.role==Role::Score;
      };
      for(I begin=0;begin<I(planner.nodes.size());) {
        if(!score(begin)){++begin;continue;}
        I next=begin;
        while(score(next))++next;
        for(I i=next;i+1<I(planner.nodes.size());i+=2) {
          auto &scale=planner.nodes[i],&feedback=planner.nodes[i+1];
          if(scale.inputs.empty() || scale.inputs.front().refs.empty() ||
             feedback.inputs.size()!=1 || feedback.inputs.front().refs.empty() ||
             feedback.inputs.front().refs.front().node!=i ||
             !scale.function || !scale.function->hasAttr("ftlpu.column_rows") ||
             !feedback.function || !feedback.function->hasAttr("ftlpu.column_rows"))break;
          auto prior=scale.inputs.front().refs.front().node;
          if(!score(prior) || prior>=begin)break;
          panelLookahead[{i,0}]=panelLookahead[{i+1,0}]={begin,next};
        }
        begin=next;
      }
    }
    const I banks=mem.banks_per_slice;
    const auto pairs=[&](I rows){const I cap=banks*(depth/rows);return 1+(words-1)/cap;};
    panelPairs=std::max<I>(2,pairs(word));
    panelValuePairs=pairs(features);
    panelWidth=2*(panelPairs+panelValuePairs)+6;
    if(panelWidth+3*4>mem.slices_per_hemisphere) {panelWidth=0;return;}
    for(I i=0;i<I(planner.nodes.size());++i) {
      auto &n=planner.nodes[i];
      if(!n.function || !n.function->hasAttr("ftlpu.column_rows") ||
         n.outputs.empty() || n.outputs[0].dtype!="f32")continue;
      panelPorts.try_emplace({i,0},PanelPortChoice{
          n.outputs[0].shape[0]==1?Role::Partial:Role::Rows,i});
    }
  }
  void preferPanelPorts(Key key,I planes,std::vector<Key> &homes) const {
    if(!panelWidth)return;
    auto it=panelPorts.find(key);
    if(it==panelPorts.end())return;
    const I edge=s.target.memory().slices_per_hemisphere;
    const I first=edge-panelWidth;
    const I values=edge-2*panelValuePairs;
    const I prob=values-2*panelPairs;
    const auto [role,j]=it->second;
    using R=PanelPortChoice;
    const auto rank=[&](Key h) {
      const I a=h.second,b=a+planes;
      auto within=[&](I lo,I hi){return a>=lo && b<=hi;};
      switch(role) {
        case R::Value:
          return a==values+2*(j%panelValuePairs)?0:within(values,edge)?1:b<=first?2:3;
        case R::Probability:
          return a==prob+2*(j%panelPairs)?0:within(prob,values)?1:b<=first?2:3;
        case R::Normalizer:
          return a==first?0:b<=first?1:within(first,prob)?2:3;
        case R::Conversion:
          return a==first+4?0:b<=first?1:within(first,prob)?2:3;
        case R::Score:
        case R::Query:
          return b<=first?0:b<=values?1:2;
        case R::Rows:
          return b<=first?0:b<=prob?1:b<=values?2:3;
        case R::Partial:
          return b<=first?0:b<=prob?1:2;
      }
      return 4;
    };
    std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
    // Simultaneous score stores and the next wave's raw weight reads
    // own their MEM port even across banks. A queue nominally reserved
    // for a later probability is a better score home than a live Q port.
    if(role==R::Score && planner.mxmBufferOverlap) {
      std::set<I> hot;
      for(auto src:planner.nodes.at(key.first).inputs.at(1).refs.producers())
        if(auto home=cache.find(src);home!=cache.end())
          for(auto id:slices(home->second))hot.insert(id);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h){
        auto at=hot.lower_bound(h.second);
        return at==hot.end() || *at>=h.second+planes;
      });
    }
    if(auto it=panelLookahead.find(key);it!=panelLookahead.end()) {
      std::vector<I> occupancy(edge);
      auto count=[&](Key source) {
        auto t=cache.find(source);
        if(t==cache.end())return;
        for(auto id:slices(t->second))
          if(id>=0 && id<edge)++occupancy[id];
      };
      auto [begin,end]=it->second;
      for(I i=begin;i<end;++i) {
        count({i,0});
        for(auto &input:planner.nodes.at(i).inputs)
          for(auto src:input.refs.producers())count(src);
      }
      auto load=[&](Key home) {
        I sum=0;
        for(I a=home.second;a<home.second+planes && a<edge;++a)
          if(a>=0)sum+=occupancy[a];
        return sum;
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return load(a)<load(b);});
    }
    if(auto peers=panelQueuePeers.find(key);peers!=panelQueuePeers.end()) {
      std::set<Key> prior;
      for(auto src:peers->second)if(auto old=cache.find(src);old!=cache.end())
        for(auto slice:slices(old->second))
          prior.emplace(field(old->second,"bank"),slice);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        for(I byte=0;byte<planes;++byte)
          if(prior.count({h.first,h.second+byte}))return false;
        return true;
      });
    }
    auto group=panelCompanions.find(key);
    if(group!=panelCompanions.end()) {
      std::set<I> occupied;
      for(auto peer:group->second)if(auto home=cache.find(peer); home!=cache.end())
        for(auto slice:slices(home->second))occupied.insert(slice);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        auto at=occupied.lower_bound(h.second);
        return at==occupied.end() || *at>=h.second+planes;
      });
    }
  }
  void indexWideWavePorts() {
    widePortPeers.clear();
    const I capacity=wideWaveCapacity(), count=planner.nodes.size();
    if (capacity<2) return;
    for (I first=0;first<count;) {
      // Collect the physical port preferences before assigning any producer
      // a home. A later head may already have live inputs when head 0 writes.
      std::vector<std::vector<Key>> inputs;
      while (I(inputs.size())<capacity && first+I(inputs.size())<count) {
        const auto &op=planner.nodes[first+inputs.size()];
        if (!op.planarBf16Product || op.inputs.size()!=planner.nodes[first].inputs.size()) break;
        auto sources=op.inputs[0].refs.producers();
        for (size_t i=1;i<op.inputs.size();++i) {
          auto other=op.inputs[i].refs.producers();
          sources.insert(sources.end(),other.begin(),other.end());
        }
        if (llvm::any_of(sources,[&](Key k){return k.first>=first;})) break;
        inputs.push_back(std::move(sources));
      }
      const auto separate=[&](Key a,Key b) {
        if (a!=b) {widePortPeers[a].insert(b);widePortPeers[b].insert(a);}
      };
      for (I i=0;i<I(inputs.size()) && inputs.size()>1;++i) {
        const Key output{first+i,0}; // all result homes are in east MEM
        for (I j=0;j<I(inputs.size());++j) {
          if (i!=j) separate(output,{first+j,0});
          for (Key b:inputs[j]) {
            if (j%2==0) separate(output,b);
            // Local siblings share the raw RHS bus but need separate
            // activation queues. Earlier paths assign slots round-robin.
            if (planner.panelQueryPipeline ? i/2==j/2 : i%2==j%2)
              for (Key a:inputs[i]) separate(a,b);
          }
        }
      }
      first+=std::max<I>(1,inputs.size());
    }
  }
  void indexIndependentPorts() {
    independentPortPeers.clear();
    prefetchPeers.clear();
    indexMatrixOverlapPorts();
    if(!planner.panelQueryPipeline)indexWideWavePorts();
    for(const auto &consumer:planner.nodes) {
      if (consumer.planarBf16Product) {
        if (!planner.mxmBufferOverlap) continue;
        // WS loads the next V tile while the previous probability tile is
        // sent to the activation port. Only these two reads need different
        // queues. Preserve shared homes when a view can be consumed directly.
        for (size_t k=2; k<consumer.inputs.size(); k+=2) {
          const auto a=consumer.inputs[k-2].refs.front();
          const auto b=consumer.inputs[k+1].refs.front();
          if (a.node!=b.node) {
            prefetchPeers[{a.node,a.output}].push_back({b.node,b.output});
            prefetchPeers[{b.node,b.output}].push_back({a.node,a.output});
          }
        }
        continue;
      }
      if(!consumer.module || !consumer.function->hasAttr("ftlpu.vector_independent_ports"))continue;
      std::vector<std::vector<Key>> operands;
      std::set<I> joins;
      for (const auto &input:consumer.inputs) {
        operands.push_back(input.refs.producers());
        for (const auto &[node,output]:operands.back())
          if (node>=0 && planner.nodes[node].mirroredJoin) joins.insert(node);
      }
      for (I join:joins) {
        auto &peers=independentPortPeers[join];
        for (const auto &operand:operands) {
          if (llvm::any_of(operand,[&](const Key &key){return key.first==join;})) continue;
          for (const auto &key:operand)
            if (!llvm::is_contained(peers,key)) peers.push_back(key);
        }
      }
    }
  }
  void reserveMatrixPeers(Key key,std::vector<mlir::DictionaryAttr> &queues) const {
    reserveProjectionReaders(key,queues);
    // A long activation cannot fall back to a single contiguous staging
    // strip. Keep its original word readable at every native K page,
    // including the closing page that drains to the provisional result.
    if(planner.directColumnRows && projectionWordReaders.count(key)) {
      for(I user:projectionWordReaders.at(key)) {
        const auto &page=planner.nodes.at(user);
        for(I oi=0;oi<I(page.out.size());++oi)
          if(!retainsMxmAccumulator({user,oi}) && page.out[oi] &&
             !llvm::is_contained(queues,page.out[oi]))queues.push_back(page.out[oi]);
      }
    }
    // Native MXM workspaces and drain ports are already bound here. An
    // externally loaded RHS must avoid them from its first C2C placement.
    if (auto users=tileReaders.find(key);users!=tileReaders.end())
      for (Key port:users->second) {
        if (auto read=serialMatrixReads.find(port); read!=serialMatrixReads.end() && read->second.readQueues) {
          const auto &consumer=planner.nodes[port.first];
          for (I other:read->second.readQueues.getAs<mlir::DenseI64ArrayAttr>("distinct_from_inputs").asArrayRef()) {
            // The consumer's prototype is replaced with the resident input
            // below in planMemory(). Use that same home at producer birth.
            auto resident=externalVectorHomes.find({port.first,other});
            queues.push_back(resident==externalVectorHomes.end()
                                 ? consumer.in[other] : resident->second);
          }
          if (consumer.function->hasAttr("ftlpu.vector_register_temporaries"))
            queues.insert(queues.end(),consumer.workspaces.begin(),consumer.workspaces.end());
          for (const auto &slot:consumer.inputSlots[port.second]) {
            auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
            const bool lhs=slot.attr=="ftlpu.vector_lhs_placement";
            auto peer=lhs?alu.getRhs():alu.getLhs();
            if (llvm::isa<mlir::BlockArgument>(peer)) continue;
            if (auto home=alu->getAttrOfType<mlir::DictionaryAttr>(
                    lhs?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement"))
              queues.push_back(slot.reflect(home));
          }
        }
        auto segments=mxmRhsReads.find(port);
        // Both a single affine column view and a segmented RHS stream
        // weights while the previous tile drains. Neither may share its
        // MEM queues with the MXM output or a private workspace.
        const auto serial=serialMatrixReads.find(port);
        const bool columns=serial!=serialMatrixReads.end() &&
                           serial->second.contract=="read_mxm_weight_columns";
        if (!columns && (segments==mxmRhsReads.end() || !segments->second.count(key))) continue;
        const auto &consumer=planner.nodes[port.first];
        queues.insert(queues.end(),consumer.workspaces.begin(),consumer.workspaces.end());
        queues.insert(queues.end(),consumer.out.begin(),consumer.out.end());
      }
    if (auto peers=independentMatrixPeers.find(key);peers!=independentMatrixPeers.end())
      for (Key peer:peers->second)
        if (auto bound=cache.find(peer);bound!=cache.end() && !llvm::is_contained(queues,bound->second))
          queues.push_back(bound->second);
  }
  std::vector<mlir::DictionaryAttr> mirroredJoinQueues(I ni) {
    std::vector<mlir::DictionaryAttr> queues;
    reserveMatrixPeers({ni,0},queues);
    auto entry=independentPortPeers.find(ni);
    if (entry!=independentPortPeers.end())
      for (const auto &peer:entry->second)
        if (auto home=cache.find(peer); home!=cache.end() && !llvm::is_contained(queues,home->second))
          queues.push_back(home->second);
    return queues;
  }
  // A mirrored distributed16 producer can supply both sides of the MXM
  // activation port in token order. Preserve its entire allocated footprint
  // for queue exclusion and attach the start row of each logical head.
  bool planDistributedMatmulLhs(I ni, const std::vector<mlir::DictionaryAttr> &otherQueues) {
    const auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    if(!node.matmulLhsJoin || value.shape!=V{64,32} || value.dtype!="bf16" ||
       value.refs.size()!=2048 || s.target.throughput().tile_rows!=4)return false;
    const auto origin=value.refs.front();
    const Key producer{origin.node,origin.output}, result{ni,0};
    const auto home=cache.at(producer);
    const auto &tensor=planner.nodes[origin.node].outputs[origin.output];
    if(text(home,"kind")!="fp16_mxm_distributed_16" || text(home,"hemisphere")!="both" ||
       slices(home).size()!=16 || field(home,"bank_tile_rows") ||
       tensor.dtype!="bf16" ||
       last.at(producer)<last.at(result))return false;
    if(llvm::any_of(otherQueues,[&](auto p){return overlap(p,home);}))return false;
    // A K-tile epilogue can select either logical head on each side. Both
    // RHS heads must also be available there. Prepared mirrored RHS joins
    // guarantee that contract even when their addresses are assigned later.
    for(I user=ni+1;user<=last.at(result) && user<I(planner.nodes.size());++user) {
      const auto &consumer=planner.nodes[user];
      if(consumer.inputs.empty() || consumer.inputs[0].refs.empty() ||
         consumer.inputs[0].refs.front().node!=ni)continue;
      if(consumer.inputs.size()<2 || consumer.inputs[1].refs.empty())return false;
      const auto rhs=consumer.inputs[1].refs.front();
      if(!planner.nodes[rhs.node].mirroredJoin)return false;
    }

    // Grouped norm keeps its logical [token*head, feature] result type while
    // writing [token, head*feature] physical rows. Use the storage view in
    // the same way as move() when interpreting its flattened references.
    V physical=tensor.shape;
    if(auto storage=home.getAs<mlir::ArrayAttr>("storage_shape")) {
      physical.clear();
      for(auto dimension:storage)physical.push_back(llvm::cast<mlir::IntegerAttr>(dimension).getInt());
    }
    if(physical.size()!=2 || physical[1]<=0 || physical[1]%32)return false;
    const I columns=physical[1], offset=field(home,"storage_offset");
    V baseRows;
    for(I head=0;head<2;++head) {
      const auto first=value.refs[head*1024];
      const I firstRow=(first.index+offset)/columns, column=(first.index+offset)%columns;
      if(firstRow<0 || firstRow%32 || firstRow+32>physical[0] || column<0 || column%32)return false;
      for(I token=0;token<32;++token)for(I lane=0;lane<32;++lane) {
        const auto ref=value.refs[head*1024+token*32+lane];
        if(ref.node!=origin.node || ref.output!=origin.output ||
           ref.index+offset!=(firstRow+token)*columns+column+lane)return false;
      }
      baseRows.push_back(field(home,"base_row")+(firstRow/32*(columns/32)+column/32)*4);
    }
    cache[result]=live[result]=s.change(home,J{{"mxm_lhs_head_rows",s.array(baseRows)}});
    return true;
  }
  // Fold a sole, full-tile transpose consumer into a packed BF16 producer.
  // This is a physical edge fusion before schedule lowering: the VXM cast
  // retains its rounding, wide SXM captures its SR output, and the consumer
  // owns the resulting matrix layout. No FU trace is reconstructed.
  bool canStreamMatmulLhs(I ni) const {
    // The wide SXM captures contiguous input. A resident VXM chain
    // needs several cycles between words, so use the stored tile path.
    if (planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each") &&
        planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each").getValue())
      return false;
    auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    const I tile=s.target.throughput().mxm_rows;
    const auto wide=planner.policies.getAs<mlir::BoolAttr>("ftlpu.sxm_wide");
    if (!wide || !wide.getValue() || !node.mirroredJoin || value.dtype!="bf16" ||
        tile!=s.target.memory().bytes_per_word || value.shape.size()!=2 ||
        value.shape[1]!=tile || (value.shape[0]!=tile && value.shape[0]!=2*tile) ||
        value.refs.size()!=size_t(value.size())) return false;
    const I groups=value.shape[0]/tile;
    const auto origin=value.refs.front();
    const bool reverseGroups=groups==2 && origin.index==tile;
    if (origin.node<0 || origin.node!=ni-1 || origin.output!=0 ||
        (origin.index!=0 && !reverseGroups)) return false;
    auto &producer=planner.nodes[origin.node];
    if (!producer.module || producer.outputs.size()!=1 || producer.parallel>=0 ||
        producer.outputs[0].shape!=V{tile,groups*tile} ||
        !producer.function->hasAttr("ftlpu.vector_bf16_spill")) return false;
    const auto halves=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vector_bf16_token_halves");
    if (groups==1 && tile==32 && halves && halves.getValue()) return false;
    auto ops=producer.function.getOps<fc::kernel::VectorAluOp>();
    if (std::distance(ops.begin(),ops.end())!=1) return false;
    auto cast=*ops.begin();
    if (cast.getKind()!="multiply" || cast.getReduce() ||
        !cast.getResult().getType().getElementType().isBF16()) return false;
    // Binary FP32 inputs occupy both fixed ingress groups. A single tile
    // drains before the FIFO returns its first beat. Multi-tile capture
    // may overlap the next read and uses only the unary producer.
    if (groups>1 && !cast.getUseImmediate()) return false;
    for (I group=0;group<groups;++group) for (I q=0;q<tile;++q) for (I k=0;k<tile;++k) {
      const auto ref=value.refs[(group*tile+q)*tile+k];
      const I src=reverseGroups?groups-1-group:group;
      if (ref.node!=origin.node || ref.output!=0 || ref.index!=k*groups*tile+src*tile+q) return false;
    }
    const Key source{origin.node,0};
    const auto users=tileReaders.find(source);
    return users!=tileReaders.end() && users->second.size()==1 &&
        users->second.front()==std::make_pair(ni,I(0)) && !publicTileSources.count(source);
  }
  bool planStreamingMatmulLhs(I ni,const std::vector<mlir::DictionaryAttr> &otherQueues) {
    if (!canStreamMatmulLhs(ni)) return false;
    auto &node=planner.nodes[ni];
    const auto &value=node.inputs[0];
    const auto origin=value.refs.front();
    auto &producer=planner.nodes[origin.node];
    auto cast=*producer.function.getOps<fc::kernel::VectorAluOp>().begin();
    const I tile=s.target.throughput().mxm_rows, groups=value.shape[0]/tile;
    const bool reverseGroups=groups==2 && origin.index==tile;
    const Key source{origin.node,0}, result{ni,0};
    const auto home=cache.at(source);
    if(text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
       slices(home).size()!=2 || field(home,"instruction_count")!=groups*tile ||
       llvm::any_of(otherQueues,[&](auto p){return overlap(p,home);}) ||
       llvm::any_of(producer.in,[&](auto p){return overlap(p,home);}))return false;
    // The producer's allocation originally ended at this join. Check the
    // longer consumer lifetime against fixed native workspaces before
    // retaining it; later dynamic allocations see the live alias below.
    const I begin=field(home,"base_row"), end=begin+field(home,"instruction_count");
    for(auto side:{"east","west"})for(I slice:slices(home)) {
      const auto &ranges=field(home,"bank")==0?nativeBank0[{side,slice}]:nativeTimed[{side,slice}];
      for(const auto &range:ranges)
        if(range.node>origin.node && range.node<=last.at(result) && begin<range.end && range.begin<end)
          return false;
    }
    // The two views have the same footprint. Extend this home through all
    // PV users rather than allocating a second transposition buffer.
    cache[result]=live[result]=home;
    node.streamedTransposeJoin=true;
    cast->setAttr("ftlpu.vector_result_tile_transpose",s.b.getUnitAttr());
    if(reverseGroups)cast->setAttr("ftlpu.vector_reverse_transpose_groups",s.b.getUnitAttr());
    return true;
  }
  void reserveAttentionInitializers() {
    // Native masks are uploaded before the entire graph starts, not when the
    // attention node starts. A node-local scratch allocation would let a
    // preceding projection/vector kernel overwrite the initialized values.
    struct MaskHome { std::string role; I rows; mlir::DictionaryAttr home; };
    std::vector<MaskHome> masks;
    for(auto &node:planner.nodes) {
      if(!node.module)continue;
      node.function.walk([&](fc::kernel::AttentionCoreOp core) {
        if(auto causal=core.getConfig().getAs<mlir::BoolAttr>("causal"); !causal || !causal.getValue())return;
        auto original=core->getAttrOfType<mlir::DictionaryAttr>("memory_plan");
        mlir::NamedAttrList plan(original);
        auto busy=node.workspaces;
        for(const char *role:{"causal_mask","causal_mask_mxm1"}) {
          auto old=original.getAs<mlir::DictionaryAttr>(role);
          if(!old)continue;
          const I rows=field(old,"instruction_count");
          auto found=std::find_if(masks.begin(),masks.end(),[&](const MaskHome &entry) {
            return entry.role==role && entry.rows==rows &&
                llvm::none_of(busy,[&](auto p){return overlap(entry.home,p);});
          });
          mlir::DictionaryAttr home;
          if(found!=masks.end())home=found->home;
          else {
            Tensor mask;mask.shape={rows,s.target.memory().bytes_per_word};mask.dtype="bf16";
            const Key key{-7,I(masks.size())};last[key]=planner.nodes.size();
            home=allocate(key,mask,"both",1,old,busy);
            masks.push_back({role,rows,home});
          }
          mlir::NamedAttrList placement(old);
          for(auto attr:home)placement.set(attr.getName(),attr.getValue());
          home=placement.getDictionary(&s.context);
          plan.set(role,home);
          for(auto &workspace:node.workspaces)if(workspace==old)workspace=home;
          busy.push_back(home);
        }
        core->setAttr("memory_plan",plan.getDictionary(&s.context));
      });
    }
  }
  // The MEM ABI remains one planar buffer per stripe. When the physical
  // ports agree, keep one K tile in WS and issue all token stripes against it.
  void planResidentWeightStripes() {
    const auto &hw=s.target.throughput();
    const auto tile=hw.mxm_rows;
    if(!s.target.supports_mxm_weight_activation_overlap() || hw.mxm_weight_buffers!=2)
      return;
    auto &nodes=planner.nodes;
    for(I first=0;first<I(nodes.size());) {
      const I group=nodes[first].projectionWeightGroup;
      I end=first+1;
      while(group>=0 && end<I(nodes.size()) && nodes[end].projectionWeightGroup==group)++end;
      const I count=end-first;
      const I leader=first;
      first=end;
      if(count<2 || count>hw.mxm_accumulator_blocks)continue;
      std::vector<fc::tensor::ProjectionTaskOp> tasks;
      std::set<I> ingress,egress,weights;
      for(I j=leader;j<end;++j) {
        auto &n=nodes[j];
        if(!n.module || n.parallel>=0 || n.projectionSolvePeer>=0 || n.projectionConvGroup>=0 ||
           n.inputs.size()!=2 || n.out.size()!=1 || !n.inputs[0].external() || !n.inputs[1].external() ||
           n.in[1]!=nodes[leader].in[1] || n.function->hasAttr("ftlpu.imem_drain_after"))break;
        auto ops=n.function.getOps<fc::tensor::ProjectionTaskOp>();
        if(!llvm::hasSingleElement(ops))break;
        auto op=*ops.begin();
        auto cfg=op.getConfig();
        auto scale=cfg.getAs<mlir::DictionaryAttr>("w8_scale_home");
        if(op.getKind()!="linear" || !cfg.get("rhs_block_scales") || !scale ||
           field(cfg,"m")!=tile || field(cfg,"n")!=hw.mxms_per_hemisphere*s.target.memory().hemispheres*tile ||
           cfg.get("graph_live_output_columns") || field(n.out[0],"bank_tile_rows")!=tile ||
           text(n.in[0],"kind")!="fp16_pair_planar" || op.getMemoryPlan().get("source_input") ||
           n.in[0].get("projection_source_segments") || n.in[0].get("bank_tile_rows") ||
           (!tasks.empty() && (cfg.get("k")!=tasks.front().getConfig().get("k") ||
              cfg.get("rhs_block_scales")!=tasks.front().getConfig().get("rhs_block_scales") ||
              scale!=tasks.front().getConfig().get("w8_scale_home"))))break;
        tasks.push_back(op);
        for(I slice:slices(n.in[0]))ingress.insert(slice);
        for(I slice:slices(n.out[0]))egress.insert(slice);
        for(auto home:{n.in[1],scale})for(I slice:slices(home))weights.insert(slice);
      }
      if(I(tasks.size())!=count || llvm::any_of(ingress,[&](I slice){return weights.count(slice)||egress.count(slice);}) ||
         llvm::any_of(egress,[&](I slice){return weights.count(slice);}))continue;
      const auto overlap=tasks.back().getConfig().get("paired_sum_overlap");
      separatePlanarStreamDirections |= weightPingPong;
      for(I i=0;i<count;++i) {
        auto task=tasks[i];
        mlir::NamedAttrList cfg(task.getConfig());
        cfg.set("resident_token_stripes",s.b.getI64IntegerAttr(count));
        cfg.set("resident_token_index",s.b.getI64IntegerAttr(i));
        if(overlap)cfg.set("paired_sum_overlap",overlap);
        task->setAttr("config",cfg.getDictionary(&s.context));
        nodes[leader+i].residentStripeFirst=leader;
        nodes[leader+i].residentStripeCount=count;
      }
      planner.strategySelections.push_back(J{{"node",nodes[leader].name},{"selected","reuse_ws_across_token_stripes"},
          {"token_stripes",count},{"accumulator_rows_per_mxm",count*tile}});
    }
    for(I next=1;next<I(nodes.size());++next) {
      auto &head=nodes[next];
      const auto &tail=nodes[next-1];
      if(head.residentStripeFirst!=next || tail.residentStripeFirst<0 || tail.opensActivationWindow ||
         head.residentStripeCount!=tail.residentStripeCount || !weightPingPong ||
         field(head.in[1],"bank")==field(tail.in[1],"bank") ||
         field(head.in[1],"page_consumer_node",-1)!=next ||
         field(tail.in[1],"page_last_consumer_node",-1)!=next-1)continue;
      const I previous=tail.residentStripeFirst;
      auto previousTask=*nodes[previous].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      const auto previousCfg=previousTask.getConfig();
      const I blocks=field(previousCfg,"k")/tile;
      if(blocks<2 || hw.mxm_prefill_weight_streams<hw.mxms_per_hemisphere ||
         hw.mxm_prefill_weight_streams>=hw.mxm_int8_load_streams_per_cycle)continue;
      auto nextTask=*head.function.getOps<fc::tensor::ProjectionTaskOp>().begin();
      std::set<I> incoming;
      for(auto home:{head.in[1],nextTask.getConfig().getAs<mlir::DictionaryAttr>("w8_scale_home")})
        for(I slice:slices(home))incoming.insert(slice);
      bool independent=true;
      for(I j=previous;j<next;++j)
        for(auto home:{nodes[j].in[0],nodes[j].out[0]})
          for(I slice:slices(home))independent &= !incoming.count(slice);
      if(!independent)continue;
      const I phase=(field(previousCfg,"resident_ws_phase")+blocks)%hw.mxm_weight_buffers;
      for(I j=previous;j<next+head.residentStripeCount;++j) {
        auto task=*nodes[j].function.getOps<fc::tensor::ProjectionTaskOp>().begin();
        mlir::NamedAttrList cfg(task.getConfig());
        if(j<next)cfg.set("yield_before_final_compute",s.b.getUnitAttr());
        else {
          cfg.set("previous_resident_rows",s.b.getI64IntegerAttr(tail.residentStripeCount*tile));
          cfg.set("resident_ws_phase",s.b.getI64IntegerAttr(phase));
        }
        task->setAttr("config",cfg.getDictionary(&s.context));
      }
      head.takesResidentWeightHandoff=true;
      planner.strategySelections.push_back(J{{"node",head.name},{"selected","install_ws_during_previous_final_compute"},
          {"previous_page",nodes[previous].name},{"first_ws_bank",phase}});
    }
  }

  // Both halves are still needed in their original queues while the
  // passive bridge is reading them. Reserve an independent receive pair
  // for this node only, or keep the in-place two-round implementation.
  void tryPeerReceivers(I ni,std::vector<mlir::DictionaryAttr> ports) {
    auto &node=planner.nodes[ni];
    if (!node.preferSplitPeerRhs || ni<2 || node.parallel>=0 ||
        node.activationWindow>=0 || node.deviceTaskDrain ||
        node.inputs.size()!=2 || node.outputs.size()!=1 || ports.size()!=6 ||
        s.target.streams().streams_per_direction!=32 ||
        s.target.memory().slices_per_hemisphere<32) return;
    auto seed=planner.nodes[ni-1].function;
    if (!seed) return;
    auto a=seed->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    auto z=node.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
    if (!a || a.size()!=2 || !z || z.size()!=3 || a[0]!=z[1] || a[1]!=z[0]) return;
    Tensor tile;
    tile.dtype="f32";
    tile.shape={node.outputs[0].shape[0]/2,node.outputs[0].shape[1]/2};
    V busy;
    auto exclude=[&](mlir::DictionaryAttr p) {
      for (I id:slices(p)) busy.push_back(id);
    };
    for(auto port:ports)exclude(port);
    const Key low{ni,-520}, high{ni,-521};
    last[low]=ni;
    auto l=allocate(low,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!l) {last.erase(low);return;}
    ports.push_back(l);
    exclude(l);
    last[high]=ni;
    auto h=allocate(high,tile,"both",1,{},ports,{},busy,false,false,true);
    if(!h) {
      memoryResourceAllocations.pop_back();
      cache.erase(low);
      live.erase(low);
      last.erase(low);
      last.erase(high);
      return;
    }
    node.workspaces.push_back(l);
    node.workspaces.push_back(h);
  }
