// Before lowering fixes the routes, avoid a false SRAM dependency between
// consecutive, independently ready kernels. Keep the selected SR route and
// reuse the normal allocator for all lifetime, queue and capacity checks.
std::optional<fc::analysis::MemoryResourceRegion>
allocateGraphOutputRows(fc::analysis::MemoryResourcePlanner &resources,
                        const fc::analysis::MemoryResourceRequest &request,
                        Key key, mlir::DictionaryAttr prototype) {
  const I index=key.first,output=key.second;
  // These preferences constrain a single attempt. Keep the complete
  // request for the fallback, including its queue and lifetime guards.
  using QueueSet=std::set<std::pair<I,I>>; // (slice,bank)
  const auto tryRoutes=[&](const std::set<I> &avoidSlices,
                           const QueueSet &avoidQueues=QueueSet{},
                           bool requireChange=false,
                           mlir::DictionaryAttr lastChoice={})
      -> std::optional<fc::analysis::MemoryResourceRegion> {
    auto trial=request;
    std::erase_if(trial.candidates,[&](const auto &candidate) {
      for(I slice:candidate.slices) {
        if(avoidSlices.count(slice))return true;
        for(I bank:candidate.banks)if(avoidQueues.count({slice,bank}))return true;
      }
      return false;
    });
    if(trial.candidates.empty() ||
       (requireChange && trial.candidates.size()==request.candidates.size()))return {};
    if(lastChoice) {
      const auto ids=slices(lastChoice);
      std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
          [&](const auto &candidate) {
            return !llvm::is_contained(candidate.banks,field(lastChoice,"bank")) ||
                   llvm::none_of(candidate.slices,[&](I id){return llvm::is_contained(ids,id);});
          });
    }
    return resources.allocate(trial);
  };
  // The external gain is read once per head, including while the next
  // projection is streaming its activation and scales. Prefer an unused
  // queue group, with all original candidates available on failure.
  if(planner.columnQK && weightPingPong && index==-2 && prototype &&
     text(prototype,"kind")=="fp32_quad_planar" &&
     text(prototype,"hemisphere")=="both") {
    std::set<I> busy(weightSlotSlices.begin(),weightSlotSlices.end());
    for(const auto &[id,home]:live)if(id.first==-2)
      for(I slice:slices(home))busy.insert(slice);
    if(auto home=tryRoutes(busy,{},true))return home;
  }
  // When a later binary reader can keep the three output bands in place,
  // sharing any of their queues with its LHS forces a complete reassembly.
  const auto sharedReaderLhs=[&](const Node &n) -> mlir::DictionaryAttr {
    auto fn=n.function;
    if(!fn || !fn->hasAttr("ftlpu.share_row_chain_output"))return {};
    const auto it=consumersByValue.find(key);
    if(it==consumersByValue.end() || it->second.size()!=2)return {};
    const auto &user=planner.nodes.at(it->second.back());
    if(user.inputs.size()!=2 || user.inputs[0].external() || user.inputs[0].refs.empty())return {};
    auto r=user.inputs[0].refs.front();
    auto h=cache.find({r.node,r.output});
    return h!=cache.end()?h->second:mlir::DictionaryAttr{};
  };
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
  // A terminal conversion can retire while a later projection reads its
  // activations. Prefer keeping both the primary and the auxiliary BF16
  // quarters off those input queues, even when their old rows have already
  // been released at the nominal conversion node. The final schedule still
  // checks every physical issue and old row before moving a packet.
  const auto tryEarlyTerminal=[&](QueueSet busy)
      -> std::optional<fc::analysis::MemoryResourceRegion> {
    I lastProjection=-1;
    for(I add=index-3;add<index;++add) {
      const auto &sum=planner.nodes[add];
      if(!sum.projectionPageSum)return {};
      for(const auto &input:sum.inputs)if(!input.external())
        for(auto source:input.refs.producers())
          if(source.first<index-3)lastProjection=std::max(lastProjection,source.first);
    }
    if(lastProjection<0)return {};
    // A single terminal descriptor has a single bank. A slice preference
    // may never make an auxiliary quarter spill into the other bank.
    if(request.candidates.empty() || request.candidates.front().banks.size()!=1)return {};
    const I bank=output==0?request.candidates.front().banks.front():
        field(cache.at({index,0}),"bank");
    QueueSet otherBanks;
    for(const auto &c:request.candidates)for(I id:c.slices)
      for(I b:c.banks)if(b!=bank)otherBanks.emplace(id,b);
    busy.insert(otherBanks.begin(),otherBanks.end());
    auto fixed=busy;
    std::map<std::pair<I,I>,I> afterActivation;
    for(const auto &[src,users]:projectionWordReaders) {
      if(llvm::none_of(users,[&](I user){return user>lastProjection && user<index;}))continue;
      if(auto it=cache.find(src);it!=cache.end() && it->second && it->second.get("slices"))
        for(I slice:slices(it->second)) {
          const auto q=std::make_pair(slice,field(it->second,"bank"));
          busy.insert(q);
          afterActivation[q]=std::max(afterActivation[q],
              field(it->second,"base_row")+field(it->second,"instruction_count"));
        }
    }
    std::set<I> weights(weightSlotSlices.begin(),weightSlotSlices.end());
    if(auto home=tryRoutes(weights,busy,true))return home;
    // If there is no independent port left, prefer unused rows on a
    // shared queue. The final issue calendar still has to serialize the
    // load and store macros and account for propagation and refill.
    if(!afterActivation.empty()) {
      auto trial=request;
      std::erase_if(trial.candidates,[&](const auto &c) {
        for(I id:c.slices)for(I b:c.banks)
          if(weights.count(id) || fixed.count({id,b}))return true;
        return false;
      });
      for(auto &c:trial.candidates)for(I id:c.slices)for(I b:c.banks)
        if(auto it=afterActivation.find({id,b});it!=afterActivation.end())
          c.min_row=std::max(c.min_row,it->second);
      if(!trial.candidates.empty())
        if(auto home=resources.allocate(trial))return home;
    }
    if(output<0) {
      if(auto home=tryRoutes(weights,fixed,true))return home;
      if(auto home=tryRoutes({},fixed,true))return home;
      return tryRoutes({},otherBanks,true);
    }
    return {};
  };
  // The logical quarter is independent of the physical receiving queue.
  // Resolve each of the four inputs just as its projected reader does.
  const auto terminalReadQueues=[&](I quarter) {
    QueueSet reads;
    for(I add=index-3;add<index;++add) {
      const auto &sum=planner.nodes[add];
      if(!sum.projectionPageSum || sum.in.size()!=2)return QueueSet{};
      for(I arg=add==index-3?0:1;arg<2;++arg) {
        auto input=sum.in[arg];
        if(!input)return QueueSet{};
        const I band=input.contains("rotate_read_bands") ? (quarter^2) : quarter;
        if(band) {
          const auto &table=arg?projectedRight:projectedLeft;
          auto it=table.find(add);
          if(it==table.end() || I(it->second.size())<band)return QueueSet{};
          input=it->second[band-1];
        }
        for(I slice:slices(input))reads.emplace(slice,field(input,"bank"));
      }
    }
    return reads;
  };
  // Preserve independent queues through the final BF16 write as well.
  if(planner.independentHalfScales && planner.pipelinedColumns &&
     index>=3 && output==0 && pairedSumRounds.count(index) &&
     projectedLeft.count(index-3) && !consumersByValue.count(key)) {
    auto reads=terminalReadQueues(0);
    if(!reads.empty()) {
      // A rotated second column reads its primary FP32 band in the
      // third quarter. It is still live when the first BF16 band is
      // written, even if the unfused add has already released it.
      for(I add=index-3;add<index;++add)
        for(I arg=add==index-3?0:1;arg<2;++arg) {
          auto input=planner.nodes[add].in[arg];
          if(input.contains("rotate_read_bands"))
            for(I slice:slices(input))reads.emplace(slice,field(input,"bank"));
        }
      if(auto home=tryEarlyTerminal(reads))return home;
      if(auto home=tryRoutes({},reads,true))return home;
    }
  }
  // Primary FP32 words (including the short last column) can be consumed
  // in one frame with earlier page sums. Prefer queues distinct from all
  // already placed leaves of that sum, even across a chain of adds.
  if(planner.independentHalfScales && planner.pipelinedColumns &&
     output==0 && index>=0 && prototype &&
     text(prototype,"kind")=="fp32_hemisphere_pair_planar" &&
     consumersByValue.count(key)) {
    QueueSet reads;
    for(I user:consumersByValue.at(key)) {
      while(user>index && user<I(planner.nodes.size())) {
        const auto &sum=planner.nodes[user];
        if(!sum.projectionPageSum || sum.inputs.size()!=2)break;
        for(const auto &arg:sum.inputs)if(!arg.external())
          for(auto src:arg.refs.producers()) {
            if(src.first<0 || src.first>=index)continue;
            auto found=cache.find(src);
            if(found==cache.end() || !found->second)continue;
            for(auto slice:slices(found->second))
              reads.insert({slice,field(found->second,"bank")});
          }
        if(sum.inputs.front().external() || sum.inputs.front().refs.empty())break;
        auto prev=sum.inputs.front().refs.front().node;
        if(prev<0 || prev>=user)break;
        user=prev;
      }
    }
    if(!reads.empty()) {
      std::set<I> weights(weightSlotSlices.begin(),weightSlotSlices.end());
      if(auto home=tryRoutes(weights,reads,true))return home;
    }
  }
#endif
  // A partial sum can outlive several later reductions. Sharing a
  // slice and bank with the next weight page blocks its receive queue
  // even when the rows are disjoint. Prefer a non-weight slice, and
  // keep every legal candidate for the ordinary allocation fallback.
  if (weightPingPong && planner.usedAlternateSumPages && output==0 &&
      index>=0 && index+1<I(planner.nodes.size()) && prototype &&
      text(prototype,"kind")=="fp32_hemisphere_pair_planar") {
    auto &current=planner.nodes[index];
    const auto &next=planner.nodes[index+1];
    if (current.function && current.outputs.size()==1 &&
        current.outputs[0].dtype=="f32" && next.in.size()==2 && next.in[1] &&
        field(next.in[1],"page_consumer_node",-1)==index+1 &&
        text(next.in[1],"kind")=="w8a16_mxm_weight_striped") {
      auto tasks=current.function.getOps<fc::tensor::ProjectionTaskOp>();
      if (llvm::hasSingleElement(tasks)) {
        auto cfg=(*tasks.begin()).getConfig();
        auto reduction=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
        if (reduction && field(reduction,"first_k")+field(cfg,"k")==field(reduction,"total_k")) {
          const auto ids=slices(next.in[1]);
          std::set<I> busy(weightSlotSlices.begin(),weightSlotSlices.end());
          busy.insert(ids.begin(),ids.end());
          if(auto home=tryRoutes(busy,{},true))return home;
        }
      }
    }
  }
  if(!prototype && output<=-501)
    if(auto busy=preferredCaptureExclusions(index,output);!busy.empty())
      if(auto home=tryRoutes(busy,{},true))return home;
  // A FIFO donor's output choice also affects the next unary frame.
  // Prefer to preserve its later binary read, retaining all legal routes.
  if(weightPingPong && planner.quarterFifoPanels &&
     !prototype && output<=-501 && index>0 && index<I(planner.nodes.size()) &&
     captureFrameCandidate(planner.nodes[index])) {
    auto prior=planner.nodes[index-1].function;
    if(prior && prior->hasAttr("ftlpu.stream_quarter_pairs"))
      if(auto lhs=sharedReaderLhs(planner.nodes[index]))
        if(auto home=tryRoutes({}, {},false,lhs))return home;
  }
  // A captured input word can start while the preceding conversion is
  // still active. Keep its read slices available at both ends of the
  // conversion when the normal planner can do so without spilling.
  if(index>=0 && (output==0 || output<=-500)) {
    for(I convert=index;convert<=index+1 && convert+1<I(planner.nodes.size());++convert) {
      const auto &cast=planner.nodes[convert], &fifo=planner.nodes[convert+1];
      if(!fifo.gatheredFifo || !fifo.fifoPanelRows || fifo.inputs.size()!=1 ||
         fifo.inputs.front().external() || cast.activationWindow>=0 ||
         cast.pairedColumnReader<0 || cast.inputs.size()!=1 || cast.outputs.size()!=1 ||
         cast.inputs.front().dtype!="f32" || cast.outputs.front().dtype!="bf16")continue;
      if(convert!=index && (cast.inputs.front().external() ||
         cast.inputs.front().refs.empty() || cast.inputs.front().refs.front().node!=index))continue;
      const auto sources=fifo.inputs.front().refs.producers();
      if(sources.size()!=1 || sources.begin()->first>=index)continue;
      auto source=cache.find(*sources.begin());
      if(source==cache.end() || !source->second)continue;
      const auto ids=slices(source->second);
      if(auto home=tryRoutes(std::set<I>(ids.begin(),ids.end())))return home;
    }
  }
  // A one-word partial can feed the local half of a binary add
  // directly. Prefer result queues that leave its read port available.
  // The final binding still checks the peer and all scratch queues.
  if (index>=0 && index<I(planner.nodes.size()) && output==0) {
    auto &node=planner.nodes[index];
    if (node.projectionPageSum && node.inputs.size()==2 && node.in.size()==2 &&
        node.in[0] && node.in[1] && !node.inputs[1].external() &&
        !node.inputs[1].refs.empty() && node.outputs.size()==1 &&
        node.outputs.front().dtype=="f32" && node.stagedInputs.size()==2 &&
        node.stagedInputs[0] && !node.stagedInputs[1]) {
      auto ref=node.inputs[1].refs.front();
      if (cache.count({ref.node,ref.output}))
        if (auto owner=nativePageSumOwner(node,1);owner && !overlap(owner,node.in[0])) {
          QueueSet busy;
          for(I id:slices(owner))busy.emplace(id,field(owner,"bank"));
          if(auto home=tryRoutes({},busy,true))return home;
        }
    }
  }
  // During the last projection page, the unary chain reads the same
  // ports as its auxiliary tiles. Keep both main intermediates and those
  // tiles off the actual input, parameter and weight routes if possible.
  if(index>=0 && index<I(planner.nodes.size())) {
    auto &n=planner.nodes[index];
    const I a=n.activationWindow;
    if(a>=0 && a+3<I(planner.nodes.size()) && index>=a+2 && index<=a+3 &&
       planner.nodes[a+3].activationWindow==a && splitPrefixSlot(n) &&
       n.function && n.inputs.size()==1) {
      const auto planes=n.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      const bool scratch=planes && output<=-500 && output>-500-I(planes.size());
      if(scratch || output==0) {
        const auto &page=planner.nodes[a];
        std::set<I> reads(weightSlotSlices.begin(),weightSlotSlices.end()),drain;
        std::vector<mlir::DictionaryAttr> inputs;
        excludeProjectionReadQueues(page,inputs);
        if(!page.in.empty() && page.in.front()) {
          auto x=page.in.front();
          if(auto parts=x.getAs<mlir::ArrayAttr>("projection_source_segments")) {
            for(auto part:parts)inputs.push_back(llvm::cast<mlir::DictionaryAttr>(part));
          } else inputs.push_back(x);
        }
        for(auto home:inputs)if(home)for(I id:slices(home))reads.insert(id);
        for(auto home:page.out)if(home)for(I id:slices(home))drain.insert(id);

        // A shared auxiliary output can feed a second reader after
        // intervening frames. Prefer queues distinct from its bound LHS.
        auto lhs=scratch ? sharedReaderLhs(n) : mlir::DictionaryAttr{};
        // Temporaries may retire before the first drain. The physical
        // calendar still checks intervals and serializes any collision.
        drain.insert(reads.begin(),reads.end());
        if(auto home=tryRoutes(drain,{},false,lhs))return home;
        if(auto home=tryRoutes(reads,{},false,lhs))return home;
      }
    }
  }
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
  // A fused terminal conversion consumes the projected quarters directly.
  // Keep its result off every input queue in the same quarter, including
  // operands whose logical add has already released its input. Otherwise
  // a write waits for the entire read macro and its refill.
  if(planner.pipelinedColumns && planner.independentHalfScales &&
     index>=3 && pairedSumRounds.count(index) && terminalBands.count(index) &&
     output<=-501 && output>=-505 && (-501-output)%2==0) {
    auto reads=terminalReadQueues(1+(-501-output)/2);
    if(!reads.empty()) {
      if(auto home=tryEarlyTerminal(reads))return home;
      if(auto home=tryRoutes({},reads,true))return home;
    }
  }
#endif
#ifdef FTLPU_EXPERIMENTAL_VXM_FP32_IO
  // A later add can run on the same columns as the first add. Prefer
  // independent queues for corresponding quarters of all four operands.
  if(planner.pipelinedColumns && planner.independentHalfScales &&
     output<=-760 && output>=-762 && consumersByValue.count(key)) {
    QueueSet busy;
    const auto part=size_t(-760-output);
    for(I user:consumersByValue.at(key)) {
      if(!localSumRhs.count(user))continue;
      for(I prev=user-1;prev>=user-2 && projectedRight.count(prev);--prev) {
        for(auto table:{&projectedLeft,&projectedRight}) {
          auto it=table->find(prev);
          if(it==table->end() || it->second.size()<=part)continue;
          auto home=it->second[part];
          for(I slice:slices(home))busy.insert({slice,field(home,"bank")});
        }
        if(projectedLeft.count(prev))break;
      }
    }
    if(!busy.empty())if(auto home=tryRoutes({},busy,true))return home;
  }
#endif
  // Auxiliary projection drains use independent queues. Prefer keeping
  // them off the two already bound input routes of the concurrent frame.
  // This is advisory only. Allocation and replay check full lifetimes.
  if(planner.columnPipeline && output<=-760 && output>=-762 &&
     index>=0 && index+1<I(planner.nodes.size()) &&
     planner.nodes[index].opensActivationWindow) {
    const auto &consumer=planner.nodes[index+1];
    if(consumer.activationWindow==index && consumer.function &&
       consumer.function->hasAttr("ftlpu.column_swiglu")) {
      std::set<I> busy;
      for(const auto &input:consumer.inputs)
        for(auto source:input.refs.producers())
          if(auto h=cache.find(source);h!=cache.end())
            for(auto slice:slices(h->second))busy.insert(slice);
      if(auto home=tryRoutes(busy,{},true))return home;
    }
  }
  if(index>=0 && index<I(planner.nodes.size()) &&
     (output>=0 || (output<=-100 && output>=-103 &&
                    planner.nodes[index].activationWindow>=0))) {
    const auto &current=planner.nodes[index];
    std::set<I> occupied;
    QueueSet projectionQueues;
    const auto reserve=[&](mlir::DictionaryAttr placement) {
      if(placement)for(auto slice:slices(placement))occupied.insert(slice);
    };
    if(current.opensActivationWindow) {
      // The already-materialized inputs to the concurrent activation include
      // both the first polynomial input and its final numerator operand.
      for(I j=index+1;j<I(planner.nodes.size()) && planner.nodes[j].activationWindow==index;++j)
        for(const auto &a:planner.nodes[j].inputs)for(const auto &source:a.refs.producers())
          if(source.first<index)if(auto h=cache.find(source);h!=cache.end())reserve(h->second);
    } else if(current.activationWindow>=0) {
      const auto &page=planner.nodes[current.activationWindow];
      for(auto p:page.in) {
        // The logical activation's placeholder slices may have no physical
        // reader. Prefer queues not used by any live K word of this page.
        if (auto words=p.getAs<mlir::ArrayAttr>("projection_source_segments")) {
          for (auto item:words) {
            auto word=llvm::cast<mlir::DictionaryAttr>(item);
            for (I slice:slices(word))projectionQueues.emplace(slice,field(word,"bank"));
          }
        } else reserve(p);
      }
      if(planner.columnQK) {
        // The page also reads a scale table. It may be packed into the
        // unused rows of a different activation or gamma allocation.
        for(const auto &[id,home]:live)if(id.first==-2)reserve(home);
      }
      for(auto p:page.out) {
        reserve(p);
        if(planner.columnPipeline)
          if(auto bands=p.getAs<mlir::ArrayAttr>("projection_row_bands"))
            for(auto band:bands)reserve(llvm::cast<mlir::DictionaryAttr>(band));
      }
      occupied.insert(weightSlotSlices.begin(),weightSlotSlices.end());
      // A FIFO gather or mirror can overlap its sibling activation only
      // if the earlier result is not sitting on the gather's read port.
      // Prefer distinct groups of slices, including future operands whose
      // producers have already been bound. The calendar is authoritative
      // when a crowded target requires sharing and serial execution.
      if (residentPageRoute(planner.nodes[current.activationWindow])) {
        for(I j=current.activationWindow+1;j<I(planner.nodes.size());++j) {
          const auto &peer=planner.nodes[j];
          if(peer.activationWindow!=current.activationWindow)break;
          if(j==index)continue;
          for(const auto &input:peer.inputs)for(auto source:input.refs.producers())
            if(source.first<index)if(auto it=cache.find(source);it!=cache.end())reserve(it->second);
          if(j<index) {
            for(auto home:peer.out)reserve(home);
            for(auto home:peer.workspaces)reserve(home);
          }
        }
      }
    }
    if(!projectionQueues.empty()) {
      // Prefer disjoint ports. The queue-only fallback allows a shorter
      // transfer on the opposite bank to fit between two K words.
      std::set<I> ports;
      for(const auto &queue:projectionQueues)ports.insert(queue.first);
      auto combined=ports;
      combined.insert(occupied.begin(),occupied.end());
      if(auto home=tryRoutes(combined))return home;
      if(auto home=tryRoutes(ports))return home;
      if(auto home=tryRoutes({},projectionQueues))return home;
    }
    if(!occupied.empty())
      if(auto home=tryRoutes(occupied))return home;
  }
  // A split BF16 word is bound before its projection result is allocated.
  // Prefer a different queue from each reader's provisional drain so that
  // the projection can capture the original word. Keep the regular request
  // as the fallback and recheck the final drain against every source.
  if (weightPingPong && planner.stripedBiasedAttention && output==0 &&
      index>=0 && index<I(planner.nodes.size()) && prototype &&
      planner.nodes[index].activationWindow<0 && projectionWordReaders.count(key) &&
      splitRowProjectionSource(key)) {
    std::set<Key> drains;
    for (I reader:projectionWordReaders.at(key)) {
      const auto &page=planner.nodes.at(reader);
      if (reader<=index || page.projectionPageFamily<0 || page.parallel>=0)continue;
      for (I oi=0;oi<I(page.out.size());++oi) {
        auto result=page.out[oi];
        if (!result || retainsMxmAccumulator({reader,oi}) ||
            text(result,"kind")!="fp32_hemisphere_pair_planar")continue;
        for (I id:slices(result))drains.insert({id,field(result,"bank")});
      }
    }
    if(!drains.empty())
      if(auto home=tryRoutes({},drains,true))return home;
  }
  auto baseline=resources.allocate(request);
  if(!tryIndependentOutputRows || !baseline || index<=0 || output<0 || !prototype || tightFitMemory ||
     weightPingPong || index>=I(planner.nodes.size()))
    return baseline;
  auto &node=planner.nodes[index];
  if(output>=I(node.out.size()) || prototype!=node.out[output])return baseline;
  auto policy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
  if(policy && !policy.getValue())return baseline;

  const auto ordinary=[](const Node &n) {
    return n.module && independentRegion(n);
  };
  if(!ordinary(node))return baseline;
  I peerIndex=index-1;
  while(peerIndex>=0 && !planner.nodes[peerIndex].module)--peerIndex;
  if(peerIndex<0)return baseline;
  const auto &peer=planner.nodes[peerIndex];
  if(!ordinary(peer))return baseline;
  // A view at or after the peer can transitively reference its output.
  for(const auto &input:node.inputs)
    for(auto source:input.refs.producers())
      if(source.first>=peerIndex)return baseline;

  const auto limits=fc::analysis::memoryResourceLimits(s.target);
  fc::analysis::MemoryResourcePlanner peerRows(limits);
  for(const auto *placements:{&peer.in,&peer.workspaces,&peer.out})
    for(auto p:*placements)
      if(!fc::analysis::addMemoryPlacementConstraint(peerRows,s.target,p,
            "independent.kernel.rows",request.live_start,request.live_end))
        return baseline;
  const auto sharesRoute=[&](const fc::analysis::MemoryResourceRegion &r) {
    return (r.hemispheres&baseline->hemispheres) &&
        llvm::any_of(r.banks,[&](I bank){return contains(baseline->banks,bank);}) &&
        llvm::any_of(r.slices,[&](I slice){return contains(baseline->slices,slice);});
  };
  const bool clashes=llvm::any_of(peerRows.regions(),[&](const auto &r) {
    return sharesRoute(r) && r.base_row<baseline->base_row+baseline->rows &&
        baseline->base_row<r.base_row+r.rows;
  });
  if(!clashes)return baseline;

  // allocate() appends its selected region after the constraints. Reuse
  // those constraints, but replace the one tentative output placement.
  fc::analysis::MemoryResourcePlanner alternative(limits);
  const auto &original=resources.regions();
  for(size_t i=0;i+1<original.size();++i)
    if(!alternative.addConstraint(original[i]))return baseline;
  for(const auto &r:peerRows.regions())
    if(sharesRoute(r) && !alternative.addConstraint(r))return baseline;
  auto trial=request;
  std::erase_if(trial.candidates,[&](const auto &c) {
    return c.slices!=baseline->slices || c.banks!=baseline->banks ||
        c.hemispheres!=baseline->hemispheres;
  });
  auto selected=alternative.allocate(trial);
  if(!selected || selected->base_row==baseline->base_row)return baseline;
  placedIndependentOutputRows=true;
  node.accessPlans.push_back(J{{"decision","independent_output_rows"},{"output",output},
      {"peer",peerIndex},{"original_base_row",baseline->base_row},{"base_row",selected->base_row}});
  resources=std::move(alternative);
  return selected;
}
