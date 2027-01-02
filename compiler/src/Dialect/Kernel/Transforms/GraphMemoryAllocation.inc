// Linker methods for the physical binding stage.
  mlir::DictionaryAttr
  allocate(Key key, const Tensor &t, std::string hemisphere = "west",
           I packed = -1, mlir::DictionaryAttr prototype = {},
           const std::vector<mlir::DictionaryAttr> &forbiddenQueues = {},
           const std::vector<mlir::DictionaryAttr> &exportSources = {},
           llvm::ArrayRef<I> concurrentReadSlices = {},
           bool sharePrePvQueues = false, bool preferInwardTap = false,
           bool tryPeerReceive = false, std::optional<Key> waveSource = {}) {
    if (prototype)
      hemisphere = text(prototype, "hemisphere");
    const auto *fixed=columnHome(key);
    if(fixed)hemisphere=fixed->side;
    if (packed < 0)
      packed = t.shape.back() % s.target.memory().bytes_per_word == 0;
    I rows = prototype ? field(prototype, "instruction_count")
                       : packed ? (t.size() / t.shape.back()) * ((t.shape.back() + s.target.memory().bytes_per_word - 1)
                                                  / s.target.memory().bytes_per_word) : t.size(),
      planes = prototype          ? I(slices(prototype).size())
               : t.dtype == "f32" ? 4
                                  : 2,
      depth = s.target.memory().sram_depth_rows;
    // Value-x16 may repeat the same physical slice group for different head
    // blocks. Those blocks occupy different rows, already covered by rows;
    // repeated routing entries are not additional physical byte planes.
    V valueSliceMap;
    if(prototype && text(prototype,"kind")=="fp16_value_x16") {
      V unique;
      for(I slice:slices(prototype)) {
        auto it=std::find(unique.begin(),unique.end(),slice);
        if(it==unique.end()) {valueSliceMap.push_back(unique.size());unique.push_back(slice);}
        else valueSliceMap.push_back(it-unique.begin());
      }
      planes=unique.size();
    }
    // Final view materialization starts after all native kernels. Earlier
    // kernel scratch reservations must not prevent reusing their SRAM here.
    // Nonzero external state is uploaded before the first node, even when
    // its recurrence consumer appears much later. Earlier native scratch
    // must not overwrite that ingress image while projections/norms run.
    const bool initialState = key.first == -4
        && planner.nodes[key.second].recurrent
        && planner.nodes[key.second].inputs.size()>5
        && planner.nodes[key.second].inputs[5].external()
        && llvm::any_of(planner.nodes[key.second].inputs[5].data,
                        [](uint8_t byte) { return byte != 0; });
    I born = key.first >= 0 ? key.first
                   : key.first == -4 ? (initialState ? 0 : key.second)
                   : key.first == -3 ? I(planner.nodes.size()) : 0;
    const bool captureStorage=key.second==-630 && captureBirth.count(key.first);
    if(captureStorage)born=captureBirth.at(key.first);
    I dead = last.count(key) ? last.at(key) : planner.nodes.size();
    // A directly consumed producer is read concurrently with that consumer's
    // weight domain. Disjoint SRAM rows do not permit two MEM reads on one ICU.
    // Prove this at producer placement, before the consumer adopts its home.
    struct ConsumerQueue { mlir::DictionaryAttr home; fc::analysis::MemoryAccessInterval access; };
    std::vector<ConsumerQueue> consumerConcurrentQueues;
    std::vector<fc::analysis::MemoryAccessInterval> accesses;
    bool knownAccesses=key.first>=0 && key.first<I(planner.nodes.size())
        && bool(planner.nodes[key.first].module);
    if(key.first>=0)accesses.push_back(accessStage(key.first));
    // A depthwise coefficient table is uploaded before the graph and
    // remains live through the final use. It occupies its eight read
    // queues only while the consuming filters run. Include every use
    // of this argument view, including repeated and parallel stages.
    if (key.first==-2 && prototype && text(prototype,"kind")=="fp16_depthwise_kernel4" &&
        planner.isArgument(t) && (t.sourceContiguous || !t.sourceView.empty())) {
      bool exact=true;
      for (I i=0;i<I(planner.nodes.size());++i) {
        const auto &reader=planner.nodes[i];
        for (I j=0;j<I(reader.inputs.size());++j) {
          const auto &arg=reader.inputs[j];
          if (!arg.external() || arg.constant!=t.constant) continue;
          if (t.sourceContiguous) {
            if (!arg.sourceContiguous) {exact=false;break;}
            if (arg.sourceOffset>=t.sourceOffset+t.size() || t.sourceOffset>=arg.sourceOffset+arg.size()) continue;
          } else {
            // A replicated coefficient tile gets its own upload, identified by
            // the complete logical view used in GraphInputBinding. Equal views
            // share the lease. Distinct views still reserve separate SRAM rows.
            if (arg.sourceOffset!=t.sourceOffset || arg.sourceView!=t.sourceView ||
                arg.dtype!=t.dtype || arg.shape!=t.shape) continue;
            if (!reader.replicatedBf16Words || arg.sourceContiguous || j!=1) {exact=false;break;}
          }
          if (!reader.module || reader.projectionConvGroup>=0 || j>=I(reader.in.size()) ||
              !reader.in[j] || text(reader.in[j],"kind")!="fp16_depthwise_kernel4" ||
              arg.sourceOffset!=t.sourceOffset || arg.shape!=t.shape) {exact=false;break;}
          accesses.push_back(accessStage(i));
        }
        if (!exact) break;
      }
      knownAccesses=exact && !accesses.empty() && dead<I(planner.nodes.size());
    }
    const auto users=consumersByValue.find(key);
    if (key.first>=0 && users!=consumersByValue.end())
      for (I user:users->second) {
        if (user<=key.first) continue;
        if (user>dead) break;
        auto& consumer=planner.nodes[user];
        // Virtual views/joins can forward a storage alias to later users.
        // Until those alias accesses are traced transitively, keep the old
        // whole-residency reservation rather than treating the view as a drain.
        knownAccesses &= bool(consumer.module);
        const auto access=accessStage(user);
        accesses.push_back(access);
        if (consumer.function)
          for (I i=0;i<I(consumer.inputs.size());++i) {
            const auto reader=stateFeedbackReads.find({user,i});
            if (reader==stateFeedbackReads.end() || reader->second.source!=key) continue;
            if (consumer.function->hasAttr("ftlpu.vector_register_temporaries"))
              for (auto scratch:consumer.workspaces) consumerConcurrentQueues.push_back({scratch,access});
            if (!tightFitMemory) continue;
            for (const auto &slot:consumer.inputSlots[i]) {
              auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
              if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
              const bool lhs=slot.attr=="ftlpu.vector_lhs_placement";
              if (llvm::isa<mlir::BlockArgument>(lhs?alu.getRhs():alu.getLhs())) continue;
              if (auto scratch=alu->getAttrOfType<mlir::DictionaryAttr>(
                      lhs?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement"))
                consumerConcurrentQueues.push_back({slot.reflect(scratch),access});
            }
          }
        auto query=flashQueryReaders.find(key);
        if (query!=flashQueryReaders.end() && query->second.count(user)) {
          for (auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
          for (size_t port=1;port<consumer.in.size();++port)
            consumerConcurrentQueues.push_back({consumer.in[port],access});
        }
        for (auto input:consumer.in)
          if (text(input,"kind")=="w8a16_mxm_weight_striped")
            consumerConcurrentQueues.push_back({input,access});
        // Conv streams its causal input while writing the partial MAC image.
        // Both members of a paired Conv group contribute their reflected
        // private queues; row-disjoint direct ingress is still a conflict.
        if (consumer.function && !consumer.function.getOps<fc::tensor::DepthwiseConv1DTaskOp>().empty())
          for(auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
        if(consumer.localNormalizationRows)
          for(auto workspace:consumer.workspaces)
            consumerConcurrentQueues.push_back({workspace,access});
      }
    if(key.first>=0 && dead==I(planner.nodes.size()))accesses.push_back({dead,dead+1});
    if(!knownAccesses)accesses.clear();
    // A concurrent projection and its consumer groups can touch native
    // scratch throughout the same physical interval. Enclose that interval
    // when testing fixed (non-allocator) workspace row reservations.
    if(born>=0 && born<I(planner.nodes.size()) && planner.nodes[born].projectionConvGroup>=0)
      born=planner.nodes[born].projectionConvGroup;
    if(dead>=0 && dead<I(planner.nodes.size()) && planner.nodes[dead].projectionConvGroup>=0) {
      const I group=planner.nodes[dead].projectionConvGroup;
      while(dead+1<I(planner.nodes.size()) && planner.nodes[dead+1].projectionConvGroup==group)++dead;
    }
    for(auto access:accesses) {
      born=std::min(born,access.begin);
      dead=std::max(dead,access.end-1);
    }
    V pairs;
    // Keep immutable constants in activation storage where possible. Filling
    // the small free tails of all weight slice groups fragments the 16-slice
    // layouts required by the following RMSNorm/projection consumers.
    if (key.first == -2)
      for (I first=0; first+planes<=s.target.memory().w8a16_weight_slice_base; first+=2)
        pairs.push_back(first);
    if (prototype)
      pairs.push_back(slices(prototype).front());
    for (I first = fc::target::NativeProjectionTiming::graphResultBase;
         first <= s.target.memory().slices_per_hemisphere - planes; first += 2)
      pairs.push_back(first);
    for (I first = 8; first <= fc::target::NativeProjectionTiming::graphResultBase - planes; first += 2)
      pairs.push_back(first);
    if (hemisphere == "west" || prototype)
      for (I first = 0; first <= 8 - planes; first += 2)
        pairs.push_back(first);
    if (weightPingPong)
      for (I first=0;first+planes<=s.target.memory().slices_per_hemisphere;first+=2)
        pairs.push_back(first);
    if (weightPingPong && planes<=4)
      std::stable_sort(pairs.begin(),pairs.end(),[&](I a,I b) {
        const auto touches=[&](I first) { return llvm::any_of(range(planes,first),
            [&](I slice){return weightSlotSlices.count(slice)!=0;}); };
        return touches(a)<touches(b);
      });
    // Place one-sided sources outside the mirrored consumers when possible.
    // They can then tap the inward stream before it crosses the centre.
    // This only ranks candidates, preserving all SRAM and queue exclusions.
    if (preferInwardTap)
      std::stable_sort(pairs.begin(),pairs.end(),[&](I x,I y){return x/s.group>y/s.group;});
    // A mirrored operand can take one inward read and two writes when
    // each destination byte is strictly nearer the centre than its source.
    // Rank legal homes only; the allocator still checks queues and liveness.
    if (key.second==0 && !prototype && hemisphere=="both" && planes==2 &&
        preferMirroredTap(key.first)) {
      const auto first=planner.nodes[key.first].inputs[0].refs.front();
      auto home=cache.find({first.node,first.output});
      if(home!=cache.end() && text(home->second,"kind")=="fp16_hemisphere_pair_planar") {
        const auto ss=slices(home->second);
        if(ss.size()==2)std::stable_partition(pairs.begin(),pairs.end(),[&](I dst){
          return dst/s.group<ss[0]/s.group && (dst+1)/s.group<ss[1]/s.group &&
              !weightSlotSlices.count(dst) && !weightSlotSlices.count(dst+1);
        });
      }
    }
    // Retained values and planar C2C inputs normally use bank 1. A full-bank
    // initial state must also be allowed to use bank 0 when it is free for
    // the entire input lifetime. C2C and native input bindings carry the bank;
    // no upload or consumer assumes bank 1. Keep bank 1 as the first choice
    // and apply exactly the same workspace/queue checks to the fallback.
    const bool txExport=key.first==-3 && !exportSources.empty();
    const bool bankFallback = (key.first >= 0 || txExport ||
        (key.first == -2 && s.planarTransport())) &&
        !(prototype && field(prototype,"bank_tile_rows"));
    std::vector<std::pair<I,I>> homes;
    for(I bank:{I(1),I(0)})if(bank==1 || bankFallback)
      for(I first:pairs)homes.emplace_back(bank,first);
    // In a shared window, a whole KV ring is live at ingress. Exhaust
    // both banks on the outer groups before occupying an inward tap port.
    if(preferInwardTap && !pairedWindows.empty() && bankFallback)
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b) {
        return a.second/s.group>b.second/s.group;
      });
    // Preserve space in the preferred output bank for all stripes. FP32
    // temporaries are private to the multiply/cast pair and can use either.
    if(scaleTemporaries.count(key)) {
      // Short round trips to VXM also leave the far-side MXM drain free.
      std::stable_sort(homes.begin(),homes.end(),[](Key a,Key b){return a.second<b.second;});
      std::stable_partition(homes.begin(),homes.end(),[](Key h){return h.first==0;});
    }
    if(key.first>=0 && key.second>=0 && key.first<I(planner.nodes.size())) {
      const auto &locals=planner.nodes[key.first].fifoOutputLocalMxm;
      if(key.second<I(locals.size()))
        std::stable_partition(homes.begin(),homes.end(),[&](const auto &home) {
          return (home.second/planes)%s.target.throughput().mxms_per_hemisphere==locals[key.second];
        });
    }
    if (auto peers=prefetchPeers.find(key); peers!=prefetchPeers.end()) {
      std::set<Key> busy;
      for (const auto &peer:peers->second) {
        auto source=cache.find(peer);
        if (source==cache.end()) continue;
        const auto home=source->second;
        for (I slice:slices(home)) busy.emplace(field(home,"bank"),slice);
      }
      // A different bank still shares the MEM slice port. Keep successive
      // assemblies and drains near their peers but on separate ports.
      if(matrixAlternates.count(key)) {
        const auto rank=[&](Key h) {
          I distance=s.target.memory().slices_per_hemisphere;
          for(auto peer:busy) {
            const I slice=peer.second;
            if(slice>=h.second && slice<h.second+planes)return std::make_pair(true,I(0));
            distance=std::min<I>(distance,std::abs(h.second-slice));
          }
          return std::make_pair(false,distance);
        };
        std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
      }
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        for (I p=0; p<planes; ++p)
          if (busy.count({candidate.first,candidate.second+p}) ||
              (scaleOverlapHomes.count(key) && busy.count({1-candidate.first,candidate.second+p}))) return false;
        return true;
      });
    }
    if(scoreStripe.count(key) || windowAuxiliary.count(key.first) || (windowOwner.count(key.first) &&
         key.first!=pairedWindows.at(windowOwner.at(key.first)).transpose)) {
      // A FIFO can read the keys again as values while the scores are
      // normalized. Preserve those slice ports on both banks. Spill away
      // from the read band, leaving adjacent pairs for FIFO writeback.
      const bool score=scoreStripe.count(key)!=0;
      const I owner=score?tileReaders.at(key).front().first:
          windowOwner.count(key.first)?windowOwner.at(key.first):windowAuxiliary.at(key.first);
      std::set<I> reads,operands;
      for(auto src:pairedWindows.at(owner).scores)
        for(auto ref:planner.nodes[src.first].inputs.front().refs.producers())
          if(auto it=cache.find(ref);it!=cache.end())
            for(I id:slices(it->second))reads.insert(id);
      for(auto port:forbiddenQueues)
        for(I id:slices(port))operands.insert(id);
      // Contiguous KQ stripes reuse K. Their first two results may
      // arrive while the preceding context multiply still has live
      // scratch and RNE writes. Prefer free ports without pinning rows.
      const auto &window=pairedWindows.at(owner);
      I anchor=-1;
      std::set<I> draining;
      if(spreadQueries && score && !reads.empty()) {
        const I count=window.scores.size(),first=window.scores.front().first;
        const bool reused=first+count==owner;
        const bool early=window.scores.back().first+1<owner;
        if(reused || early)anchor=*reads.begin()-(count+I(early))*planes;
        if(reused && key.first<first+2) {
          if(auto prev=packedChains.find(first-1);prev!=packedChains.end()) {
            const auto collect=[&](I slot) {
              if(auto it=cache.find({prev->first,slot});it!=cache.end())
                for(I id:slices(it->second))draining.insert(id);
            };
            collect(0);
            for(I c=0;c<prev->second.count;++c) {
              collect(-17-c);
              if(c)collect(-200-c);
            }
          }
        }
      }
      if(spreadQueries && !score && key.first==window.shifted) {
        const auto &query=planner.nodes[window.scores.front().first].inputs[1];
        for(Key source:query.refs.producers())
          if(auto it=cache.find(source);it!=cache.end())
            for(I id:slices(it->second))draining.insert(id);
      }
      const auto rank=[&](Key h) {
        bool clashes=false,shared=false;
        for(I j=0;j<planes;++j) {
          clashes|=reads.count(h.second+j)!=0 || draining.count(h.second+j)!=0;
          shared|=operands.count(h.second+j)!=0;
        }
        const I limit=s.target.memory().slices_per_hemisphere;
        const bool inner=reads.empty() || h.second+planes<=*reads.begin();
        const I scoreRank=anchor<0?limit-h.second:std::abs(h.second-anchor);
        const I order=inner?(score?scoreRank:h.second):2*limit-h.second;
        return std::make_tuple(clashes,shared,h.first!=1,order);
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
    }
    if(scaleStripePeers.count(key) && prototype)
      std::stable_partition(homes.begin(),homes.end(),[&](Key h){return h.first==field(prototype,"bank");});
    // Prefer different physical ports even when the logical live ranges
    // do not overlap. Reusing a just-retired Softmax row introduces a WAR
    // from the final probability cast to an otherwise independent V gather.
    if(key.first>=0 && key.first<I(planner.nodes.size()) && key.second==0 &&
       planner.nodes[key.first].mirroredJoin && !pairedWindows.empty()) {
      const auto window=pairedWindows.lower_bound(key.first);
      if(window!=pairedWindows.begin()) {
        const auto &w=std::prev(window)->second;
        if(w.cast<key.first && key.first<w.transpose) {
          std::set<I> active;
          for(I i:{w.scale,w.peak,w.shifted,w.cast})
            if(auto found=windowHomes.find(i);found!=windowHomes.end())
              for(auto h:found->second)for(I id:slices(h))active.insert(id);
          std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
            for(I i=0;i<planes;++i)if(active.count(h.second+i))return false;
            return true;
          });
        }
      }
    }
    // An external operand is stored as an ingress binding. Recover its
    // producer for soft port ranking, never for lifetime or alias checks.
    if (auto peers=widePortPeers.find(waveSource.value_or(key)); peers!=widePortPeers.end()) {
      std::set<I> busy;
      for (const auto &peer:peers->second)
        if (auto home=cache.find(peer); home!=cache.end())
          for (I slice:slices(home->second)) busy.insert(slice);
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        for (I p=0;p<planes;++p) if (busy.count(candidate.second+p)) return false;
        return true;
      });
    }
    if(scaleStripePeers.count(key) && prefetchPeers.count(key)) {
      std::set<I> busy;
      for(auto peer:prefetchPeers.at(key))
        if(auto h=cache.find(peer);h!=cache.end())
          for(I id:slices(h->second))busy.insert(id);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        for(I j=0;j<planes;++j)if(busy.count(h.second+j))return false;
        return true;
      });
    }
    // Keep query ingress clear of the low-numbered Softmax queues.
    // Prefer the first pair past the mirrored K stripe band, in the
    // alternate bank. Capacity and simultaneous read checks still apply.
    if(key.first==-2 && prototype && text(prototype,"kind")=="token_partition_east_first_planar" &&
       !pairedWindows.empty() && planes==2) {
      const I preferred=s.target.throughput().mxm_rows+planes*I(pairedWindows.begin()->second.scores.size());
      const auto rank=[&](Key h){return std::make_tuple(spreadQueries && h.second<preferred,h.first,std::abs(h.second-preferred));};
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
    }
    // The reciprocal can be expanded while PV is still running. Avoid
    // competing for either a live PV operand or a result drain.
    if(auto it=scaleTapSources.find(key);it!=scaleTapSources.end()) {
      std::set<I> ports;
      for(Key peer:it->second)if(auto h=cache.find(peer);h!=cache.end())
        for(I id:slices(h->second))ports.insert(id);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h){
        for(I i=0;i<planes;++i)if(ports.count(h.second+i))return false;
        return true;
      });
    }
    // An adjacent inward tap and the preceding peer drain can share
    // an epoch only on disjoint slices. Prefer such a result placement
    // while keeping all original candidates for allocation and replay.
    if(weightPingPong && key.first>=0 && key.second==0 &&
       key.first+1<I(planner.nodes.size()) && t.dtype=="bf16" && planes==2 &&
       hemisphere=="both" && t.shape.size()==2 && 2*t.shape[0]==s.target.memory().bytes_per_word &&
       t.shape[1]==2*s.target.memory().bytes_per_word) {
      const auto &writer=planner.nodes[key.first];
      const auto &next=planner.nodes[key.first+1];
      auto enabled=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
      if((!enabled || enabled.getValue()) && writer.replicateColumns &&
         writer.pairedColumnReader>=0 && writer.parallel<0 && !writer.deviceTaskDrain &&
         writer.outputs.size()==1 && !writer.projectionPageSum &&
         next.pairedColumnReader>=0 && next.inputs.size()==2 && next.in.size()==2 &&
         next.function && next.function->hasAttr("ftlpu.row_chain_planes") &&
         next.inputs[1].dtype=="bf16" && next.inputs[1].shape==t.shape &&
         !next.inputs[1].external() && next.in[1] &&
         text(next.in[1],"kind")=="fp16_pair_planar" && text(next.in[1],"hemisphere")=="both") {
        const auto sources=next.inputs[1].refs.producers();
        if(sources.size()==1) {
          const auto h=cache.find(*sources.begin());
          if(h!=cache.end() && text(h->second,"kind")=="fp16_hemisphere_pair_planar") {
            const auto from=slices(h->second), to=slices(next.in[1]);
            if(from.size()==2 && to.size()==2 && from[0]/s.group>to[0]/s.group &&
               from[1]/s.group>to[1]/s.group)
              std::stable_partition(homes.begin(),homes.end(),[&](Key slot) {
                for(I id:{slot.second,slot.second+1})
                  if(llvm::is_contained(from,id) || llvm::is_contained(to,id))return false;
                return true;
              });
          }
        }
      }
    }
    // A paired row-chain RHS can tap both sides from one inward read.
    // Try both banks before settling for a relay. Keep the original order
    // within each class and leave all queue and lifetime checks in place.
    if (key.first>=0 && key.second>=0 && prototype &&
        t.dtype=="bf16" && planes==2 && hemisphere=="both" &&
        text(prototype,"kind")=="fp16_hemisphere_pair_planar") {
      const auto policy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
      const auto users=tileReaders.find(key);
      if ((!policy || policy.getValue()) && users!=tileReaders.end()) {
        I groups[2]={-1,-1};
        for (Key port:users->second) {
          const auto &reader=planner.nodes[port.first];
          if (port.second!=1 || reader.pairedColumnReader<0 || !reader.function ||
              !reader.function->hasAttr("ftlpu.row_chain_planes") ||
              reader.inputs.size()!=2 || reader.in.size()!=2) continue;
          const auto &rhs=reader.inputs[1];
          const auto dst=reader.in[1];
          if (rhs.dtype!="bf16" || rhs.shape.size()!=2 ||
              rhs.shape[1]!=2*s.target.memory().bytes_per_word || !dst ||
              text(dst,"kind")!="fp16_pair_planar" || text(dst,"hemisphere")!="both" ||
              dst.get("native_read_home") || dst.get("planar_read") ||
              dst.get("storage_offset") || dst.get("storage_shape")) continue;
          const auto ids=slices(dst);
          if (ids.size()==2)
            for (I p=0;p<2;++p) groups[p]=std::max(groups[p],ids[p]/s.group);
        }
        if (groups[0]>=0 && groups[1]>=0)
          std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
            return h.second/s.group>groups[0] && (h.second+1)/s.group>groups[1] &&
                   !weightSlotSlices.count(h.second) && !weightSlotSlices.count(h.second+1);
          });
      }
    }
    // Transpose panels live across two successive captures. Prefer
    // secondary storage away from the long-lived projection results.
    // Even across banks, the previous tail and the two incoming panels
    // need separate slice ports to overlap. Preserve every legal fallback.
    if (bankFallback && planes==2 && packed && !prototype && !txExport &&
        hemisphere=="east" && key.first>=0 && key.first<I(planner.nodes.size()) &&
        key.second>=0 && planner.nodes[key.first].fifoPanelRows>0) {
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        if (h.first!=0 || weightSlotSlices.count(h.second) ||
            weightSlotSlices.count(h.second+1)) return false;
        for (const auto port:forbiddenQueues) if (port)
          for (I id:slices(port))
            if (id==h.second || id==h.second+1) return false;
        return true;
      });
    }
    if (!concurrentReadSlices.empty())
      std::stable_partition(homes.begin(),homes.end(),[&](const Key &candidate) {
        return llvm::none_of(concurrentReadSlices,[&](I slice) {
          return candidate.second<=slice && slice<candidate.second+planes;
        });
      });
    if(txExport) {
      const I group=s.target.streams().mem_slices_per_register_group;
      const I tx=s.target.streams().mem_boundary_register_columns-1;
      // TX taps the last MEM boundary; each plane starts at its group's
      // forward output boundary. Minimize the longest route, then their sum.
      const auto cost=[&](I first) {
        I worst=0,total=0;
        for(I plane=0;plane<planes;++plane) {
          const I hops=tx-((first+plane)/group+1);
          worst=std::max(worst,hops);total+=hops;
        }
        return std::make_pair(worst,total);
      };
      std::stable_sort(homes.begin(),homes.end(),[&](auto a,auto b) {
        return cost(a.second)<cost(b.second);
      });
    }
    // Keep long-lived local BF16 fragments out of the primary bank used
    // for short vector temporaries and active projection windows. Only
    // reorder legal candidates for a single proven local reader.
    if(bankFallback && planes==2 && packed && !prototype && !txExport &&
       hemisphere=="both" && key.first>=0 &&
       (key.second==-501 || key.second==-503 || key.second==-505) &&
       users!=consumersByValue.end() && users->second.size()==1) {
      const I user=users->second.front();
      auto local=localColumnInputs.find({user,0});
      if(user>key.first+1 && local!=localColumnInputs.end() &&
         local->second==Key{key.first,0}) {
        const auto &dst=planner.nodes.at(user);
        const auto rhs=dst.in.size()==2?dst.in[1]:mlir::DictionaryAttr{};
        std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
          if(h.first!=0 || weightSlotSlices.count(h.second) ||
             weightSlotSlices.count(h.second+1))return false;
          if(rhs && field(rhs,"bank")==h.first)
            for(I sl:slices(rhs))
              if(sl==h.second || sl==h.second+1)return false;
          return true;
        });
      }
    }
    // Prefer a pair of output queues that do not obstruct the earlier
    // projection's writeback. This only ranks candidates. The physical
    // window still requires both halves, the two consumers and their full
    // stream and memory reservations to be checked after allocation.
    if(weightPingPong && key.first>=4 &&
       key.first+2<I(planner.nodes.size()) && !txExport && planes==4 &&
       hemisphere=="both" && planner.nodes[key.first+2].preferPairedSeedWindow &&
       ((key.second==0 && rows==s.target.memory().bytes_per_word) ||
        (key.second==-501 && packed && !prototype && rows>0 &&
         rows*8==s.target.memory().bytes_per_word))) {
      const auto &anchor=planner.nodes[key.first-4];
      if(anchor.out.size()==1 && anchor.out[0]) {
        const auto drain=slices(anchor.out[0]);
        std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
          for(I p=h.second;p<h.second+planes;++p)
            if(weightSlotSlices.count(p) || dynamicPageSlices.count(p) ||
               llvm::is_contained(drain,p))return false;
          return true;
        });
      }
    }
    // A full result can occupy the same ports as the pending high half
    // even if their rows do not overlap. Prefer a different bank or slice
    // group for the seed and the following refinement. Leave the original
    // choices available if the alternatives cannot hold this result.
    if(key.first>0 && key.second==0 && !txExport &&
       planes==4 && rows==s.target.memory().bytes_per_word && hemisphere=="both") {
      for(I inv:{key.first,key.first+1}) {
        if(inv<2 || inv>=I(planner.nodes.size()) ||
           !planner.nodes[inv].preferSplitSeedAssembly)continue;
        auto half=cache.find(Key{inv-2,-501});
        if(half==cache.end() || 4*field(half->second,"instruction_count")!=rows ||
           text(half->second,"kind")!="fp32_quad_planar" ||
           text(half->second,"hemisphere")!="both")continue;
        if(inv==key.first) {
          auto stage=cache.find(Key{inv-1,-500});
          if(stage==cache.end() || stage->second!=half->second)continue;
        }
        const auto ids=slices(half->second);
        const I bank=field(half->second,"bank");
        std::stable_partition(homes.begin(),homes.end(),[&](Key choice) {
          return choice.first!=bank || llvm::none_of(ids,[&](I slice) {
            return choice.second<=slice && slice<choice.second+planes;
          });
        });
      }
    }
    // Prefer the queue already holding the high half. This only permutes
    // existing choices. All simultaneous ports and lifetimes still apply,
    // and bindSplitPeerRhs checks the final row address before forwarding.
    if(planes==4 && packed && !prototype && !txExport && hemisphere=="both" &&
       rows>0 && rows*4==s.target.memory().bytes_per_word && key.first>=1 &&
       (key.second==-500 || key.second==-501)) {
      const I inverse=key.first+(key.second==-500);
      if(inverse>=2 && inverse<I(planner.nodes.size()) &&
         planner.nodes[inverse].preferSplitSeedAssembly) {
        auto prev=cache.find(Key{inverse-2,-501});
        auto staged=cache.find(Key{inverse-1,-500});
        if(prev!=cache.end() && field(prev->second,"instruction_count")==rows &&
           (inverse!=key.first || (staged!=cache.end() && staged->second==prev->second))) {
          auto ids=slices(prev->second);
          if(ids.size()==4 && ids==range(4,ids.front())) {
            const Key wanted{field(prev->second,"bank"),ids.front()};
            std::stable_partition(homes.begin(),homes.end(),
                [&](const Key &choice){return choice==wanted;});
          }
        }
      }
    }
    // Operator adapters declare residency, concurrent accesses and admissible
    // routes. The same planner used by Tensor lowering chooses every home.
    fc::analysis::MemoryResourcePlanner resources(fc::analysis::memoryResourceLimits(s.target));
    const auto protect=[&](mlir::DictionaryAttr p,llvm::StringRef name,I begin,I end,bool queue=false) {
      if(!fc::analysis::addMemoryPlacementConstraint(resources,s.target,p,name,begin,end,queue)) {
        llvm::errs()<<"invalid "<<name<<" ["<<begin<<","<<end<<"): "<<p<<"\n";
        throw GraphSramAllocationFailure("invalid resource constraint: "+name.str());
      }
    };
    // Three upper quarters of a mirrored BF16 input may sample an
    // existing transfer before its final write. Leave the normal set of
    // candidates intact when these inward queues are unavailable.
    if(weightPingPong && key.first>0 &&
       key.first<I(planner.nodes.size()) && !prototype && packed && planes==2 &&
       hemisphere=="both" && (key.second==-501 || key.second==-504 || key.second==-507) &&
       rows*8==s.target.memory().bytes_per_word && s.group>0 &&
       s.target.streams().streams_per_direction==32) {
      auto &n=planner.nodes[key.first];
      if(n.function && n.function->hasAttr("ftlpu.retained_row_lhs") &&
         n.inputs.size()==2 && n.in.size()==2 && n.in[1] &&
         n.inputs[1].dtype=="bf16" && n.inputs[0].dtype=="bf16" &&
         n.pairedColumnReader>=0 && n.parallel<0 && n.activationWindow<0 &&
         planner.nodes[key.first-1].replicateColumns &&
         text(n.in[1],"kind")=="fp16_pair_planar" && slices(n.in[1]).size()==2) {
        const auto ids=slices(n.in[1]);
        std::set<I> avoid=weightSlotSlices;
        for(auto q:forbiddenQueues)if(q)for(I id:slices(q))avoid.insert(id);
        for(auto q:planner.nodes[key.first-1].out)if(q)for(I id:slices(q))avoid.insert(id);
        const auto rank=[&](Key h) {
          for(I b=0;b<2;++b)
            if((h.second+b)/s.group>=ids[b]/s.group || avoid.count(h.second+b))return 2;
          return h.first==0?0:1;
        };
        std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){return rank(a)<rank(b);});
      }
    }
    if(captureStorage) {
      for(auto [until,home]:retiredCaptureHomes)
        if(until>=born)protect(home,"capture.overlap",born,until+1);
      // Rank the less congested bank first, with a preference for
      // inward queues that are not in use by this chain's row ports.
      std::map<I,I> pressure;
      for(const auto &[k,p]:cache)
        if(p && k.first>=born && k.first<key.first)
          for(I id:slices(p))++pressure[id];
      for(auto [bank,id]:homes)pressure.try_emplace(id,0);
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){
        return std::make_tuple(a.first,pressure.at(a.second),a.second)<
               std::make_tuple(b.first,pressure.at(b.second),b.second);
      });
    }
    // Separate long-lived activation reads from the fixed ingress and
    // staging ports. Distinct banks still share the physical slice.
    if(planner.streamValueProjection && key.first==-2 && packed && planes==2 &&
       hemisphere=="both" && rows>s.target.memory().bytes_per_word) {
      std::set<I> used(weightSlotSlices.begin(),weightSlotSlices.end());
      for(const auto &[id,home]:live)if(id.first==-2)
        for(auto slice:slices(home))used.insert(slice);
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        for(I i=0;i<planes;++i)if(used.count(h.second+i))return false;
        return true;
      });
    }
    // Smaller mirrored tables (including W8 scales) can be read at
    // the same time as larger tables and multiword projection inputs.
    // Prefer independent queues, retaining the full list as a fallback.
    if(planner.columnQK && planner.splitMxmResults && key.first==-2 &&
       hemisphere=="both" && rows<=s.target.memory().bytes_per_word && packed) {
      std::set<Key> active;
      for(const auto &[id,home]:live)
        if(id.first==-2 && field(home,"instruction_count")>rows)
          for(I slice:slices(home))active.insert({field(home,"bank"),slice});
      std::stable_partition(homes.begin(),homes.end(),[&](Key h) {
        for(I i=0;i<planes;++i)
          if(active.count({h.first,h.second+i}) || weightSlotSlices.count(h.second+i))return false;
        return true;
      });
    }
    for(const auto& entry:live)protect(entry.second,"graph.live",born,dead+1);
    // Operator-private queues are concurrent at production, not for the
    // entire residency of the retained result. Unknown/external requests
    // retain their conservative interval.
    const auto producerAccess=knownAccesses && key.first>=0?accessStage(key.first)
        :fc::analysis::MemoryAccessInterval{born,dead+1};
    if (auto peers=directReadQueuePeers.find(key); peers!=directReadQueuePeers.end())
      for (Key peer:peers->second)
        if (auto home=cache.find(peer); home!=cache.end())
          protect(home->second,"planned.independent_reader",producerAccess.begin,producerAccess.end,true);
    for(auto p:forbiddenQueues) {
      if (!sharePrePvQueues || !p.get("last_use_before_pv")) {
        protect(p,"operator.concurrent",producerAccess.begin,producerAccess.end,true);
        continue;
      }
      // All inputs are staged before execution. Earlier phases can share a
      // queue with V, but their stored words must survive the V ingress.
      if (auto segments=p.getAs<mlir::ArrayAttr>("segments")) {
        for (auto segment:segments) {
          mlir::NamedAttrList physical(p);
          for (auto attr:llvm::cast<mlir::DictionaryAttr>(segment))
            physical.set(attr.getName(),attr.getValue());
          protect(physical.getDictionary(&s.context),"attention.pre_pv",born,dead+1);
        }
      } else protect(p,"attention.pre_pv",born,dead+1);
    }
    for(auto q:consumerConcurrentQueues)protect(q.home,"consumer.concurrent",q.access.begin,q.access.end,true);
    for(const auto& busy:exclusiveReadQueues)
      if(key!=busy.owner)protect(busy.p,"exclusive.read",busy.begin,busy.end+1,true);
    const auto addRegion=[&](std::string name,I slice,I bank,unsigned side,I row,I count,I begin,I end) {
      if(!resources.addConstraint({name,{slice},{bank},side,row,count,begin,end,true,false}))
        throw GraphSramAllocationFailure("invalid native resource reservation: "+name+
            " slice="+std::to_string(slice)+" bank="+std::to_string(bank)+
            " side="+std::to_string(side)+" rows="+std::to_string(row)+"+"+std::to_string(count)+
            " live="+std::to_string(begin)+".."+std::to_string(end)+
            (begin>=0 && begin<I(planner.nodes.size())?" node="+planner.nodes[begin].name:""));
    };
    for(const auto& [location,ranges]:native)
      for(auto [begin,end]:ranges)addRegion("transport.workspace",location.second,1,
          fc::analysis::memoryHemisphereMask(location.first),begin,end-begin,0,I(planner.nodes.size())+1);
    // Each candidate resides at a fixed address for this whole allocation.
    // A scratch row used anywhere in that interval excludes the same address
    // once, even if many tiled kernels reuse it. Preserve distinct row ends,
    // which the placement policy uses as candidate starting addresses.
    const auto protectScratch=[&](const auto &byLocation,I bank) {
      for(const auto &[location,ranges]:byLocation) {
        auto it=std::lower_bound(ranges.begin(),ranges.end(),born,
            [](const TimedWorkspace &r,I node){ return r.node<node; });
        std::set<Key> seen;
        for(; it!=ranges.end() && it->node<=dead; ++it)
          if(seen.emplace(it->begin,it->end).second)
            addRegion("native.workspace",location.second,bank,
                fc::analysis::memoryHemisphereMask(location.first),it->begin,
                it->end-it->begin,born,dead+1);
      }
    };
    protectScratch(nativeBank0,0);
    protectScratch(nativeTimed,1);
    if(weightPingPong)for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
      for(I slice:weightSlotSlices)addRegion("weight.page",slice,bank,3,weightPolicy.base_row,
          weightPolicy.rows,0,I(planner.nodes.size())+1);
    fc::analysis::MemoryResourceRequest request;
    request.name="graph."+std::to_string(key.first)+":"+std::to_string(key.second);
    request.rows=rows;request.live_start=born;request.live_end=dead+1;
    request.reserve_queue=true;request.search_rows=true;
    request.queue_accesses=accesses;
    request.prefer_tight_fit=tightFitMemory;
    // Preserve deterministic ordering, including inherited layout preferences.
    for(const auto& entry:live)request.row_candidates.push_back(field(entry.second,"base_row")+
        field(entry.second,"instruction_count"));
    // Keep short-lived column intermediates off the preferred bank of
    // the long-lived projection and reduction outputs. Leave room for a
    // sibling's output by packing temporary groups against the edges of
    // the reserved weight region, never into the page itself.
    if (key.first>=0 && key.first<I(planner.nodes.size()) &&
        (key.second==-810 || key.second==-811) &&
        planner.nodes[key.first].function &&
        planner.nodes[key.first].function->hasAttr("ftlpu.column_swiglu")) {
      std::set<I> busy(weightSlotSlices.begin(),weightSlotSlices.end());
      // An overlapping MXM may still read its external activation or scale
      // on the other bank of a shared physical slice.
      for(const auto &[id,home]:live)if(id.first==-2)
        for(I slice:slices(home))busy.insert(slice);
      const I anchor=planner.nodes[key.first].activationWindow;
      const bool paired=anchor>=0 && anchor+2<I(planner.nodes.size()) &&
          planner.nodes[anchor+2].activationWindow==anchor;
      auto rank=[&](Key h)->I {
        if(!paired)return 0;
        const I limit=s.target.memory().slices_per_hemisphere;
        for(I b=0;b<planes;++b)if(busy.count(h.second+b))return limit+1;
        I distance=limit;
        for(I w:weightSlotSlices)
          distance=std::min(distance,std::max(w-h.second-planes+1,h.second-w));
        return distance;
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b) {
        return std::tuple{a.first,rank(a),a.second}<std::tuple{b.first,rank(b),b.second};
      });
    }
    // Long sweeps place two M/4 column groups on each of four independent
    // queues. The receiver bank is encoded per band on both write and read.
    // Prefer bank zero for the upper quarters, but preserve legal routes in
    // the other bank when it would otherwise fragment the live FP32 panel.
    const bool compactBand=planner.directColumnRows && usedProjectionBands &&
        key.second<=-760 && key.second>=-762 && rows*2==pageSumRows();
    if(compactBand)
      std::stable_partition(homes.begin(),homes.end(),[](Key h){return h.first==0;});
    if(planner.pairedNormInputs && key.first>=0 && key.second==0 && !fixed &&
       key.first<I(planner.nodes.size())) {
      const auto &n=planner.nodes[key.first];
      // A pair of captures is launched on independent hemispheres.
      // Rotate the destinations across two groups of adjacent pairs so
      // later captures can be written while an earlier row is reduced.
      const I limit=s.target.memory().slices_per_hemisphere;
      if(n.gatheredFifo && planes==2 && bankFallback && limit>=8*planes) {
        const I ordinal=std::count_if(planner.nodes.begin(),planner.nodes.begin()+key.first,
                         [](const auto &entry){return entry.gatheredFifo;});
        I first=limit-(ordinal%8+1)*planes;
        // A write to the other bank can still block the next capture
        // on the same slice. Rotate around pinned input ports when the
        // remaining ring can hold three pairs of concurrent captures.
        if(!residentInputs.empty()) {
          V available;
          for(I p=limit-planes;p>=limit-8*planes;p-=planes)
            if(!columnQueueOccupied(0,p,planes) && !columnQueueOccupied(1,p,planes))
              available.push_back(p);
          if(available.size()>=6)first=available[ordinal%available.size()];
        }
        // Keep the rotation even when a persistent operand occupies the
        // preferred bank. A new queue still has to pass the ICU calendar.
        if(!residentInputs.empty() && columnQueueOccupied(0,first,planes))
          std::stable_partition(homes.begin(),homes.end(),[&](Key x){return x==Key{1,first};});
        else
          std::stable_partition(homes.begin(),homes.end(),[&](Key x){return x==Key{0,first};});
      }
      if(planes==4 && rows==1) {
        const auto partial=[&](const auto &node) {
          if(!node.function || node.inputs.empty() || node.inputs[0].refs.empty())return false;
          const I producer=node.inputs[0].refs.front().node;
          return producer>=0 && producer<key.first && planner.nodes[producer].gatheredFifo;
        };
        // Keep the reduction data away from the transpose queues. A pair
        // of partials is live simultaneously with a previous partial sum.
        std::set<I> blocked,fifo;
        std::set<Key> queues;
        for(const auto &[id,home]:cache)if(home &&
            (id.first<0 || (id.first<key.first && planner.nodes[id.first].gatheredFifo)))
          for(I slice:slices(home)) {
            blocked.insert(slice);
            if(id.first>=0)fifo.insert(slice);
            queues.insert({field(home,"bank"),slice});
          }
        V starts;
        for(I first=(limit/planes-1)*planes;first>=0;first-=planes)
          if(llvm::none_of(range(planes,first),[&](I i){return blocked.count(i);}))
            starts.push_back(first);
        // Permanent column inputs can occupy most groups, including the
        // opposite bank of an otherwise free port. For the reduction,
        // rank complete groups by vacant queue before reusing a queue
        // from one of the still active FIFO writes.
        if(starts.size()<3 && bankFallback && !residentInputs.empty()) {
          std::vector<Key> choices;
          for(I first=(limit/planes-1)*planes;first>=0;first-=planes)
            for(I bank:{I(1),I(0)}) {
              auto h=Key{bank,first};
              if(columnQueueOccupied(bank,first,planes) ||
                 std::find(homes.begin(),homes.end(),h)==homes.end() ||
                 llvm::any_of(range(planes,first),[&](I i){return fifo.count(i) || queues.count({bank,i});}))continue;
              choices.push_back(h);
              break;
            }
          if(choices.size()>=3) {
            I slot=partial(n)?I(key.first>0 && partial(planner.nodes[key.first-1])):2;
            const auto preferred=choices.at(slot);
            std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){
              auto rank=[&](Key h){
                if(h==preferred)return 0;
                return llvm::is_contained(choices,h)?1:2;
              };
              return rank(a)<rank(b);
            });
          }
        } else if(starts.size()>=3) {
          I slot=partial(n)?I(key.first>0 && partial(planner.nodes[key.first-1])):2;
          std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){
            auto rank=[&](Key h) {
              auto ix=std::find(starts.begin(),starts.end(),h.second);
              if(ix==starts.end())return I(3);
              if(h.first!=1)return I(2);
              return I(h.second!=starts[slot]);
            };
            return rank(a)<rank(b);
          });
        }
      }
    }
    // The gain and the modulation operands of neighbouring column trains
    // can be read together. Spread the packed tables over the least used
    // aligned pairs, leaving all existing allocator exclusions in effect.
    const bool narrowChannels=planner.channelAffine && !fixed && planes==2 &&
       hemisphere=="both" && !repeatedInputs.empty() && !planner.nodes.empty() &&
       planner.nodes.back().function && planner.nodes.back().function->hasAttr("ftlpu.channel_affine") &&
       planner.nodes.back().inputs.size()==5 && planner.nodes.back().inputs[1].dtype=="bf16";
    if(narrowChannels && key.first==-2 && (repeatedInputs.count(t.constant) || rows==1)) {
      std::map<Key,I> load;
      for(auto &[id,home]:cache)
        if(home && id.first==-2 && id.second>=0 && id.second<I(inputs.size()) &&
           inputs[id.second].dtype=="bf16" && slices(home).size()==2)
          ++load[{field(home,"bank"),slices(home).front()}];
      auto usage=[&](Key h) {
        auto it=load.find(h);
        return it==load.end()?I(0):it->second;
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b){
        // Keep a bank available for the FP32 factor consumed by every
        // train. Its four queues must be free on all paired operands.
        if(a.first!=b.first)return a.first>b.first;
        return usage(a)<usage(b);
      });
    }
    // A three-word affine batch issues one complete output on each of
    // three distinct mirrored queue pairs. For unbound exports, balance
    // the writes within each bank. Pinned interfaces retain their exact
    // addresses and every trial still goes through normal allocation.
    if(narrowChannels && key.first>=0 && key.second==0 && !weightPingPong &&
       key.first<I(planner.nodes.size()) && planner.nodes[key.first].function &&
       planner.nodes[key.first].function->hasAttr("ftlpu.channel_affine")) {
      std::map<Key,I> writes;
      for(auto &[id,home]:cache)
        if(home && id.first>=0 && id.first<key.first && id.second==0 &&
           planner.nodes[id.first].function &&
           planner.nodes[id.first].function->hasAttr("ftlpu.channel_affine"))
          for(I plane:slices(home))++writes[{field(home,"bank"),plane}];
      auto pressure=[&](Key h) {
        I load=0;
        for(I plane=h.second;plane<h.second+planes;++plane)
          if(auto found=writes.find({h.first,plane});found!=writes.end())load+=found->second;
        return load;
      };
      std::stable_sort(homes.begin(),homes.end(),[&](Key a,Key b) {
        if(a.first!=b.first)return a.first>b.first;
        return pressure(a)<pressure(b);
      });
    }
    // A mirrored gate has two independent read ports. Use different
    // pairs for alternating groups so a frame can accept up to four
    // independent words. Keep output ports separate from the gate tables.
    if(planner.columnAffine && !planner.channelAffine && !repeatedInputs.empty() &&
       !fixed && planes==2 && hemisphere=="both" &&
       ((key.first==-2 && repeatedInputs.count(t.constant)) ||
        (planner.splitAffineRows && key.first>=0 && key.second==0))) {
      const bool gate=key.first==-2;
      const I width=s.target.memory().bytes_per_word;
      I previous=0;
      std::set<Key> used;
      for(const auto &[id,home]:cache)
        if(home && id.first==-2 && id.second>=0 && id.second<I(inputs.size()) &&
           repeatedInputs.count(inputs[id.second].constant)) {
          previous+=inputs[id.second].constant==t.constant;
          for(I p:slices(home))used.insert({field(home,"bank"),p});
        }
      std::vector<Key> choices;
      for(auto h:homes) {
        if(h.second%planes || columnQueueOccupied(h.first,h.second,planes) ||
           (!gate && (used.count(h) || used.count({h.first,h.second+1}))))continue;
        if(std::find(choices.begin(),choices.end(),h)==choices.end())choices.push_back(h);
      }
      std::sort(choices.begin(),choices.end());
      // A single-sided skip occupies one inbound pair per result on
      // the same hemisphere. Give four simultaneous gates the option of
      // four independent reads on the other side.
      const bool skip=gate && llvm::any_of(residentInputs,[](const auto &item){
        return item.second.slices.size()==2 && item.second.side!="both";
      });
      const I routes=gate && (!skip || choices.size()<4)?2:4;
      if(I(choices.size())>=routes && width%4==0) {
        const auto preferred=choices[(gate?previous:key.first)%routes];
        std::stable_partition(homes.begin(),homes.end(),[&](Key h){return h==preferred;});
      }
    }
    if(fixed) {
      // Constrain a legal planar route, never install a placement by hand.
      if(fixed->rows!=rows || fixed->slices!=range(planes,fixed->slices.front()) ||
          !packed || fixed->row<0 || fixed->row+rows>depth || weightPingPong)
        throw GraphSramAllocationFailure("invalid cross-program column geometry: "+request.name);
      homes={{fixed->bank,fixed->slices.front()}};
      request.search_rows=false;
      request.row_candidates.clear();
    }
    if(!fixed)preferPanelPorts(key,planes,homes);
    for (auto [allocationBank,first] : homes) {
      if(!fixed && columnQueueOccupied(allocationBank,first,planes))continue;
      if (key.second<=-760 && key.second>=-762 && usedProjectionBands) {
        if((!compactBand && allocationBank!=0) || planes!=4 || first%s.group)continue;
        bool reserved=false;
        for(I b=0;b<planes;++b)
          reserved |= weightSlotSlices.count(first+b) || dynamicPageSlices.count(first+b);
        if(reserved)continue;
      }
      if (tryPeerReceive) {
        bool reserved=false;
        for (I p=0;p<planes;++p)
          reserved |= weightSlotSlices.count(first+p) || dynamicPageSlices.count(first+p) ||
                      llvm::is_contained(concurrentReadSlices,first+p);
        if (reserved) continue;
      }
      // A prototype is a preference, not permission to allocate past MEM.
      if (first < 0 || first + planes > s.target.memory().slices_per_hemisphere)
        continue;
      if(!exportSources.empty()) {
        // Final copies can use S48+ as transient linker scratch. It is not
        // in the native kernel lifetime map during validation export.
        if(txExport && !s.planarTransport() && first+planes>s.linkerScratchSlice())continue;
        bool direct=true;
        for(auto source:exportSources) {
          if(text(source,"hemisphere")!=hemisphere && text(source,"hemisphere")!="both")continue;
          const auto ss=slices(source);
          const I group=s.target.streams().mem_slices_per_register_group;
          for(I p=0;p<planes;++p) {
            if(ss[p]/group==(first+p)/group ||
                (field(source,"bank")==allocationBank && contains(ss,first+p)))direct=false;
          }
        }
        if(!direct)continue;
      }
      bool projection = first < 30 && first + planes > 28;
      I lower = hemisphere == "west" ? (first >= s.linkerScratchSlice() ? depth / 2
                                        : (first < 8 || projection ||
                                           (first <= 25 && first + planes > 24))
                                            ? 2048
                                            : 0)
                                     : (first >= 32  ? depth / 2
                                        : projection ? 2048
                                                     : 0);
      if(s.planarTransport())lower=0;
      if(fixed)lower=fixed->row;
      V banks{allocationBank};
      if(prototype && field(prototype,"bank_tile_rows"))
        for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)if(bank!=allocationBank)banks.push_back(bank);
      request.candidates.push_back({range(planes,first),banks,
          fc::analysis::memoryHemisphereMask(hemisphere),lower});
    }
    fc::analysis::MemoryResourceSearchStats stats;
    // Keep the ordinary scratch address. Probe the *same* bank, side, queues
    // and lifetime before extending it. Failure leaves the original allocation.
    std::optional<fc::analysis::MemoryResourcePlanner> seedProbe;
    if(key.second==-501 && key.first>=0 && key.first+2<I(planner.nodes.size()) &&
       planner.nodes[key.first+2].preferSplitSeedAssembly && packed && !prototype &&
       hemisphere=="both" && planes==4 && born==key.first && dead==born &&
       rows>0 && rows*8==s.target.memory().bytes_per_word)
      seedProbe.emplace(resources);
    // A complete output wave may broadcast its last activation as well
    // as every earlier K block. Its two FP32 returns need separate MEM
    // queues. Try both banks as one allocation, retaining the ordinary
    // single-bank candidates for a serialized drain if space is tight.
    const bool groupedExport=[&] {
      const I word=s.target.memory().bytes_per_word;
      if(!planner.groupedOutputPipeline || !planner.splitMxmResults ||
         !weightPingPong || key.first<0 || key.first>=I(planner.nodes.size()) ||
         key.second!=0 || dead!=I(planner.nodes.size()) || !last.count(key) ||
         users!=consumersByValue.end() || finals.size()!=1 || !externalOutputs.count(0) ||
         !planner.persistentAttentionOutputs.empty() || finals.front().shape.size()!=2 ||
         finals.front().shape[0]!=word || finals.front().shape[1]<=4*word ||
         s.target.memory().banks_per_slice!=2 || !prototype || !packed ||
         text(prototype,"kind")!="fp32_hemisphere_pair_planar" ||
         field(prototype,"bank_tile_rows") || field(prototype,"address_stride",1)!=1 ||
         rows!=2*word || hemisphere!="both" || planes!=4 ||
         t.dtype!="f32" || t.shape!=V{word,4*word})return false;
      auto &source=planner.nodes.at(key.first);
      if(source.outputSlots.empty() || !source.outputSlots.front().op)return false;
      auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(source.outputSlots.front().op);
      return task && task.getConfig().contains("grouped_acc_context") &&
             task.getConfig().contains("paired_w8_stripes") &&
             task.getConfig().contains("split_mxm_results");
    }();
    if(groupedExport) {
      auto single=request.candidates;
      request.candidates.clear();
      for(auto route:single) {
        if(route.banks.size()!=1 || route.banks.front()!=1 ||
           llvm::any_of(route.slices,[&](I id){
             return weightSlotSlices.count(id) || dynamicPageSlices.count(id);
           }))continue;
        route.banks.push_back(0);
        request.candidates.push_back(std::move(route));
      }
      request.candidates.insert(request.candidates.end(),single.begin(),single.end());
    }
    auto result=selectOutputBinding(resources,request,key,prototype,stats);
    if(fixed && (!result || result->slices!=fixed->slices || result->banks!=V{fixed->bank} ||
        result->base_row!=fixed->row || result->rows!=fixed->rows ||
        result->hemispheres!=fc::analysis::memoryHemisphereMask(fixed->side)))
      throw GraphSramAllocationFailure("incompatible resident address for "+request.name+
        " at slice "+std::to_string(fixed->slices.front())+" bank "+std::to_string(fixed->bank)+
        " row "+std::to_string(fixed->row)+" blocked by "+stats.blocking_region);
    if(result && seedProbe && result->banks.size()==1 && result->slices.size()==4) {
      auto extended=*result;
      extended.rows=2*rows;
      if(seedProbe->reserve(extended))rows=extended.rows;
    }
    // PV issues each value byte stream on its bound MEM slice. Only the two
    // bytes of a BF16 lane must remain paired; all streams use one bank/row.
    if (!result && !valueSliceMap.empty() && planes%2==0)
      result=resources.allocateSlicePairs(request,planes/2);
    if(result) {
      const I allocationBank=result->banks.front(),row=result->base_row;
      auto p=s.placement(packed?(planes==4?"fp32_quad_planar":"fp16_pair_planar")
          :(planes==4?"fp32_scalar_broadcast_planar":"fp16_scalar_broadcast_planar"),
          result->slices,hemisphere,allocationBank,row,rows);
      if(prototype)p=s.change(p,J{{"kind",text(prototype,"kind")},{"instruction_count",rows}});
      if(!valueSliceMap.empty()) {
        V routed;
        for(I index:valueSliceMap)routed.push_back(result->slices[index]);
        p=s.change(p,J{{"slices",s.array(routed)}});
      }
      if(prototype && prototype.get("partition_row_sides")) {
        mlir::NamedAttrList mapped(p);
        for(auto name:{"partition_row_sides","partition_row_indices","partition_storage_rows"})
          mapped.set(name,prototype.get(name));
        p=mapped.getDictionary(&s.context);
      }
      if(prototype && prototype.get("dense_attention_role")) {
        mlir::NamedAttrList mapped(prototype);
        for(auto attr:p)mapped.set(attr.getName(),attr.getValue());
        p=mapped.getDictionary(&s.context);
      }
      if(prototype && field(prototype,"bank_tile_rows"))
        p=s.change(p,J{{"bank_tile_rows",field(prototype,"bank_tile_rows")}});
      if(groupedExport && result->banks.size()==2)
        p=s.change(p,J{{"bank_tile_rows",rows/2}});
      llvm::json::Array queueAccesses;
      for(auto access:request.queue_accesses)
        queueAccesses.push_back(J{{"begin",access.begin},{"end_exclusive",access.end}});
      memoryResourceAllocations.push_back(J{{"name",request.name},{"side",hemisphere},
          {"slices",s.array(result->slices)},{"banks",s.array(result->banks)},
          {"base_row",row},{"rows",rows},{"live_start",born},{"live_end_exclusive",dead+1},
          {"candidates_checked",stats.candidates},{"storage_rejections",stats.storage_rejections},
          {"queue_rejections",stats.queue_rejections},
          {"queue_accesses",std::move(queueAccesses)},
          {"queue_interval_policy",accesses.empty()?"whole_residency":"complete_node_groups"},
          {"placement_policy",tightFitMemory?"tight_fit":"first_fit"}});
      cache[key]=p;live[key]=p;
      return p;
    }
    if (tryPeerReceive) return {};
    if (!sharePrePvQueues && key.first>=0 && key.second==-3 && !valueSliceMap.empty() &&
        prototype && text(prototype,"dense_attention_role")=="value" &&
        planner.nodes[key.first].projectionConvGroup<0 &&
        llvm::any_of(forbiddenQueues,[](auto p){return bool(p.get("last_use_before_pv"));}))
      return allocate(key,t,hemisphere,packed,prototype,forbiddenQueues,exportSources,concurrentReadSlices,true);
    llvm::errs()<<request.name<<": "<<resources.failureDescription()<<"\n";
    if(txExport)throw GraphSramAllocationFailure("no direct C2C output home");
    for (auto busy : forbiddenQueues)
      llvm::errs() << "unavailable output queue: " << busy << "\n";
    for (const auto &entry : live)
      llvm::errs() << "live graph value " << entry.first.first << ":"
                   << entry.first.second << " through " << last[entry.first]
                   << ": " << entry.second << "\n";
    const I bankRows=fc::analysis::memoryResourceLimits(s.target).rows;
    std::string detail="graph SRAM allocation failed for "+std::to_string(key.first)+":"+
        std::to_string(key.second)+" rows="+std::to_string(rows);
    if (key.first>=0 && key.first<I(planner.nodes.size())) detail+=" at "+planner.nodes[key.first].name;
    if (prototype) detail+=" layout="+text(prototype,"kind");
    detail+=" planes="+std::to_string(planes)+" candidates="+std::to_string(stats.candidates)+
        " storage_rejections="+std::to_string(stats.storage_rejections)+
        " queue_rejections="+std::to_string(stats.queue_rejections);
    if (!stats.blocking_region.empty()) detail+=" blocking_region="+stats.blocking_region;
    if(rows>bankRows) {
      // A single region is one bank of one slice. Oversized values are a
      // graph tiling problem, not a placement-search problem: report the
      // exact capacity so the producer can be tiled instead of guessing.
      detail+=" (exceeds one bank of "+std::to_string(bankRows)+
          " rows; "+std::to_string(planes)+" byte planes hold at most "+
          std::to_string(bankRows*planes)+" rows) for shape ";
      for(size_t d=0;d<t.shape.size();++d)
        detail+=(d?",":"")+std::to_string(t.shape[d]);
      detail+=": tile the producer";
    }
    throw GraphSramAllocationFailure(detail);
  }
