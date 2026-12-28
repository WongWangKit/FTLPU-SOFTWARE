// Before lowering fixes the routes, avoid a false SRAM dependency between
// consecutive, independently ready kernels. Keep the selected SR route and
// reuse the normal allocator for all lifetime, queue and capacity checks.
std::optional<fc::analysis::MemoryResourceRegion>
allocateGraphOutputRows(fc::analysis::MemoryResourcePlanner &resources,
                        const fc::analysis::MemoryResourceRequest &request,
                        Key key, mlir::DictionaryAttr prototype,bool preferStripedSpace=true) {
  const I index=key.first,output=key.second;
  // A paired BF16 return needs the same contiguous row range in two
  // banks. Independent FP32 drains and activation words can otherwise
  // strand all remaining rows in opposite halves of different pairs.
  // Keep one row interval per simultaneously live paired return. These
  // are preferences only. The ordinary allocator remains authoritative.
  if(preferStripedSpace && planner.directColumnRows && weightPingPong &&
     index>=0 && index<I(planner.nodes.size())) {
    const I rows=2*planner.columnRows();
    V delta(planner.nodes.size()+2,0);
    bool pending=false;
    for(I i=0;i<I(planner.nodes.size());++i) {
      const auto &producer=planner.nodes[i];
      if(producer.projectionPageFamily<0 || producer.outputs.size()!=1 ||
         producer.outputs[0].dtype!="bf16" || producer.outputSlots.empty() ||
         !producer.outputSlots[0].op || !last.count({i,0}) ||
         retainsMxmAccumulator({i,0}))continue;
      auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(producer.outputSlots[0].op);
      if(!task || !task.getConfig().contains("paired_planar_drain"))continue;
      ++delta[i];
      --delta.at(last.at({i,0})+1);
      pending|=i>=index && i<request.live_end;
    }
    if(pending) {
      I peak=0,active=0;
      for(I d:delta){active+=d;peak=std::max(peak,active);}
      std::set<I> space;
      for(I hi=s.target.memory().slices_per_hemisphere;hi>=2 && I(space.size())<2*peak;hi-=2) {
        if(weightSlotSlices.count(hi-2) || weightSlotSlices.count(hi-1) ||
           dynamicPageSlices.count(hi-2) || dynamicPageSlices.count(hi-1))continue;
        space.insert(hi-2);space.insert(hi-1);
      }
      const bool paired=prototype && field(prototype,"bank_tile_rows")==planner.columnRows() &&
          request.rows==rows && text(prototype,"kind")=="fp16_hemisphere_pair_planar";
      auto trial=request;
      for(auto &c:trial.candidates)
        if(!paired && llvm::any_of(c.slices,[&](I id){return space.count(id);}))
          c.min_row=std::max(c.min_row,rows);
      std::erase_if(trial.candidates,[&](const auto &c) {
        return paired ? llvm::any_of(c.slices,[&](I id){return !space.count(id);})
                      : c.min_row+request.rows>s.target.memory().words_per_bank;
      });
      if(!trial.candidates.empty())
        if(auto home=allocateGraphOutputRows(resources,trial,key,prototype,false))return home;
    }
  }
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
  // The final narrow pair first gathers rows from each K group.
  // Fusing those gathers into the FP32 chain brings the original
  // projection queues back into the last BF16 frame. Its bypass cannot
  // wait for an entire read train on the same queue. Prefer independent
  // outputs but retain the serial, unfused path if none are available.
  if(planner.directColumnRows && planner.pipelinedColumns && planner.independentHalfScales &&
     index>=3 && index+1==I(planner.nodes.size()) && output==0 &&
     pairedSumRounds.count(index) && !consumersByValue.count(key) &&
     planner.nodes[index].outputs.front().shape==
         V{planner.columnRows()/2,2*s.target.memory().bytes_per_word}) {
    QueueSet reads;
    for(I add=index-3;add<index;++add) {
      const auto &sum=planner.nodes[add];
      if(!sum.projectionPageSum || sum.inputs.size()!=2) {reads.clear();break;}
      for(const auto &input:sum.inputs)if(!input.external())
        for(auto src:input.refs.producers()) {
          if(src.first<0 || src.first>=index-3)continue;
          auto home=cache.find(src);
          if(home==cache.end() || !home->second)continue;
          for(I slice:slices(home->second))reads.emplace(slice,field(home->second,"bank"));
        }
    }
    if(!reads.empty())if(auto home=tryRoutes({},reads,true))return home;
  }
  // Protect the two sides of a weight-page cut. A retained final K
  // panel needs its activation just as the next page reads its scale.
  // A terminating FP32 panel may also return during the next Store.
  // Do not force either route when the regular allocator needs it.
  if(planner.columnQK && planner.splitMxmResults && weightPingPong &&
     !wideProductLanes.empty() && index>=0 && index+1<I(planner.nodes.size()) &&
     output==0) {
    const auto &current=planner.nodes[index];
    const auto &next=planner.nodes[index+1];
    QueueSet avoid;
    auto exclude=[&](mlir::DictionaryAttr home) {
      if(home && home.get("slices"))
        for(I slice:slices(home))avoid.insert({slice,field(home,"bank")});
    };
    if(current.gatheredFifo && projectionWordReaders.count(key)) {
      // A late context can be transposed while the independent opening
      // pages still read their activation prefix and quantization scales.
      // Separate their MEM queues even where the row ranges are disjoint.
      // Keep all normal placements available if the preferred set fails.
      if(planner.groupedOutputPipeline && planner.scoreLookahead && planner.columnFlash &&
         current.mirroredJoin) {
        auto latePack=[&]() -> std::optional<fc::analysis::MemoryResourceRegion> {
          const I depth=s.target.throughput().mxm_accumulator_blocks;
          const I first=I(planner.nodes.size())-2*depth-2;
          if(depth<2 || first<=index)return {};
          for(I reader:projectionWordReaders.at(key))
            if(reader<first+depth || retainsMxmAccumulator({reader,0}))return {};
          V wave;
          for(I i=first;i<I(planner.nodes.size());++i)wave.push_back(i);
          if(!groupedOutputChains(planner,wave,false))return {};
          QueueSet busy;
          auto protect=[&](mlir::DictionaryAttr home) {
            if(!home || !home.get("slices") || !home.get("bank"))return false;
            for(I sl:slices(home)) {
              busy.emplace(sl,field(home,"bank"));
              if(field(home,"bank_tile_rows"))
                for(I bank=0;bank<s.target.memory().banks_per_slice;++bank)
                  busy.emplace(sl,bank);
            }
            return true;
          };
          for(I i=first;i<first+depth;++i) {
            auto &opening=planner.nodes[i];
            for(auto src:opening.inputs[0].refs.producers()) {
              auto home=cache.find(src);
              if(home==cache.end() || !protect(home->second))return {};
            }
            auto ops=opening.function.getOps<fc::tensor::ProjectionTaskOp>();
            auto cfg=(*ops.begin()).getConfig();
            if(!protect(cfg.getAs<mlir::DictionaryAttr>("w8_scale_home")))return {};
          }
          std::set<I> pages(weightSlotSlices.begin(),weightSlotSlices.end());
          pages.insert(dynamicPageSlices.begin(),dynamicPageSlices.end());
          return tryRoutes(pages,busy,true);
        };
        if(auto home=latePack())return home;
      }
      for(I reader:projectionWordReaders.at(key)) {
        if(reader<=index || !retainsMxmAccumulator({reader,0}))continue;
        const auto &page=planner.nodes[reader];
        if(page.inputs.empty() || page.inputs[0].external() || !page.inputs[0].size())continue;
        const auto &x=page.inputs[0];
        const auto r=x.refs[x.size()-1];
        if(r.node!=index || r.output!=output)continue;
        for(const auto &[id,home]:live)
          if(id.first==-2 && field(home,"instruction_count")<=s.target.memory().bytes_per_word)
            exclude(home);
      }
    }
    if(current.outputs.size()==1 && current.outputs.front().dtype=="f32" &&
       !current.outputSlots.empty() && current.outputSlots[0].op &&
       llvm::isa<fc::tensor::ProjectionTaskOp>(current.outputSlots[0].op) &&
       !retainsMxmAccumulator(key) && !consumersByValue.count(key) &&
       retainsMxmAccumulator({index+1,0}) && !next.inputs.empty() &&
       !next.inputs[0].external() && next.inputs[0].size()) {
      const auto r=next.inputs[0].refs[0];
      if(auto it=cache.find({r.node,r.output});it!=cache.end())exclude(it->second);
      // Parameter loads precede the first activation. A disjoint row
      // in the same scale queue cannot accept a concurrent drain.
      for(const auto &[id,home]:live)
        if(id.first==-2 && field(home,"instruction_count")<=s.target.memory().bytes_per_word)
          exclude(home);
    }
    if(!avoid.empty()) {
      std::set<I> slots(weightSlotSlices.begin(),weightSlotSlices.end());
      if(auto home=tryRoutes(slots,avoid,true))return home;
    }
  }
  // Reserve the least-used bank of the inward fabric for the first
  // mirrored value panel and the probability FIFO that consumes it.
  // Retiring a late rotary word must not be a prerequisite of either.
  const auto coldPair=[&]() -> std::optional<fc::analysis::MemoryResourceRegion> {
    auto trial=request;
    const I groups=s.target.throughput().mxms_per_hemisphere;
    std::erase_if(trial.candidates,[&](const auto &c) {
      return c.slices.size()!=2 || c.banks.size()!=1 ||
             llvm::any_of(c.slices,[&](I sl){return sl>=groups*s.group ||
                 weightSlotSlices.count(sl) || dynamicPageSlices.count(sl);});
    });
    std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
                          [](const auto &c){return c.banks.front()==0;});
    if(trial.candidates.empty())return {};
    return resources.allocate(trial);
  };
  if(planner.columnFlash && planner.columnQK && planner.splitMxmResults &&
     weightPingPong && index>=0 && output>=0 && wideProductLanes.empty() &&
     planner.nodes[index].gatheredFifo && !planner.nodes[index].fifoOutputLocalMxm.empty()) {
    const auto &n=planner.nodes[index];
    if(n.inputs.size()==1 && !n.inputs.front().external() && n.inputs.front().size()) {
      auto ref=n.inputs.front().refs.front();
      bool leading=!ref.index && ref.node>=0;
      for(I i=index-1;i>=0 && leading && planner.nodes[i].gatheredFifo;--i)
        if(!planner.nodes[i].fifoOutputLocalMxm.empty())leading=false;
      // A packed value band has one FIFO destination per physical
      // output word. Protect the entire first band from late reuse.
      if(planner.groupedHeadPipeline && ref.node>=0) {
        I panels=0;
        for(I i=index-1;i>=0 && planner.nodes[i].gatheredFifo;--i)
          if(!planner.nodes[i].fifoOutputLocalMxm.empty())++panels;
        if(panels<wideWaveCapacity())leading=true;
      }
      if(leading)if(auto home=coldPair())return home;
    }
  }
  #include "ProjectionPanelPlacement.inc"
  // A context shares no activation with the trailing V projection.
  // Its first drain must also have an independent queue to use a
  // vacant matrix unit while the projection is still reading tokens.
  if(planner.columnFlash && planner.columnQK && planner.splitMxmResults &&
     weightPingPong && index>=0 && output==0 && !wideProductLanes.empty() &&
     planner.nodes[index].planarBf16Product && planner.nodes[index].outputs.size()==1 &&
     planner.nodes[index].outputs.front().shape.size()==2 &&
     planner.nodes[index].outputs.front().dtype=="bf16") {
    I priorContexts=0;
    for(I i=wideProductLanes.begin()->first;i<index;++i)
      if(planner.nodes[i].planarBf16Product && planner.nodes[i].outputs.size()==1 &&
         planner.nodes[i].outputs.front().shape==planner.nodes[index].outputs.front().shape)
        ++priorContexts;
    if(priorContexts<s.target.throughput().mxms_per_hemisphere) {
      // Keep the first PV results live before the second score pair.
      // Neither the chain's exponent nor its probability may have to
      // retire to release these addresses. Try the upper portion of
      // the second input group before reverting to the original pool.
      if(planner.scoreLookahead && s.group>0) {
        auto trial=request;
        const I span=s.target.memory().bytes_per_word;
        std::erase_if(trial.candidates,[&](const auto &c) {
          return c.banks.size()!=1 || c.banks.front()!=0 || c.slices.size()!=2 ||
            llvm::any_of(c.slices,[&](I sl){return sl/s.group!=1 ||
              weightSlotSlices.count(sl) || dynamicPageSlices.count(sl);});
        });
        for(auto &c:trial.candidates)c.min_row=std::max<I>(c.min_row,3*span);
        if(!trial.candidates.empty())if(auto result=resources.allocate(trial))return result;
      }
      if(auto home=coldPair())return home;
    }
  }
  // Avoid reclaiming a still-busy projection queue for the first
  // softmax chain. Its score can now be ready before the value stripe.
  // Ordinary allocation stays available if every queue has traffic.
  if(planner.columnFlash && planner.columnQK && planner.splitMxmResults &&
     weightPingPong && index>=0 && output==0 && !wideProductLanes.empty() &&
     !planner.nodes[index].planarBf16Product && planner.nodes[index].outputs.size()==1 &&
     ((planner.nodes[index].residentComputeRegion && !planner.nodes[index].gatheredFifo) ||
      (planner.nodes[index].gatheredFifo && planner.nodes[index].inputs.size()==1 &&
       planner.nodes[index].inputs.front().shape==V{s.target.memory().bytes_per_word,
                                                  s.target.memory().bytes_per_word}))) {
    const auto first=wideProductLanes.begin()->first;
    #include "HeadColumnPlacement.inc"
    bool firstChain=first<index && !planner.nodes[index].gatheredFifo;
    for(I j=first;j<index && firstChain;++j)
      if(planner.nodes[j].gatheredFifo)firstChain=false;
    if(firstChain) {
      QueueSet occupied;
      for(I j=0;j<first;++j)for(auto home:planner.nodes[j].out)if(home && home.get("slices")) {
        for(I slice:slices(home)) {
          occupied.insert({slice,field(home,"bank")});
          if(field(home,"bank_tile_rows"))
            for(I b=0;b<s.target.memory().banks_per_slice;++b)occupied.insert({slice,b});
        }
      }
      std::set<I> dynamic(weightSlotSlices.begin(),weightSlotSlices.end());
      dynamic.insert(dynamicPageSlices.begin(),dynamicPageSlices.end());
      if(auto home=tryRoutes(dynamic,occupied,true))return home;
      if(request.rows==1)if(auto home=tryRoutes(dynamic))return home;
      // A queue touched in the prefix can still have a large cold suffix.
      // Try the inward, non-weight bank for a full reduction matrix before
      // recycling a projection panel whose last read may be much later.
      if(planner.nodes[index].outputs.front().shape==
         V{s.target.memory().bytes_per_word,s.target.memory().bytes_per_word}) {
        auto trial=request;
        const I inward=s.target.throughput().mxms_per_hemisphere*s.group;
        std::erase_if(trial.candidates,[&](const auto &c) {
          return c.slices.size()!=4 || c.banks.size()!=1 || c.banks.front()!=0 ||
                 llvm::any_of(c.slices,[&](I id){return id>=inward || dynamic.count(id);});
        });
        if(!trial.candidates.empty())if(auto home=resources.allocate(trial))return home;
      }
    }
    // Keep the vector train away from outstanding rotary/value captures.
    // Use the physical producers, including every stripe of a split word.
    QueueSet panels;
    auto exclude=[&](mlir::DictionaryAttr a) {
      if(!a || !a.get("slices"))return;
      for(I slice:slices(a))panels.insert({slice,field(a,"bank")});
    };
    auto inputs=[&](const auto &n) {
      for(const auto &operand:n.inputs)if(!operand.external())
        for(auto src:operand.refs.producers())
          if(auto it=cache.find(src);it!=cache.end())exclude(it->second);
    };
    if(index>first && planner.nodes[index-1].gatheredFifo)
      inputs(planner.nodes[index-1]);
    // A probability issue can share a frame with the next head's
    // Scale/Max if both sets of inputs use independent MEM queues.
    // Prefer a return port disjoint from the next already-bound score.
    // This is a soft constraint on the same first-fit request. Do not
    // reserve a second route or relax the normal fallback.
    const auto width=s.target.memory().bytes_per_word;
    const auto &curr=planner.nodes[index];
    if(!planner.groupedHeadPipeline && index+2<I(planner.nodes.size()) &&
       curr.residentComputeRegion && !curr.gatheredFifo &&
       curr.outputs.front().dtype=="bf16" && curr.outputs.front().shape==V{width,width} &&
       planner.nodes[index+1].gatheredFifo) {
      const auto &next=planner.nodes[index+2];
      if(next.residentComputeRegion && next.outputs.size()==1 &&
         next.outputs.front().dtype=="f32" && next.outputs.front().shape==V{width,width})
        for(const auto &operand:next.inputs)if(!operand.external())
          for(auto src:operand.refs.producers())
            if(src.first>=first && src.first<index &&
               planner.nodes[src.first].planarBf16Product &&
               planner.nodes[src.first].outputs.front().dtype=="f32")
              if(auto it=cache.find(src);it!=cache.end())exclude(it->second);
      // Two independent probabilities can leave the column array in
      // the same cycle. A previous probability is often already dead
      // in SSA order. Prefer a different return queue, even in that case.
      for(I j=index-1;j>first;--j) {
        const auto &older=planner.nodes[j];
        if(older.planarBf16Product)break;
        if(!older.gatheredFifo)continue;
        if(older.inputs.size()==1 && older.inputs.front().dtype=="bf16" &&
           older.inputs.front().shape==curr.outputs.front().shape)
          inputs(older);
        break;
      }
    }
    const auto draining=panels;
    for(I j=first;j>0 && planner.nodes[j-1].gatheredFifo;--j) {
      const auto &capture=planner.nodes[j-1];
      for(auto a:capture.out)exclude(a);
      inputs(capture);
    }
    // Keep the column output and the probability consumer away from
    // the queues that continue to serve independent QK and O pages.
    if(!firstChain && !curr.gatheredFifo) {
      std::set<I> dynamic(weightSlotSlices.begin(),weightSlotSlices.end());
      dynamic.insert(dynamicPageSlices.begin(),dynamicPageSlices.end());
      if(auto home=tryRoutes(dynamic,panels))return home;
      if(auto home=tryRoutes(dynamic,draining))return home;
    }
    // Until the first PV wave has issued, do not let pending value
    // captures block transposed probabilities and, transitively, the
    // next head's writer. Later waves should reuse the retired homes.
    if(planner.nodes[index].gatheredFifo) {
      bool warmup=true;
      for(const auto &[id,lane]:wideProductLanes)
        if(planner.nodes[id].outputs.front().dtype!="f32"){warmup=false;break;}
      // Once only the final context wave remains, the next W8 page
      // consumes the packed output on its own queues. Avoid introducing
      // an artificial WAR on those queues through the last probabilities.
      if(!warmup) {
        I remaining=0;
        for(I i=index+1;i<I(planner.nodes.size()) && remaining<=wideWaveCapacity();++i)
          if(planner.nodes[i].planarBf16Product)++remaining;
        if(remaining>0 && remaining<=wideWaveCapacity()) {
          if(auto home=coldPair())return home;
        }
      }
      if(warmup) {
        if(auto home=coldPair())return home;
        inputs(planner.nodes[index]);
        std::set<I> slots(weightSlotSlices.begin(),weightSlotSlices.end());
        if(auto home=tryRoutes(slots,panels,true))return home;
      }
    } else if(auto home=tryRoutes({},panels,true))return home;
    if(!draining.empty())
      if(auto home=tryRoutes({},draining,true))return home;
  }
  // A direct head product need not wait for the last softmax temporary
  // of an unrelated head. Prefer the bank opposite the resident panels,
  // with distinct queue groups for the two result precisions. This is
  // strictly a placement preference. The full search remains available.
  if(planner.columnQK && planner.splitMxmResults && weightPingPong &&
     index>=0 && output==0 && !prototype && planner.nodes[index].planarBf16Product &&
     planner.nodes[index].inputs.size()==2) {
    bool matrix=planner.nodes[index].outputs.front().dtype=="f32";
    std::map<std::pair<I,I>,I> traffic;
    for(const auto &[id,home]:cache) {
      if(id.first<0 || id.first>=index || id.second<0)continue;
      const auto &src=planner.nodes[id.first];
      if(!src.residentComputeRegion)continue;
      // Each new score or context should avoid the opposite producer,
      // and the queues of live operands of this and neighboring heads.
      if(src.planarBf16Product && (src.outputs[0].dtype=="f32")==matrix)continue;
      // An isolated non-page score on the alternate bank in the
      // priming waves will have retired before these PV returns.
      // Don't inflate its queue pressure for the rest of the graph.
      if (!matrix && src.planarBf16Product && planner.groupedOutputPipeline &&
          planner.scoreLookahead && last.count(id) && last.at(id)<index &&
          field(home,"bank")==1 && !weightSlotSlices.empty() &&
          llvm::all_of(slices(home),[&](I sl) {
            return sl>*std::max_element(weightSlotSlices.begin(),weightSlotSlices.end());
          }) && wideProductLanes.count(id.first)) {
        I heads=0;
        for(const auto &[q,l]:wideProductLanes)
          if(q<id.first && planner.nodes[q].outputs.front().dtype=="f32")++heads;
        if(heads<2*wideWaveCapacity())continue;
      }
      for(auto slice:slices(home))++traffic[{slice,field(home,"bank")}];
    }
    auto cost=[&](const auto &c) {
      I count=0;
      for(auto slice:c.slices)for(auto bank:c.banks) {
        auto it=traffic.find({slice,bank});
        if(it!=traffic.end())count+=it->second;
      }
      return count;
    };
    auto trial=request;
    std::stable_sort(trial.candidates.begin(),trial.candidates.end(),
        [&](const auto &a,const auto &b){return cost(a)<cost(b);});
    // Keep a wave of scores off the pending input panel queues. The
    // pages themselves remain allocated and protected by the calendar.
    if(matrix && planner.columnFlash)
      std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
          [&](const auto &c) {return llvm::all_of(c.slices,[&](I slice) {
            return weightSlotSlices.count(slice)!=0;
          });});
    // The thin projection leaves one unit to issue early score waves.
    // Select low, non-page rows in the bank opposite the W8 load,
    // distinguishing the two halves of a wave. No early stream may
    // cross a live weight region; the scheduler rechecks every access.
    if(matrix && planner.groupedOutputPipeline && planner.scoreLookahead) {
      I prior=0;
      for(const auto &[id,l]:wideProductLanes)
        if(id<index && planner.nodes[id].outputs.front().dtype=="f32")++prior;
      const I width=wideWaveCapacity();
      // Early writes may move in front of a logically retired score or FIFO read.
      // Give each of the first waves independent rows and ports. The scheduler's
      // original read-before-write, queue, WS, SR and ACC guards still apply.
      if (planner.columnFlash && width == 4 && prior < (width - 1) * width &&
          wideProductLanes.count(index) && wideProductLanes.at(index).direct &&
          wideProductReads.count(index) && wideProductReads.at(index).size() == 2 &&
          llvm::all_of(wideProductReads.at(index), [&](const auto &segments) {
            return !segments.empty() && llvm::all_of(segments, [&](const auto &x) {
              return x.home && text(x.home, "hemisphere") == "west";
            });
          })) {
        const I word = s.target.memory().bytes_per_word;
        const I depth = std::min(s.target.memory().words_per_bank,
                                 s.target.memory().sram_depth_rows);
        const I wave = prior / width, slot = prior % width;
        const bool second = slot >= width / 2;
        // Keep the first pair off the queue of its exponent. Earlier full
        // queues should not be relocated merely to use an idle output port.
        const bool warm = !wave && slot == width - 1;
        // A four-head peak needs all score operands simultaneously.
        // If the two pairs occupy opposite weight banks, neither half
        // of a ping-pong interval can carry this reduction. Probe the
        // nearest non-weight quad above the reserved range for its
        // last slot, and the first independent low quad for its mate.
        const bool trailing = wave && second;
        if (word > 0 && request.rows == word && depth >= width * word &&
            planner.nodes[index].outputs.front().shape == V{word, word} &&
            (warm || trailing || (wave && !second))) {
          // In the last resident wave try the second low queue first, leaving
          // the first queue to its partner only where genuinely free.
          I upper = 0;
          for (I sl : weightSlotSlices) upper = std::max(upper, sl + 1);
          const I low = warm ? 0 : slot + 1 == width ? upper : (width - 1 - slot) * width;
          // The first wave after warmup can overlap the outstanding
          // rotary returns on the first non-weight quad.  Prefer its
          // other bank, away from both the page and the SUM queues.
          // Retry the original request if this quad has no spare word.
          // Keep the second pair in a common bank on the next wave,
          // below the weight range. This leaves the other bank usable by
          // the W8 load. It also separates the two queue sets of the Max.
          if (wave == 2 && second && !weightSlotSlices.empty()) {
            auto high = trial;
            high.prefer_tight_fit = false;
            const I first=*std::min_element(weightSlotSlices.begin(),weightSlotSlices.end());
            const I lane=slot+1==width ? first-width : 0;
            std::erase_if(high.candidates, [&](const auto &c) {
              return c.hemispheres!=1 || c.banks.size()!=1 || c.banks.front()!=0 ||
                     c.slices.size()!=width || c.slices.front()!=lane ||
                     llvm::any_of(c.slices,[&](I sl) {
                       return weightSlotSlices.count(sl) || dynamicPageSlices.count(sl);
                     });
            });
            for (auto &c:high.candidates)
              c.min_row=std::max<I>(c.min_row,lane ? (width-1)*word : 2*word+word/(width+1));
            if(!high.candidates.empty())
              if(auto choice=resources.allocate(high))return choice;
          }
          const bool splitBank = wave == 1 && slot + 1 == width && upper > 0;
          for (I bank = splitBank ? 1 : 0; bank >= 0; --bank) {
            auto preferred = trial;
            preferred.prefer_tight_fit = false;
            std::erase_if(preferred.candidates, [&](const auto &c) {
              if (c.hemispheres != 1 || c.slices.size() != width ||
                  c.banks.size() != 1 || c.banks.front() != bank) return true;
              for (I j = 0; j < width; ++j) {
                const I sl = c.slices[j];
                if (second ? (sl != low + j || weightSlotSlices.count(sl) ||
                              dynamicPageSlices.count(sl))
                           : !weightSlotSlices.count(sl)) return true;
              }
              return false;
            });
            // first-fit considers the live SSA set. Also exclude the actual
            // intervals written by every older head, including aliases whose
            // textual lifetime ended before this node but which could retire
            // during a physically earlier WS epoch. Keep all normal constraints.
            const I frontier = wideProductLanes.begin()->first;
            for (auto &c : preferred.candidates) {
              if (warm) c.min_row = std::max<I>(c.min_row, (width - 1) * word);
              if (!second) c.min_row = std::max<I>(c.min_row, wave * word);
            }
            auto probe = resources;
            bool legal = !preferred.candidates.empty();
            for (const auto &[id, home] : cache) {
              if (!legal) break;
              if (id.first < frontier || id.first >= index || !home ||
                  !home.get("slices") || text(home, "hemisphere") == "west" ||
                  (field(home, "bank") != bank && !field(home, "bank_tile_rows"))) continue;
              fc::analysis::MemoryResourceRegion old;
              for (I sl : slices(home))
                if (!llvm::is_contained(old.slices, sl) &&
                    llvm::any_of(preferred.candidates, [&](const auto &c) {
                      return llvm::is_contained(c.slices, sl);
                    })) old.slices.push_back(sl);
              if (old.slices.empty()) continue;
              if (!home.get("base_row") || !home.get("instruction_count") ||
                  field(home, "bank_tile_rows")) {
                legal = false;
                break;
              }
              old.name = request.name;
              old.banks = {bank};
              old.hemispheres = 1;
              old.base_row = field(home, "base_row");
              old.rows = field(home, "instruction_count");
              old.live_start = request.live_start;
              old.live_end = request.live_end;
              legal = probe.addConstraint(std::move(old));
            }
            if (legal)
              if (auto choice = probe.allocate(preferred))
                if (resources.reserveBinding(request, *choice)) return choice;
          }
        }
      }
      if(width==4 && prior>=4*width) {
        auto scoreAt=[&](I j) {
          return j>=0 && j<I(planner.nodes.size()) && planner.nodes[j].planarBf16Product &&
                 planner.nodes[j].outputs.front().dtype=="f32";
        };
        I low=index,high=index+1;
        while(scoreAt(low-1))--low;
        while(scoreAt(high))++high;
        // On a long score frontier, avoid straddling both live weight
        // banks for every four-head reduction. Leave the second pair
        // on two quiet, disjoint non-page queues while the first pair
        // reuses the bank opposite the next output projection.
        if(high-low>=width*width) {
          I wave=(index-low)/width, slot=(index-low)%width;
          if(wave && wave<width-1 && slot>=width/2) {
            I aboveWeights=0;
            for(I sl:weightSlotSlices)aboveWeights=std::max(aboveWeights,sl+1);
            const I first=slot==width/2?width:aboveWeights;
            auto quiet=trial;
            quiet.prefer_tight_fit=false;
            std::erase_if(quiet.candidates,[&](const auto &c) {
              return c.banks.size()!=1 || c.banks.front()!=1 || c.slices.size()!=width ||
                     c.slices.front()!=first ||
                     llvm::any_of(c.slices,[&](I sl){return weightSlotSlices.count(sl)||dynamicPageSlices.count(sl);});
            });
            if(!quiet.candidates.empty())if(auto choice=resources.allocate(quiet))return choice;
          }
          if(wave && slot<width/2) {
            auto opposite=trial;
            opposite.prefer_tight_fit=false;
            std::erase_if(opposite.candidates,[&](const auto &c) {
              return c.banks.size()!=1 || c.banks.front()!=I(wave<width-1) ||
                     llvm::any_of(c.slices,[&](I sl){return !weightSlotSlices.count(sl);});
            });
            if(!opposite.candidates.empty())if(auto choice=resources.allocate(opposite))return choice;
          }
        }
      }
      if(width==4 && prior<4*width) {
        const I bank=(prior%width)>=width/2;
        auto half=trial;
        for(auto &candidate:half.candidates)
          candidate.min_row=std::max<I>(candidate.min_row,((prior/width)%3)*s.target.memory().bytes_per_word);
        half.prefer_tight_fit=false;
        std::erase_if(half.candidates,[&](const auto &c){
          return c.banks.size()!=1 || c.banks.front()!=bank ||
              llvm::any_of(c.slices,[&](I slice){return !weightSlotSlices.count(slice);});
        });
        if(!half.candidates.empty())if(auto home=resources.allocate(half))return home;
      }
    }
    // Reserve page ports for subsequent score waves. A pending
    // gather can still be using the previous context in the meantime.
    if (!matrix && planner.groupedOutputPipeline && planner.scoreLookahead) {
      I returned=0;
      for(const auto &[q,l]:wideProductLanes)
        if(q<index && planner.nodes[q].outputs.front().dtype=="bf16")++returned;
      if (returned>=wideWaveCapacity() && returned<wideWaveCapacity()*3)
        std::stable_partition(trial.candidates.begin(),trial.candidates.end(),[&](const auto &c) {
          return llvm::none_of(c.slices,[&](I sl){return weightSlotSlices.count(sl);});
        });
    }
    // A trailing context may still be read by a FIFO after the next
    // weight stop. Avoid the page loader even for disjoint row ranges.
    I after=index+1;
    while(after<I(planner.nodes.size()) && planner.nodes[after].gatheredFifo)++after;
    if(!matrix && after>index+1 && after<I(planner.nodes.size()) &&
       !planner.nodes[after].planarBf16Product)
      std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
          [&](const auto &c) {return llvm::none_of(c.slices,[&](I slice) {
            return weightSlotSlices.count(slice) || dynamicPageSlices.count(slice);
          });});
    // After the final score wave, context results can be drained into
    // output stripes several waves later. Reusing a retired PV row here
    // would force the next context to wait for that stripe's FIFO read.
    // Prefer fresh rows on the same queues. The original allocation and
    // the scheduler's physical dependencies remain the fallback.
    if(!matrix && planner.columnFlash && planner.groupedOutputPipeline &&
       planner.scoreLookahead && wideProductLanes.count(index) &&
       wideProductLanes.at(index).direct &&
       planner.nodes[index].outputs.front().dtype=="bf16") {
      const I word=s.target.memory().bytes_per_word;
      const I depth=std::min(s.target.memory().words_per_bank,s.target.memory().sram_depth_rows);
      I score=-1;
      for(I i=I(planner.nodes.size())-1;i>=0;--i)
        if(planner.nodes[i].planarBf16Product && planner.nodes[i].outputs.front().dtype=="f32") {
          score=i;break;
        }
      if(score>=0 && score<index && request.rows>0 && request.rows<=depth &&
         planner.nodes[index].outputs.front().shape==V{request.rows,word}) {
        std::map<std::pair<I,I>,I> ends;
        for(const auto &[id,lane]:wideProductLanes) {
          if(id<=score || id>=index || !lane.direct)continue;
          auto it=cache.find({id,0});
          if(it==cache.end() || !it->second || field(it->second,"bank_tile_rows"))continue;
          auto home=it->second;
          const I end=field(home,"base_row")+field(home,"instruction_count");
          for(I slice:slices(home)) {
            auto &high=ends[{slice,field(home,"bank")}];
            high=std::max(high,end);
          }
        }
        if(!ends.empty()) {
          auto separated=trial;
          for(auto &c:separated.candidates)
            for(I slice:c.slices)for(I bank:c.banks)
              if(auto it=ends.find({slice,bank});it!=ends.end())
                c.min_row=std::max<I>(c.min_row,it->second);
          std::erase_if(separated.candidates,[&](const auto &c) {
            return c.slices.size()!=2 || c.banks.size()!=1 || c.min_row>depth-request.rows;
          });
          if(!separated.candidates.empty())
            if(auto home=resources.allocate(separated))return home;
        }
      }
    }
    if(auto home=resources.allocate(trial))return home;
  }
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
    if(planner.streamValueProjection && output>=0 &&
       (current.activationWindow>=0 || current.opensActivationWindow ||
        (current.projectionPageFamily>=0 && !current.gatheredFifo))) {
      // A captured feature tile feeds a different epoch from its writer.
      // Do not reuse its live siblings' ports just because their rows fit.
      const I anchor=current.activationWindow>=0?current.activationWindow:index;
      std::set<I> avoid(weightSlotSlices.begin(),weightSlotSlices.end());
      auto exclude=[&](mlir::DictionaryAttr home){
        if(home)for(I id:slices(home))avoid.insert(id);
      };
      for(const auto &[key,home]:live)
        if(key.first==-2 || (key.first>=0 && key.first<anchor &&
            !planner.nodes[key.first].gatheredFifo &&
            planner.nodes[key.first].projectionPageFamily>=0))exclude(home);
      const auto &page=planner.nodes[anchor];
      for(auto h:page.in)exclude(h);
      if(anchor!=index)for(auto h:page.out)exclude(h);
      for(I j=anchor+1;j<I(planner.nodes.size());++j) {
        const auto &peer=planner.nodes[j];
        if(peer.activationWindow!=anchor)break;
        if(index!=anchor && current.gatheredFifo==peer.gatheredFifo)continue;
        for(const auto &arg:peer.inputs)
          for(auto src:arg.refs.producers())
            if(auto h=cache.find(src);h!=cache.end())exclude(h->second);
        if(j<index) {
          for(auto h:peer.in)exclude(h);
          for(auto h:peer.out)exclude(h);
        }
      }
      // A head split across feature words is reassembled ahead of
      // the reduction. Keep the reduction inputs close to the VXM.
      if(current.gatheredFifo && current.mirroredJoin) {
        auto nearInputs=avoid;
        const I limit=s.target.memory().slices_per_hemisphere-
                      s.target.streams().mem_slices_per_register_group;
        for(auto &home:request.candidates)for(auto id:home.slices)
          if(id>=limit)nearInputs.insert(id);
        if(auto place=tryRoutes(nearInputs,{},true))return place;
        QueueSet active;
        const auto addQueues=[&](mlir::DictionaryAttr h) {
          if(h)for(auto id:slices(h))active.insert({id,field(h,"bank")});
        };
        for(I j=anchor;j<index;++j) {
          for(auto h:planner.nodes[j].in)addQueues(h);
          for(auto h:planner.nodes[j].out)addQueues(h);
        }
        for(const auto &[key,h]:live)if(key.first==-2)addQueues(h);
        std::set<I> distant(weightSlotSlices.begin(),weightSlotSlices.end());
        for(I id=limit;id<s.target.memory().slices_per_hemisphere;++id)distant.insert(id);
        if(auto place=tryRoutes(distant,active,true))return place;
      }
      const bool transfer=current.gatheredFifo || index==anchor;
      auto preferred=avoid;
      const I split=s.target.memory().slices_per_hemisphere/2;
      for(auto &home:request.candidates)for(auto id:home.slices)
        if((id<split)!=transfer)preferred.insert(id);
      if(auto place=tryRoutes(preferred,{},true))return place;
      if(auto place=tryRoutes(avoid,{},true))return place;
    }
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
