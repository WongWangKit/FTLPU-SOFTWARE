  // A direct, mirrored head capture can overlap earlier projections only
  // if they leave its output untouched. Try the ordinary route first. On
  // reuse of an expired home, search the original request at the same
  // fabric distance. This only ranks placements: the issue calendar must
  // still prove the complete transfer, including both sides of a tap.
  if(planner.columnFlash && planner.columnQK && planner.splitMxmResults &&
     weightPingPong && wideProductLanes.empty() && index>=0 && output>=0 &&
     request.search_rows && s.group>0) {
    const auto &panel=planner.nodes[index];
    const I width=s.target.memory().bytes_per_word;
    const bool padded=panel.inputs.size()==2 && panel.outputs.size()==1;
    const bool value=panel.inputs.size()==1 && !panel.fifoOutputLocalMxm.empty();
    if((padded || value) && panel.gatheredFifo && panel.mirroredJoin &&
       panel.in.empty() && !panel.deviceTaskDrain && !panel.drainedFifoTile &&
       !panel.fifoPanelRows && panel.activationWindow<0 && panel.parallel<0 &&
       output<I(panel.outputs.size()) && panel.outputs[output].dtype=="bf16" &&
       panel.outputs[output].shape==V{request.rows,width} && request.rows<=width) {
      const auto earlyHome=[&]() -> std::optional<fc::analysis::MemoryResourceRegion> {
        I source=-1;
        for(const auto &x:panel.inputs) {
          if(x.external() || x.refs.empty())return {};
          for(auto ref:x.refs.producers())source=std::max(source,ref.first);
        }
        if(source<0 || source>=index)return {};
        auto ordinary=resources;
        const auto first=ordinary.allocate(request);
        if(!first || first->slices.size()!=2 || first->banks.size()!=1)return {};
        const I group=first->slices.front()/s.group;
        if(first->slices.back()/s.group!=group)return {};

        // Import expired storage only into this probe. The recorded
        // lifetime and queue accesses of an accepted binding stay intact.
        auto probe=resources;
        for(const auto &[id,home]:cache) {
          if(id.first>=index || live.count(id) || !last.count(id) || last.at(id)<source ||
             !home || !home.get("slices") || !home.get("instruction_count") ||
             !home.get("base_row"))continue;
          const I rows=field(home,"instruction_count");
          if(rows<=0)continue;
          for(I sl:slices(home))if(sl/s.group==group) {
            if(field(home,"bank_tile_rows") ||
               !probe.addConstraint({"projection.prior",{sl},{field(home,"bank")},3,
                   field(home,"base_row"),rows,request.live_start,request.live_end,true,false}))
              return {};
          }
        }
        if(probe.reserve(*first))return {};

        auto trial=request;
        std::erase_if(trial.candidates,[&](const auto &c) {
          if(c.slices.size()!=2 || c.banks.size()!=1 || c.hemispheres!=first->hemispheres ||
             llvm::any_of(c.slices,[&](I sl) {
               return sl/s.group!=group || weightSlotSlices.count(sl) || dynamicPageSlices.count(sl);
             }))return true;
          // The split V outputs were routed to specific local MXMs.
          if(value && c.slices!=first->slices)return true;
          for(auto sibling:panel.out)
            for(I sl:slices(sibling))if(llvm::is_contained(c.slices,sl))return true;
          return false;
        });
        // Keep one full score tile per active head free at low addresses
        // in the FP32 scratch bank. Prefer the existing pair over changing
        // the local port even when the other pair is at the same distance.
        const I scratchRows=width*s.target.throughput().mxms_per_hemisphere*
                            s.target.memory().hemispheres;
        for(auto &c:trial.candidates)if(c.banks.front()==0)
          c.min_row=std::max<I>(c.min_row,scratchRows);
        std::stable_partition(trial.candidates.begin(),trial.candidates.end(),
                              [&](const auto &c){return c.slices==first->slices;});
        if(auto near=probe.allocate(trial))return near;

        // A padded Q/K panel can be ready many projections before its
        // ordinary home. In particular, a final projection may still
        // read the hidden state there, or its companion FIFO may still
        // be reading an old rotary word. Check the actual overlap, not
        // just the slice. Keep split value returns on their local MXMs.
        if(!padded || !planner.groupedOutputPipeline || !planner.scoreLookahead ||
           request.rows!=width || first->banks.front()!=1)return {};
        I end=index-1;
        while(end>=0 && planner.nodes[end].gatheredFifo &&
              planner.nodes[end].activationWindow<0)--end;
        if(end<0)return {};
        const I anchor=planner.nodes[end].opensActivationWindow?end:
                       planner.nodes[end].activationWindow;
        if(anchor<=source || anchor>end || !planner.nodes[anchor].opensActivationWindow)
          return {};
        auto remote=resources;
        bool blocked=false;
        for(const auto &[id,home]:cache) {
          if(id.first>=index || live.count(id) || !last.count(id) || last.at(id)<source ||
             !home || !home.get("slices") || !home.get("instruction_count") ||
             !home.get("base_row"))continue;
          const I n=field(home,"instruction_count"),row=field(home,"base_row");
          if(n<=0)continue;
          const I bank=field(home,"bank"),until=last.at(id);
          // Retired split projections occupy rows in both banks. Reuse
          // the planner's placement decoder, exactly as for a live
          // tensor, rather than rejecting all routes because a different
          // slice pair once held a striped value.
          const bool tiled=field(home,"bank_tile_rows")!=0;
          if((!bank || tiled) && !fc::analysis::addMemoryPlacementConstraint(
               remote,s.target,home,"projection.origin",request.live_start,
               request.live_end))return {};
          for(I slice:slices(home)) {
            if((tiled || bank==first->banks.front()) && until>=anchor && until<=end &&
               row<first->base_row+width && first->base_row<row+n &&
               llvm::is_contained(first->slices,slice)) {
              const auto &reader=planner.nodes[until];
              if(until==anchor || (reader.activationWindow==anchor &&
                 reader.fifoCaptureSide==panel.fifoCaptureSide))blocked=true;
            }
          }
        }
        if(!blocked)return {};
        auto distant=request;
        std::erase_if(distant.candidates,[&](const auto &c) {
          return c.slices.size()!=2 || c.banks.size()!=1 || c.banks.front()!=0 ||
              c.hemispheres!=first->hemispheres || c.slices.front()/s.group==group ||
              c.slices.front()/s.group!=c.slices.back()/s.group ||
              llvm::any_of(c.slices,[&](I sl) {
                return weightSlotSlices.count(sl) || dynamicPageSlices.count(sl);
              });
        });
        for(auto &c:distant.candidates)c.min_row=std::max<I>(c.min_row,scratchRows);
        // Preserve the low queues for the first score/PV wave if
        // another high-row slot is available. All distances are derived
        // from this new binding by the ordinary FIFO and product emitters.
        std::stable_partition(distant.candidates.begin(),distant.candidates.end(),
            [&](const auto &c) {
              return c.slices.front()/s.group>=s.target.throughput().mxms_per_hemisphere;
            });
        return remote.allocate(distant);
      };
      if(auto choice=earlyHome())if(resources.reserve(*choice))return choice;
    }
  }
