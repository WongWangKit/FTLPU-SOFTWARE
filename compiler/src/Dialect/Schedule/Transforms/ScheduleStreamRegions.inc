// The physical Stream graph has already been bound and checked. All timed
// effects, queue reservations and inter-region overlap are local to scheduling.
  void scheduleNativeRegions() {
    for (auto &node : planner.nodes) {
      if (!node.module) continue;
      const I nodeIndex=&node-planner.nodes.data();
      mlir::PassManager pm(&s.context);
      pm.enableVerifier(false);
      pm.addNestedPass<mlir::func::FuncOp>(
          fc::create_lower_stream_to_schedule_pass(planner.ffnStrategy));
      if(std::getenv("FTLPU_GRAPH_PROGRESS"))
        llvm::errs()<<"graph: native schedule "<<nodeIndex<<" "<<node.name<<"\n";
      try {
        if (mlir::failed(pm.run(*node.module)))
          throw std::runtime_error("native lowering returned failure");
      } catch (const std::exception &error) {
        throw std::runtime_error("planned graph schedule lowering failed for " +
                                 node.name + ": " + error.what());
      }
      // Report a native emitter's invalid physical route at its owning node,
      // before graph cloning loses that resource-planning context.
      node.function.walk([&](fc::schedule::MemTransferOp op) {
        if (op.getHemisphere() < 0 ||
            op.getHemisphere() >= s.target.memory().hemispheres ||
            op.getSlice() < 0 ||
            op.getSlice() >= s.target.memory().slices_per_hemisphere) {
          std::string instruction;
          llvm::raw_string_ostream stream(instruction);
          op->print(stream);
          throw std::runtime_error("native MEM route is outside target for " +
                                   node.name + ": " + stream.str());
        }
      });
      auto ret = llvm::cast<mlir::func::ReturnOp>(
          node.function.front().getTerminator());
      for (I oi = 0; oi < I(node.out.size()); ++oi) {
        auto binding =
            ret.getOperand(oi).getDefiningOp<fc::schedule::BindingOp>();
        if (binding && text(binding.getPlacement(),"kind")=="fp16_mxm_block4_partition_distributed_16") {
          auto layout=binding.getPlacement();
          if(s.change(layout,J{{"kind",text(node.out[oi],"kind")}})!=node.out[oi])
            throw std::runtime_error("native L2 output changed allocated storage");
          node.out[oi]=layout; cache[{nodeIndex,oi}]=layout;
        }
        if (binding && binding->hasAttr("token_phase")
            && (text(binding.getPlacement(),"kind")=="token_partition_planar"
                || text(binding.getPlacement(),"kind")=="token_partition_east_first_planar")) {
          auto layout=binding.getPlacement();
          if(s.change(layout,J{{"kind",text(node.out[oi],"kind")}})!=node.out[oi])
            throw std::runtime_error("token partition changed allocated storage");
          node.out[oi]=layout;
          const I index=&node-planner.nodes.data();
          cache[{index,oi}]=layout;
        }
        if (!binding || binding.getPlacement() != node.out[oi]) {
          llvm::errs() << "planned output: " << node.out[oi] << "\n";
          if (binding) llvm::errs() << "emitted output: " << binding.getPlacement() << "\n";
          throw std::runtime_error(
              "native emitter did not honor graph output placement: " +
              node.name);
        }
      }
    }
  }
  void checkProjectionConvQueues() {
    using Queue = std::tuple<I,I,I>;
    struct Usage {
      std::set<Queue> mem;
      std::set<I> streams;
      bool mxm=false, vxm=false, sxm=false;
    };
    const auto usage=[](Node& node) {
      Usage result;
      node.function.walk([&](mlir::Operation* op) {
        auto name=op->getName().getStringRef();
        result.mxm |= name.starts_with("ftlpu.schedule.mxm");
        result.vxm |= name=="ftlpu.schedule.native_vxm_frames";
        result.sxm |= name.starts_with("ftlpu.schedule.sxm");
        if(auto transfer=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
          result.mem.emplace(transfer.getHemisphere(), transfer.getSlice(), integer(op,"bank"));
          result.streams.insert(transfer.getPackedStream());
        }
      });
      return result;
    };
    for(I i=0;i<I(planner.nodes.size());++i) {
      auto& page=planner.nodes[i];
      if(page.projectionConvGroup!=i)continue;
      const auto p=usage(page);
      std::string reason="enabled";
      if(!p.mxm || p.vxm || p.sxm || p.mem.empty() ||
         llvm::any_of(p.streams,[](I sr){return sr!=10 && sr!=11 && sr!=20 && sr!=21 && sr!=31 && sr!=42 && sr!=43;}))
        reason="serialized_projection_resources";
      I end=i+1;
      llvm::json::Array names;
      llvm::json::Array excludedWaveQueues;
      // The MXM program is continuous. Only overlap as many complete
      // bilateral Conv waves as can run without reloading a VXM queue.
      // One native CONFIG and at most one intervening wait per issue.
      if(!page.projectionVectorMember) {
        std::map<I,I> slots;
        I wave=end;
        while(wave<I(planner.nodes.size()) && planner.nodes[wave].projectionConvGroup==i) {
          I next=wave;
          const I parallel=planner.nodes[wave].parallel;
          do {
            planner.nodes[next].function.walk([&](fc::schedule::NativeVxmFramesOp op) {
              slots[0]+=op.getFrames();
            });
            ++next;
          } while(parallel>=0 && next<I(planner.nodes.size()) &&
                  planner.nodes[next].projectionConvGroup==i && planner.nodes[next].parallel==parallel);
          for(const auto &[queue,slotCount]:slots) {
            if(slotCount>s.target.icu_memory().vxm_imem_depth)
              excludedWaveQueues.push_back(J{{"first_excluded_wave",planner.nodes[wave].name},
                {"queue",queue},{"planned_slot_bound",slotCount},
                {"depth",s.target.icu_memory().vxm_imem_depth}});
          }
          if(!excludedWaveQueues.empty())break;
          wave=next;
        }
        for(I j=wave;j<I(planner.nodes.size()) && planner.nodes[j].projectionConvGroup==i;++j)
          planner.nodes[j].projectionConvGroup=-1;
        if(wave==end)reason="serialized_vxm_imem_capacity";
      }
      for(;end<I(planner.nodes.size()) && planner.nodes[end].projectionConvGroup==i;++end) {
        auto& conv=planner.nodes[end];
        const auto v=usage(conv);
        names.push_back(conv.name);
        // The mirrored member shares its partner's VXM columns and emits
        // only its physical MEM transfers. Each pair needs exactly one
        // native VXM program, emitted by its non-mirrored member.
        if(v.mxm || v.sxm || v.mem.empty() ||
           (conv.projectionVectorMember ? !v.vxm :
               v.vxm==conv.function->hasAttr("ftlpu.depthwise_conv_mirror")))
          reason="serialized_conv_resources";
        for(I sr:v.streams) {
          if(p.streams.count(sr))reason="serialized_shared_sr";
          const auto &ports=s.target.streams();
          if(sr>=ports.streams_per_direction && ftlpu::software::runtime::c2cDefaultStream(
               sr-ports.streams_per_direction,ports.streams_per_direction,
               ports.c2c_streams_per_direction))reason="serialized_c2c_sr";
        }
        for(auto queue:v.mem) {
          if(p.mem.count(queue))reason="serialized_shared_mem_queue";
          // Both banks of these queues can service the current/next weight
          // page. Never move an ordinary Conv instruction across WRITE_SYNC.
          if(weightPingPong && weightSlotSlices.count(std::get<1>(queue)))
            reason="serialized_weight_prefetch_queue";
        }
      }
      for(I j=i;j<end;++j) {
        auto& member=planner.nodes[j];
        // A trailing vector drain occurs after max(projection, vector) end.
        // Never reload an ICU in the middle of a concurrent group.
        if(member.function->hasAttr("ftlpu.imem_drain_after") &&
            !(page.projectionVectorMember && j==end-1))reason="serialized_drain";
        for(I output=0;output<I(member.outputs.size());++output)
          if(retainedOutputHomes.count({j,output}))reason="serialized_output_copy";
      }
      for(I j=i;j<end;++j)planner.nodes[j].projectionConvReady=reason=="enabled";
      if(page.projectionVectorMember)
        projectionVectorReport.push_back(J{{"projection",page.name},{"vectors",std::move(names)},
                                          {"status",reason}});
      else
        projectionConvReport.push_back(J{{"projection",page.name},{"convolutions",std::move(names)},
                                         {"status",reason},{"vxm_imem_exclusions",std::move(excludedWaveQueues)}});
      i=end-1;
    }
  }
  void checkProjectionSolveQueues() {
    using Queue=std::tuple<I,I,I>;
    for(I ni=0;ni<I(planner.nodes.size());++ni) {
      auto& projection=planner.nodes[ni];
      const I peer=projection.projectionSolvePeer;
      if(peer<=ni)continue;
      auto& solve=planner.nodes[peer];
      const auto memQueues=[](Node& node) {
        std::set<Queue> queues;
        node.function.walk([&](fc::schedule::MemTransferOp op) {
          queues.emplace(op.getHemisphere(),op.getSlice(),integer(op,"bank"));
        });
        return queues;
      };
      auto p=memQueues(projection),q=memQueues(solve);
      bool conflict=llvm::any_of(p,[&](const Queue& queue){return q.count(queue)!=0;});
      bool projectionUsesVector=false,projectionStagesInput=false;
      projection.function.walk([&](fc::schedule::MemTransferOp op) {
        const I stream=op.getPackedStream();
        // A distributed activation staging prologue is passive MEM/SR,
        // not VXM. It must not share the solve's fixed-port streams.
        projectionStagesInput |= stream!=8 && stream!=9 && stream!=31
            && stream!=40 && stream!=41;
      });
      projection.function.walk([&](mlir::Operation* op) {
        const auto name=op->getName().getStringRef();
        projectionUsesVector |= name=="ftlpu.schedule.native_vxm_frames" || name.starts_with("ftlpu.schedule.sxm");
      });
      const bool enabled=!conflict && !projectionUsesVector && !projectionStagesInput;
      projectionSolveReport.push_back(J{{"projection",projection.name},{"solve",solve.name},
          {"status",enabled?"enabled":conflict?"serialized_shared_mem_queue":"serialized_projection_staging"},
          {"projection_mem_queues",I(p.size())},{"solve_mem_queues",I(q.size())},
          {"compute_imem_reload","global compute drain before loading the next queue image"}});
      if(!enabled) {
        projection.projectionSolvePeer=-1;solve.projectionSolvePeer=-1;
      }
    }
  }
  void verifyProjectionVectorEmission(I ni, mlir::Operation *watermark,
                                      mlir::Operation *preparationEnd) {
    const auto &node=planner.nodes[ni];
    if(!node.projectionVectorMember || !node.projectionConvReady ||
       node.projectionConvGroup==ni)return;
    using Queue=std::tuple<I,I,I>;
    std::set<Queue> queues;
    std::set<I> streams;
    planner.nodes[node.projectionConvGroup].function.walk([&](fc::schedule::MemTransferOp op) {
      queues.emplace(op.getHemisphere(),op.getSlice(),integer(op,"bank"));
      streams.insert(op.getPackedStream());
    });
    // Preparation is scheduled inside the projection interval as well. Check
    // every emitted transport, including broadcasts and passive scratch hops.
    // A failed proof discards this schedule and retries from the original SSA.
    bool preparing=watermark!=preparationEnd;
    for(auto *op=watermark->getNextNode();op;op=op->getNextNode()) {
      if(auto mem=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
        if(queues.count({mem.getHemisphere(),mem.getSlice(),integer(op,"bank")}) ||
           streams.count(mem.getPackedStream()) ||
           (weightPingPong && weightSlotSlices.count(mem.getSlice())))
          throw GraphSramAllocationFailure("projection/vector preparation shares a MEM queue or SR: node="+
              std::to_string(ni)+" hemisphere="+std::to_string(mem.getHemisphere())+
              " slice="+std::to_string(mem.getSlice())+" bank="+std::to_string(integer(op,"bank"))+
              " stream="+std::to_string(mem.getPackedStream())+
              " queue_conflict="+std::to_string(queues.count({mem.getHemisphere(),mem.getSlice(),integer(op,"bank")}))+
              " sr_conflict="+std::to_string(streams.count(mem.getPackedStream())));
      } else if(op->getName().getStringRef().starts_with("ftlpu.schedule.sxm")) {
        for(auto name:{"source_streams","destination_streams"})
          if(auto ids=op->getAttrOfType<mlir::ArrayAttr>(name))
            for(auto id:ids)if(streams.count(llvm::cast<mlir::IntegerAttr>(id).getInt()))
              throw GraphSramAllocationFailure("projection/vector transpose shares an SR");
      } else if(op->getName().getStringRef().starts_with("ftlpu.schedule.mxm")) {
        throw GraphSramAllocationFailure("projection/vector preparation requires MXM");
      } else if(preparing && llvm::isa<fc::schedule::NativeVxmFramesOp>(op)) {
        throw GraphSramAllocationFailure("projection/vector preparation requires VXM");
      }
      if(op==preparationEnd)preparing=false;
    }
  }
  void prepare(I ni, std::set<Key> &prepared) {
    auto &node = planner.nodes[ni];
    for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
      auto &a = node.inputs[idx];
      auto p = node.in[idx];
        if (!a.external()) {
          if (!node.stagedInputs[idx])
            materialize(a, p,false,{ni,idx});
        prepared.insert({ni, idx});
      } else if (node.stagedInputs[idx]) {
        prepared.insert({ni,idx});
      } else if (scalar(p) || text(p, "kind") == "fp16_pair_planar" ||
                 text(p, "kind") == "fp32_quad_planar" ||
                 text(p, "kind") == "fp16_mxm_distributed_16") {
        auto prior = nodeInput(ni,idx);
        if (prior.p != p)
          move(prior.p, p, a.shape, a.shape, range(a.size()), range(a.size()));
        prepared.insert({ni, idx});
      }
    }
  }
  // Materialize the physical dataflow before emitting native Schedule domains.
  // Each port names either a checkpoint region or an SSA producer and relative
  // element ranges. Placed native operator bodies keep their private ABI.
  void scheduleStreamRegions(mlir::DictionaryAttr zeroP,
      std::map<I,Static> &returnedInputs, const std::set<I> &deferredPeerColumns,
      llvm::json::Array handoffReport) {
    scheduleNativeRegions();
    checkProjectionSolveQueues();
    checkProjectionConvQueues();
    std::set<Key> prepared;
    // Retain immutable broadcast weights across consecutive native norm
    // tiles. Verify the emitted writes before reuse; equal constants alone
    // do not prove that their temporary execution home is still resident.
    struct ResidentNormWeight {
      I binding;
      mlir::DictionaryAttr home;
      mlir::Operation *watermark;
    };
    std::optional<ResidentNormWeight> residentNormWeight;
    std::map<I,ResidentNormWeight> residentProjectionBindings;
    struct StagedProjectionInput {
      I page;
      mlir::DictionaryAttr home;
      mlir::Operation *watermark;
    };
    std::optional<StagedProjectionInput> stagedProjectionInput;
    struct StagedVectorInput {
      Tensor value;
      mlir::DictionaryAttr home;
      mlir::Operation *watermark;
      I lastConsumer;
      I operand;
    };
    std::vector<StagedVectorInput> stagedFlashInputs;
    std::optional<StagedVectorInput> stagedHead;
    // The page DMA writes are linked later. Exclude their queues as well as
    // checking writes already present in the compute schedule below.
    std::set<I> pagedSlices = weightSlotSlices;
    for (const auto &entry : statics) {
      auto home = entry.second.p;
      if (!field(home, "page_rows"))
        continue;
      for (I slice : slices(home))
        pagedSlices.insert(slice);
      if (auto storage = home.getAs<mlir::ArrayAttr>("page_storage_slices"))
        for (auto slice : storage)
          pagedSlices.insert(llvm::cast<mlir::IntegerAttr>(slice).getInt());
    }
    I normSafeStart=-1, normNextCursor=-1;
    I serialFrameNode=-1, serialFrameReady=-1, serialFrameCursor=-1;
    mlir::Operation *conversionBegin=nullptr, *conversionEnd=nullptr;
    dynamicPageSlices=pagedSlices;
    I parallelStart = 0, parallelEnd = 0, residentStripeStart=0;
    std::pair<I,I> residentWeightStop{-1,-1};
    I residentKStart=-1;
    I projectionSolveStart=0,projectionSolveEnd=0;
    I projectionConvEnd=0;
    std::vector<I> parallelNodes;
    const auto overlapPolicy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.graph_schedule_overlap");
    graphScheduleEnabled=!overlapPolicy || overlapPolicy.getValue();
    // A prefetched page may own an SR or a MEM queue in an earlier kernel.
    // Its dynamic C2C window is not a statically timed compute reservation.
    if(weightPingPong && !pagedSlices.empty()) {
      bool hasPage=false;
      for(const auto &[identity,binding]:statics) {
        if(!field(binding.p,"page_rows"))continue;
        hasPage=true;
        const I consumer=field(binding.p,"page_last_consumer_node",
                               field(binding.p,"page_consumer_node",-1));
        if(consumer<0 || consumer>=I(planner.nodes.size())) {
          graphScheduleBoundary="unbounded_dynamic_prefetch";
          break;
        }
        lastPrefetchConsumer=std::max(lastPrefetchConsumer,consumer);
      }
      if(!hasPage)graphScheduleBoundary="unbounded_dynamic_prefetch";
    }
    graphScheduleFloor=s.cursor;
    if(graphScheduleEnabled)producerReady.assign(planner.nodes.size(),graphScheduleFloor);
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      // Only concatenate closed local columns with identical source ports
      // and destination routing. All reads stay on distinct queues from
      // all writes. The FIFO advances at its native full-tile interval.
      const auto continueFifo=[&] {
        if (joinPanelCapture(ni)) return true;
        if(!graphRegion || !graphRegion->barrier.empty() || graphRegion->fifoColumns.empty() ||
           !node.fifoTileTrain || node.inputs.size()!=1 || pairedWindows.empty())return false;
        const auto &first=planner.nodes[graphRegion->node];
        if(first.fifoLocalRows!=node.fifoLocalRows || first.inputs.size()!=1 || first.inputs[0].shape!=node.inputs[0].shape ||
           first.inputs[0].refs.producers()!=node.inputs[0].refs.producers())return false;
        const auto a=cache.at({graphRegion->node,0}), b=cache.at({ni,0});
        return slices(a)==slices(b) && field(a,"bank")==field(b,"bank");
      }();
      if(!continueFifo) {
        if(finishGraphRegion()) {
          normSafeStart=normNextCursor=-1;
          serialFrameNode=-1;
        }
        // In a mixed graph the resident raw-BF16 contraction uses native
        // frames. Segregate its image from compact projection and norm
        // commands. No dynamic FP8 weight queue may cross these drains.
        if(ni>0 && node.residentAttention!=planner.nodes[ni-1].residentAttention &&
           weightPingPong && !pairedWindows.empty()) {
          s.cursor=std::max(s.cursor,latestPhysicalIssueEnd);
          graphScheduleFloor=s.cursor;
          fencePhysicalRegions(s.cursor);
          normSafeStart=normNextCursor=-1;
          serialFrameNode=-1;
          s.emit("timeline",J{{"name","device_task.drain."+planner.nodes[ni-1].name},
                               {"start",s.cursor-1},{"end",s.cursor}});
        }
        inResidentAttention=node.residentAttention && !pairedWindows.empty();
        beginGraphRegion(ni);
      }
      transportNode=ni;
      s.concurrentTransportStreams.clear();
      s.deferTransportDrains=node.projectionVectorMember && node.projectionConvReady &&
          node.projectionConvGroup!=ni;
      if(node.projectionVectorMember && node.projectionConvReady && node.projectionConvGroup!=ni)
        planner.nodes[node.projectionConvGroup].function.walk([&](fc::schedule::MemTransferOp op) {
          s.concurrentTransportStreams.insert(op.getPackedStream());
        });
      bool nativeRmsNorm=false, reusedNormWeight=false;
      auto *vectorWatermark=&s.function.front().back();
      bool reusedProjectionInput = false;
      if(node.module && node.parallel<0)
        node.function.walk([&](fc::schedule::TimelineOp timeline) {
          nativeRmsNorm |= timeline.getName()=="rmsnorm.direct_planar_ingress";
        });
      if(!nativeRmsNorm)residentNormWeight.reset();
      llvm::outs() << "plan " << ni << " " << node.name << "\n";
      s.transportPhase=node.name;
      s.transportReason="consumer_layout_conversion";
      auto multicast=planner.policies.getAs<mlir::BoolAttr>("ftlpu.passive_sr_multicast");
      s.consumerMulticast=nativeRmsNorm ||
          (node.pairedColumnReader>=0 && node.inputs.size()==2 &&
           node.inputs.front().dtype=="bf16" && node.inputs.back().dtype=="bf16" &&
           s.target.streams().streams_per_direction>=22 && (!multicast || multicast.getValue()));
      emitProjectionReplicas(ni);
      if(node.projectionSolvePeer>ni) {
        prepare(ni,prepared);
        prepare(node.projectionSolvePeer,prepared);
      }
      if(node.projectionConvReady && !node.projectionVectorMember && node.projectionConvGroup==ni) {
        for(I peer=ni;peer<I(planner.nodes.size()) &&
            planner.nodes[peer].projectionConvGroup==ni;++peer)
          prepare(peer,prepared);
      }
      for(I operand=0;operand<I(node.inputs.size());++operand) {
        auto found=wideBroadcastOperands.find({ni,operand});
        if(found==wideBroadcastOperands.end() || emittedWideBroadcasts.count(found->second)) continue;
        const auto key=found->second;
        const Key sourceKey{std::get<0>(key),std::get<1>(key)};
        const I sourceRow=std::get<2>(key);
        const auto src=cache.at(sourceKey),dst=wideBroadcastHomes.at(key);
        const I heads=planner.nodes[sourceKey.first].outputs[sourceKey.second].shape.back();
        const auto ss=slices(src),ds=slices(dst);
        const I begin=s.cursor;
        for(I pair=0;pair<2;++pair) {
          const I capture=s.cursor+32;
          I end=capture;
          for(I side=0;side<2;++side) {
            auto from=s.change(src,J{{"hemisphere",side?"west":"east"}});
            auto to=s.change(dst,J{{"hemisphere",side?"west":"east"}});
            s.emit("sxm",J{{"cycle",capture},{"hemisphere",side},{"opcode","transpose"},
                {"source_streams",s.array({16,17})},{"destination_streams",s.array({32+side*16,33+side*16})},
                {"permute_map",s.array(range(32))},{"weight_layout","wide_matrix"},
                {"repeat_count",1},{"repeat_interval",32},{"wave_count",1},{"wave_interval",32}});
            for(I byte=0;byte<2;++byte) {
              I plane=pair*2+byte;
              const I readLatency=*s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                  fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,ss[plane]);
              const I writeLatency=*s.target.transport_latency(fc::target::StreamEndpoint::SxmResult,
                  fc::target::StreamEndpoint::Mem,fc::target::StreamDirection::West,ds[plane]);
              s.mem(capture-readLatency,from,plane,"read",field(src,"base_row")+sourceRow,16+byte,{32,1,1},{0,0,0},{1,32,32});
              s.mem(capture+ftlpu::software::sxm_timing::wide_tile::output_offset+writeLatency,to,plane,"write",field(dst,"base_row"),32+side*16+byte,
                  {heads,1,1},{1,0,0},{1,heads,heads});
              end=std::max(end,capture+ftlpu::software::sxm_timing::wide_tile::output_offset+writeLatency+32);
            }
          }
          s.cursor=end+32;
        }
        s.emit("timeline",J{{"name","wide_scalar_broadcast"},{"start",begin},{"end",s.cursor}});
        emittedWideBroadcasts.insert(key);
      }
      llvm::outs().flush();
      if (!node.module) {
        // Balance packed materializations between the two SXM fabrics. A
        // fixed West home concentrates every later unpack on one iMEM.
        if (node.projectionBias) { emitProjectionBias(ni); continue; }
        if (node.pairedPageSum) { emitPairedProjectionSum(ni); continue; }
        if (node.planarBf16Product) { emitWideBf16Product(ni); continue; }
        if (node.videoGather) { emitVideoGather(ni); continue; }
        if (node.gatheredFifo) {
          const bool followsConversion=ni>0 && serialFrameNode==ni-1 && lastStreamFence==ni-1 &&
              serialFrameCursor==s.cursor && serialFrameReady<=s.cursor &&
              graphRegion && graphRegion->node==ni &&
              graphRegion->originalCursor==s.cursor && conversionBegin && conversionEnd &&
              graphRegion->before==&s.function.front().back();
          emitGatheredFifo(ni,followsConversion?conversionBegin:nullptr,
                           followsConversion?conversionEnd:nullptr);
          continue;
        }
        if (node.planarNormEpsilon > 0) { emitPlanarRmsNorm(ni); continue; }
        if (node.planarRotaryDim) {
          emitPlanarRotary(ni);
          for (auto it=live.begin();it!=live.end();)
            if(last[it->first]==ni)it=live.erase(it);else ++it;
          continue;
        }
        auto p = cache.at({ni, 0});
        J joinInfo{{"node",ni},{"name",node.name},{"layout_join",true}};
        joinInfo["access_decision"]=node.viewReason;
        s.transportReason=node.viewReason.empty()?"consumer_layout_conversion":node.viewReason;
        if(node.addressOnlyView) {
          joinInfo["materialized"]=false;
        } else if(node.materializedView) {
          auto attrs=mlir::NamedAttrList(p);attrs.erase("planar_read");
          materialize(*node.materializedView,attrs.getDictionary(&s.context));
          joinInfo["logical_rows"]=node.outputs[0].shape[0];
          joinInfo["stored_rows"]=node.materializedView->shape[0];
        } else
        if(node.streamedTransposeJoin) {
          joinInfo["vxm_sxm_direct_transpose"]=true;
          joinInfo["materialized_before_transpose"]=false;
        } else if(auto heads=p.getAs<mlir::ArrayAttr>("mxm_lhs_head_rows")) {
          joinInfo["native_mxm_lhs_view"]=true;
          joinInfo["source_slices"]=s.array(slices(p));
          joinInfo["source_bank"]=field(p,"bank");
          V rows;for(auto head:heads)rows.push_back(llvm::cast<mlir::IntegerAttr>(head).getInt());
          joinInfo["head_base_rows"]=s.array(rows);
        } else if(node.fifoTileTrain) {
          I lead=1;
          for(auto key:node.inputs[0].refs.producers()) {
            auto home=cache.at(key);
            if(overlap(home,p))throw GraphSramAllocationFailure("replan FIFO queue alias at "+node.name);
            for(auto plane:slices(home))
              lead=std::max<I>(lead,1+s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                  fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,plane).value());
          }
          const I launch=continueFifo?graphRegion->fifoColumns.back().end:s.cursor+lead;
          llvm::SaveAndRestore<std::optional<I>> captures(fifoCapture,launch);
          const I first=*fifoCapture;
          llvm::SaveAndRestore<std::optional<std::array<I,2>>> savedSides(fifoSideNext);
          if(node.fifoLocalRows)fifoSideNext=std::array<I,2>{first,first};
          materialize(node.inputs[0],p);
          if(graphRegion)graphRegion->fifoColumns.push_back({ni,first,*fifoCapture});
          if((fifoSideNext && fifoSideNext->front()!=fifoSideNext->back()) ||
             (*fifoCapture-first)*(node.fifoLocalRows?2:1)!=node.inputs[0].size()/ftlpu::sxm_fifo::width)
            throw GraphSramAllocationFailure("replan FIFO: incomplete transpose at "+node.name);
        } else if (!node.inputs[0].external()) {
          const auto residentPolicy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
          const bool saved=s.consumerMulticast;
          llvm::SaveAndRestore<bool> tapPool(s.independentTapStreams,
              graphScheduleEnabled && (!weightPingPong || inResidentAttention) && !pairedWindows.empty() && node.mirroredJoin);
          s.consumerMulticast |= preferMirroredTap(ni) ||
              (residentPolicy && residentPolicy.getValue() && (!weightPingPong || inResidentAttention) &&
               node.mirroredJoin && joinedRegions.count({ni,0}));
          materialize(node.inputs[0], p);
          s.consumerMulticast=saved;
        }
        nodeRanges.push_back(std::move(joinInfo));
        for (auto it = live.begin(); it != live.end();)
          if (last[it->first] == ni)
            it = live.erase(it);
          else
            ++it;
        continue;
      }
      if (node.parallel >= 0 &&
          (ni == 0 || planner.nodes[ni - 1].parallel != node.parallel)) {
        for (I pi = ni; pi < I(planner.nodes.size()) &&
                        planner.nodes[pi].parallel == node.parallel;
             ++pi) {
          if(!node.projectionConvReady)prepare(pi, prepared);
        }
        parallelStart = s.cursor + 64;
        parallelEnd = parallelStart;
        parallelNodes.clear();
      }
      mlir::IRMapping mapping;
      std::map<I, std::pair<mlir::DictionaryAttr, Static>> relocated;
      for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
        s.transportReason="consumer_layout_conversion";
        for(const auto &item:node.accessPlans)if(auto entry=item.getAsObject())
          if(entry->getInteger("input")==idx)
            if(auto reason=entry->getString("reason"))s.transportReason=reason->str();
        auto &a = node.inputs[idx];
        auto p = node.in[idx];
        bool movable = node.stagedInputs[idx] || p.get("dense_attention_role") || scalar(p) || text(p, "kind") == "fp16_pair_planar" ||
                       text(p, "kind") == "fp16_mxm_activation_planar" ||
                       text(p, "kind") == "fp32_quad_planar" ||
                       text(p, "kind") == "fp16_mxm_distributed_16";
        if (a.external() && node.recurrent && idx == 5) {
          if (initialStateBindings.count(ni)) mapping.map(node.function.getArgument(idx),initialStateBindings.at(ni));
          else {
            s.copy(zeroP, p, V(field(p, "instruction_count"), 0),range(field(p, "instruction_count")));
            mapping.map(node.function.getArgument(idx),s.binding(a, p, "internal", s.internal++,"initial_recurrent_state"));
          }
        } else if (a.external() && text(p,"kind") == "fp16_projection_bias_x4") {
          // Preserve the native bias read bank/queues. Relocating those reads
          // after scheduling can collide with the raw-Q FIFO on the other
          // bank; copy the immutable packed planes into their native home
          // before this attention batch starts instead.
          const auto prior=nodeInput(ni,idx);
          if (prior.p != p) {
            const auto sourceSlices=slices(prior.p), destSlices=slices(p);
            for (I pair=0;pair<I(destSlices.size())/2;++pair) {
              auto src=s.change(prior.p,J{{"kind","fp16_pair_planar"},
                  {"slices",s.array({sourceSlices[2*pair],sourceSlices[2*pair+1]})}});
              auto dst=s.change(p,J{{"kind","fp16_pair_planar"},
                  {"slices",s.array({destSlices[2*pair],destSlices[2*pair+1]})}});
              s.copy(src,dst,range(field(p,"instruction_count")),range(field(p,"instruction_count")));
            }
          }
          mapping.map(node.function.getArgument(idx),s.binding(a,p,"internal",s.internal++,node.name+".bias"));
        } else if (!a.external() || movable) {
          if (!prepared.count({ni, idx})) {
            if (!a.external()) {
              if (!node.stagedInputs[idx]) {
                const bool projectionInput = idx == 0 && node.projectionPageFamily >= 0 &&
                    node.parallel < 0 && node.projectionSolvePeer < 0 && !node.projectionConvReady &&
                    text(p, "kind") == "fp16_pair_planar" && !field(p, "bank_tile_rows") &&
                    llvm::none_of(slices(p), [&](I slice) { return pagedSlices.count(slice); });
                if (projectionInput && stagedProjectionInput && stagedProjectionInput->page + 1 == ni &&
                    planner.nodes[ni - 1].projectionPageFamily == node.projectionPageFamily &&
                    stagedProjectionInput->home == p) {
                  // Sibling pages are constructed from the same immutable SSA
                  // input view. Keep its first layout conversion while the
                  // staging queues remain untouched by any writer.
                  const auto side = text(p, "hemisphere");
                  const auto planes = slices(p);
                  reusedProjectionInput = true;
                  for (auto *op = stagedProjectionInput->watermark->getNextNode(); op; op = op->getNextNode()) {
                    if (auto mem = llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
                      if (mem.getOpcode() == "read" || integer(op, "bank") != field(p, "bank") ||
                          !contains(planes, mem.getSlice()) ||
                          (side != "both" && side != (mem.getHemisphere() ? "west" : "east")))
                        continue;
                    } else if (!llvm::isa<fc::schedule::MemWriteRead2DOp, fc::schedule::MemWriteOp>(op)) {
                      continue;
                    }
                    reusedProjectionInput = false;
                    break;
                  }
                }
                const auto flashRole=p.get("dense_attention_role")?text(p,"dense_attention_role"):std::string{};
                const bool flashInput=(flashRole=="flash_key" || flashRole=="flash_value") &&
                    llvm::none_of(slices(p),[&](I slice){return pagedSlices.count(slice);});
                bool reusedFlashInput=false;
                const auto savedKv=flashKvPreparation.find({ni,idx});
                const auto reusable=[&](const StagedVectorInput &resident) {
                  if(resident.home!=p || resident.value.shape!=a.shape || resident.value.dtype!=a.dtype ||
                      resident.value.refs.size()!=a.refs.size())return false;
                  bool same=true;
                  for(size_t j=0;same && j<a.refs.size();++j) {
                    const auto x=a.refs[j],y=resident.value.refs[j];
                    same=x.node==y.node && x.output==y.output && x.index==y.index;
                  }
                  if(!same)return false;
                  // Validate emitted writers too. Equal SSA views alone do
                  // not prove the prepared K/V tiles remain in SRAM.
                  for(auto *writer=resident.watermark->getNextNode();writer;writer=writer->getNextNode()) {
                    if(auto mem=llvm::dyn_cast<fc::schedule::MemTransferOp>(writer)) {
                      const auto side=mem.getHemisphere()?"west":"east";
                      if(mem.getOpcode().starts_with("write") && integer(writer,"bank")==field(p,"bank") &&
                          contains(slices(p),mem.getSlice()) &&
                          (text(p,"hemisphere")=="both" || text(p,"hemisphere")==side))same=false;
                    } else if(llvm::isa<fc::schedule::MemWriteRead2DOp,fc::schedule::MemWriteOp>(writer))same=false;
                  }
                  return same;
                };
                if(flashInput)for(const auto &resident:stagedFlashInputs) {
                  if(savedKv!=flashKvPreparation.end() &&
                      (savedKv->second!=resident.lastConsumer || resident.operand!=idx))continue;
                  if(reusable(resident)){reusedFlashInput=true;break;}
                }
                // A head crossing a word boundary is gathered for the
                // reduction. The scale kernel can use the identical rows
                // in the same epoch if the intervening factor left both
                // planes untouched. Never retain a dynamic weight port.
                const bool splitHead=planner.columnQK && idx==0 && activeActivationPage>=0 &&
                    node.activationWindow==activeActivationPage && node.parallel<0 &&
                    !node.deviceTaskDrain && text(p,"kind")=="fp16_pair_planar" &&
                    text(p,"hemisphere")=="both" && a.dtype=="bf16" &&
                    a.refs.producers().size()==2 && !field(p,"bank_tile_rows") &&
                    !p.get("planar_read") && !p.get("address_binding") &&
                    llvm::none_of(slices(p),[&](I slice){return pagedSlices.count(slice);});
                const bool reuseHead=splitHead && stagedHead && stagedHead->lastConsumer+2==ni &&
                    planner.nodes[ni-2].activationWindow==activeActivationPage &&
                    planner.nodes[ni-1].activationWindow==activeActivationPage &&
                    node.inputs.size()==3 && planner.nodes[ni-2].inputs.size()==1 &&
                    reusable(*stagedHead);
                if(savedKv!=flashKvPreparation.end() && savedKv->second>=0 && !reusedFlashInput)
                  throw GraphSramAllocationFailure("saved Flash K/V tile lost its resident port at "+node.name+
                      " input "+std::to_string(idx)+"; return to Kernel planning");
                if ((!projectionInput || !reusedProjectionInput) && !reusedFlashInput && !reuseHead) {
                  // One inward read feeds the local tap and the peer. Free
                  // both SR directions for the next page as soon as possible.
                  // move() still proves format, full words and disjoint ports.
                  llvm::SaveAndRestore<bool> restoreMulticast(s.consumerMulticast);
#ifdef FTLPU_EXPERIMENTAL_PAGE_HOLD
                  if (splitHead && node.inputs.size()==1 && !multicast &&
                      weightPingPong && graphScheduleEnabled && graphScheduleBoundary.empty() &&
                      s.target.streams().streams_per_direction==32 &&
                      !s.deferTransportDrains && !s.pendingTransportDrain &&
                      s.concurrentTransportStreams.empty()) {
                    const auto paging=planner.policies.getAs<mlir::StringAttr>("ftlpu.projection_paging");
                    s.consumerMulticast |= paging && paging.getValue()=="bandwidth";
                  }
#endif
                  materialize(a, p, projectionInput && node.parallel < 0 &&
                      node.projectionSolvePeer < 0 && !node.projectionConvReady &&
                      node.function->hasAttr("ftlpu.imem_drain_after"),{ni,idx});
                }
                if(splitHead && node.inputs.size()==1)
                  stagedHead=StagedVectorInput{a,p,&s.function.front().back(),ni,idx};
                if(flashInput && (!reusedFlashInput || savedKv!=flashKvPreparation.end()))
                  stagedFlashInputs.push_back({a,p,&s.function.front().back(),ni,idx});
                if (projectionInput)
                  stagedProjectionInput = StagedProjectionInput{ni, p, &s.function.front().back()};
              }
            }
            else if (!node.stagedInputs[idx]) {
              auto prior = nodeInput(ni,idx);
              bool reuse=false;
              const bool residentInput=idx==0 && node.residentProjectionInput;
              if(residentInput)if(auto it=residentProjectionBindings.find(node.projectionPageFamily);
                  it!=residentProjectionBindings.end() && it->second.binding==prior.index && it->second.home==p) {
                reuse=true;
                for(auto *writer=it->second.watermark->getNextNode();writer;writer=writer->getNextNode()) {
                  if(auto mem=llvm::dyn_cast<fc::schedule::MemTransferOp>(writer)) {
                    const auto side=mem.getHemisphere()?"west":"east";
                    if(mem.getOpcode().starts_with("write") && integer(writer,"bank")==field(p,"bank") &&
                        contains(slices(p),mem.getSlice()) &&
                        (text(p,"hemisphere")=="both" || text(p,"hemisphere")==side))reuse=false;
                  } else if(llvm::isa<fc::schedule::MemWriteRead2DOp,fc::schedule::MemWriteOp>(writer))reuse=false;
                }
                reusedProjectionInput=reuse;
              }
              const bool normWeight=nativeRmsNorm && text(p,"kind")=="fp16_vxm_gamma_broadcast";
              if(normWeight && residentNormWeight && residentNormWeight->binding==prior.index
                  && residentNormWeight->home==p) {
                reuse=true;
                for(auto *op=residentNormWeight->watermark->getNextNode();op;op=op->getNextNode())
                  if(auto mem=llvm::dyn_cast<fc::schedule::MemTransferOp>(op)) {
                    const auto side=mem.getHemisphere()?"west":"east";
                    if(mem.getOpcode().starts_with("write") && integer(op,"bank")==field(p,"bank")
                        && contains(slices(p),mem.getSlice())
                        && (text(p,"hemisphere")=="both" || text(p,"hemisphere")==side))reuse=false;
                  }
              }
              if (prior.p != p && !reuse)
                move(prior.p, p, a.shape, a.shape, range(a.size()),
                     range(a.size()));
              if(residentInput)
                residentProjectionBindings[node.projectionPageFamily]=ResidentNormWeight{prior.index,p,&s.function.front().back()};
              if(normWeight) {
                residentNormWeight=ResidentNormWeight{prior.index,p,&s.function.front().back()};
                reusedNormWeight=reuse;
              }
            }
          }
          mapping.map(node.function.getArgument(idx),
                      s.binding(a, p, "internal", s.internal++,
                                node.name + ".operand"));
        } else {
          auto prior = nodeInput(ni,idx);
          // This legacy relocation changes only row and bank. A different
          // slice or fabric also changes the SR flight time and MEM queues,
          // so such a home must reach the native task before emission (or be
          // materialized explicitly). Never silently leave reads at a stale
          // address after a configurable allocator moves immutable storage.
          if(!p.getAs<mlir::BoolAttr>("paged_weight")
              && !prior.p.getAs<mlir::BoolAttr>("paged_weight")
              && (slices(p)!=slices(prior.p)
                  || text(p,"hemisphere")!=text(prior.p,"hemisphere")))
            throw std::runtime_error("immutable input requires pre-schedule placement: "
                +node.name+" operand "+std::to_string(idx)+" layout "+text(p,"kind")
                +" changes MEM slices or hemisphere; row/bank-only relocation is invalid");
          relocated[idx] = {p, prior};
          mapping.map(node.function.getArgument(idx), prior.binding);
        }
      }
      bool residentAttention = false;
      node.function.walk([&](fc::schedule::TimelineOp timeline) {
        residentAttention |= timeline.getName() == "qkv";
      });
      for (auto &kv : relocated)
        if (auto pingpong = kv.second.first.getAs<mlir::BoolAttr>("page_bank_ping_pong");
            pingpong && pingpong.getValue()) residentAttention = false;
      I pageRows = 0, physicalIngress = 0;
      for (auto &kv : relocated) {
        auto p=kv.second.second.p;
        if(p.get("page_last_consumer_node") && field(p,"page_consumer_node")!=ni)continue;
        pageRows = std::max(pageRows, field(kv.second.second.p,"page_rows"));
        if (residentAttention && field(kv.second.second.p,"page_rows")) {
          const I sideBytes = (node.inputs[kv.first].size()*node.inputs[kv.first].bytes()+1)/2;
          const I bandwidth = s.target.streams().c2c_streams_per_direction *
              s.target.streams().c2c_bytes_per_stream_per_cycle;
          physicalIngress += (sideBytes+bandwidth-1)/bandwidth+64;
        }
      }
      pageRows = std::max(pageRows,physicalIngress);
      I ingressBegin = s.cursor;
      // FFN page readiness is a hardware event. Its ingress window describes
      // resource availability, not a transfer-duration delay on every ICU.
      // The consumer waits on real page commits. Ping-pong must not also
      // insert an estimated page-sized NOP window after the previous kernel.
      if (pageRows && !node.ffn && !weightPingPong) s.cursor += pageRows+32;
      const bool continueK=node.residentWaveHead>=0 && ni>node.residentWaveHead;
      if (pageRows && weightPingPong && !continueK) {
        s.cursor+=fc::target::GraphWeightPaging::pageIngress(s.target)
            -fc::target::GraphWeightPaging::graph_launch_cycles;
      }
      // The native emitter's end already includes SR drain. Consecutive
      // norm tiles with no new ingress can start there, without the generic
      // linker gap (96) and launch allowance (64).
      const bool tightNorm=nativeRmsNorm && reusedNormWeight && normSafeStart>=0
          && s.cursor==normNextCursor && !pageRows;
      // These serial kernels publish their terminal MEM writes and native
      // drain timeline. Anchor the earliest native event at the preceding
      // drained cursor, rather than adding both generic launch allowances.
      const bool tightSerial=node.function->hasAttr("ftlpu.tight_serial_schedule") &&
          node.parallel<0 && node.projectionSolvePeer<0 && !pageRows;
      I nativeOrigin=std::numeric_limits<I>::max();
      if(tightSerial)for(auto &op:node.function.front()) {
        if(op.hasAttr("cycle"))nativeOrigin=std::min(nativeOrigin,integer(&op,"cycle"));
        if(op.hasAttr("start") && op.hasAttr("end"))nativeOrigin=std::min(nativeOrigin,integer(&op,"start"));
      }
      if(nativeOrigin==std::numeric_limits<I>::max())nativeOrigin=0;
      // A standalone command may enter the VXM controller during the
      // preceding write guard. Keep every MEM event beyond the old
      // boundary, and retain the complete frame and ICU refill interval.
      const auto frames=node.function.getOps<fc::schedule::NativeVxmFramesOp>();
      const bool serialFrame=tightSerial && !tightNorm && weightPingPong &&
          relocated.empty() && !residentAttention &&
          (node.pairedColumnReader>=0 || node.residentComputeRegion) && graphRegion && graphRegion->node==ni &&
          node.activationWindow<0 && activeActivationPage<0 &&
          !node.projectionConvReady && !node.projectionVectorMember &&
          !node.deviceTaskDrain && !node.opensActivationWindow &&
          !node.function->hasAttr("ftlpu.imem_drain_after") &&
          !node.function->hasAttr("ftlpu.reduction_tile_drain") &&
          llvm::hasSingleElement(frames) &&
          llvm::all_of(node.function.front(),[](mlir::Operation &op) {
            if(llvm::isa<fc::schedule::BindingOp,mlir::func::ReturnOp>(op))
              return !op.hasAttr("cycle") && !op.hasAttr("start");
            return llvm::isa<fc::schedule::NativeVxmFramesOp,fc::schedule::MemTransferOp>(op) &&
                op.hasAttr("cycle") && !op.hasAttr("delay3") &&
                !op.hasAttr("runtime_prefetch") && !op.hasAttr("start");
          });
      auto onlyBindings=[](mlir::Operation *last) {
        if(!last)return false;
        for(auto *op=last->getNextNode();op;op=op->getNextNode())
          if(!llvm::isa<fc::schedule::BindingOp>(op) ||
             op->hasAttr("cycle") || op->hasAttr("start"))return false;
        return true;
      };
      std::set<mlir::Operation *> tappedQuarters;
      std::set<mlir::Operation *> stagedCopies;
      I commandLead=0, localFrameEnd=-1;
      if(serialFrame) {
        auto *frame=(*frames.begin()).getOperation();
        const I launch=integer(frame,"cycle"), period=integer(frame,"frame_interval");
        if(integer(frame,"frames")==1 && period>0) {
          localFrameEnd=launch+period;
          if(launch>nativeOrigin && graphRegion->tapEnd>=0) {
            if(tapRowQuarters(ni,nativeOrigin,launch,tappedQuarters))
              commandLead=launch-nativeOrigin;
            else
              commandLead=stageAfterTap(ni,nativeOrigin,launch,stagedCopies);
          }
          if(ni>0 && serialFrameNode==ni-1 && serialFrameCursor==s.cursor &&
             serialFrameReady<s.cursor && launch==nativeOrigin &&
             onlyBindings(graphRegion->before)) {
            I firstMem=localFrameEnd;
            for(auto op:node.function.getOps<fc::schedule::MemTransferOp>())
              firstMem=std::min(firstMem,integer(op,"cycle"));
            const auto &topology=s.target.streams();
            const I flight=2*topology.system_register_columns+topology.mem_boundary_register_columns;
            const I extra=std::max<I>(0,flight+1-fc::target::NativeProjectionTiming::graphIssueGuard);
            if(firstMem>launch+extra && firstMem<localFrameEnd)
              commandLead=std::min(firstMem-launch-extra,s.cursor-serialFrameReady);
          }
        }
      }
      serialFrameNode=-1;
      I start = node.parallel >= 0 ? parallelStart : tightNorm?normSafeStart:
          tightSerial?s.cursor-nativeOrigin-commandLead:s.cursor+fc::target::GraphWeightPaging::graph_launch_cycles, end = start;
      if(continueK) {
        if(!pageRows || residentKStart<0 || !weightIngressWindows.count(node.residentWaveHead))
          throw std::runtime_error("resident K reduction has no common ingress or WS edge");
        end=start=residentKStart;
        residentKStart=-1;
      }
      if(node.takesResidentWeightHandoff) {
        if(!pageRows || residentWeightStop.first<0)
          throw std::runtime_error("missing resident WS page handoff");
        std::tie(ingressBegin,start)=residentWeightStop;
        end=start;
        residentWeightStop={-1,-1};
      }
      if(node.residentStripeFirst==ni)residentStripeStart=start;
      else if(node.residentStripeFirst>=0)end=start=residentStripeStart;
      if(node.projectionSolvePeer>=0) {
        if(node.projectionSolvePeer>ni) {
          projectionSolveStart=start;projectionSolveEnd=start;
        } else {
          start=projectionSolveStart;
          // Refill pauses every compute queue. Only the prefix before the
          // first legal solve refill can overlap a continuous projection.
          // Align that boundary with the projection's actual drained end.
          for(auto marker:node.function.getOps<fc::schedule::TimelineOp>())
            if(marker.getName().contains("imem.drain."))
              start=std::max(start,projectionSolveEnd-integer(marker,"end"));
          end=start;
        }
      }
      I nativeFirst = std::numeric_limits<I>::max(), nativeLast = 0;
      const bool overlapConv=node.projectionConvReady && !node.projectionVectorMember;
      if(overlapConv && node.projectionConvGroup==ni)
        s.emit("timeline",J{{"name","imem.drain.before."+node.name},{"start",s.cursor-1},{"end",s.cursor}});
      // This conservative graph schedule finishes the preceding operator
      // (including its SR drain) before admitting the next page. The page
      // rendezvous blocks every subsequent FU queue if DDR is late. Advertise
      // this exclusive ingress window, rather than borrowing an SR until its
      // final use in the entire layer, which can be millions of cycles later.
      // Synchronize all disjoint, simultaneously resident K pages at
      // the first drained ingress. Never place a stop inside live ACC work.
      weightIngressWindows[ni] = continueK ? weightIngressWindows.at(node.residentWaveHead)
                                          : std::make_pair(ingressBegin,start);
      for (auto &kv : relocated)
        if (field(kv.second.second.p, "page_rows")) {
          I windowBegin = ingressBegin, windowEnd = start;
          const I head = integer(node.function, "ftlpu.weight_rendezvous_head", ni);
          const auto placement = kv.second.second.p;
          if(placement.get("page_last_consumer_node") && field(placement,"page_consumer_node")!=ni)
            continue;
          if(continueK)std::tie(windowBegin,windowEnd)=weightIngressWindows.at(node.residentWaveHead);
          if (!continueK && !node.takesResidentWeightHandoff && weightPingPong && head >= 0 && head < ni && weightIngressWindows.count(head)
              && field(placement, "page_release_before_node", ni + 1) <= head) {
            const auto& first = planner.nodes.at(head);
            const bool separateBank = llvm::any_of(first.in, [&](auto other) {
              return text(other, "kind") == "w8a16_mxm_weight_striped"
                  && field(other, "bank") != field(placement, "bank");
            });
            if (separateBank) {
              windowBegin = weightIngressWindows.at(head).first;
              windowEnd = weightIngressWindows.at(head).second;
            }
          }
          s.emit("timeline",
                 J{{"name", "c2c.window.binding:" +
                                std::to_string(kv.second.second.index) +
                                ".page:0"},
                   {"start", windowBegin},
                   {"end", windowEnd}});
        }
      auto *vectorPreparationEnd=&s.function.front().back();
      if(graphRegion) {
        graphRegion->preparationEnd=vectorPreparationEnd;
        if(pageRows && graphRegion->barrier.empty())graphRegion->barrier="page_ready";
      }
      for (auto &op : node.function.front()) {
        if (llvm::isa<mlir::func::ReturnOp>(op))
          continue;
        if(tappedQuarters.count(&op))continue;
        if(overlapConv && llvm::isa<fc::schedule::TimelineOp>(op) &&
            op.getAttrOfType<mlir::StringAttr>("name").getValue().contains("imem.drain."))
          continue;
        if (auto bind = llvm::dyn_cast<fc::schedule::BindingOp>(op)) {
          if (bind.getAccess() == "input") {
            auto value = mapping.lookup(node.function.getArgument(bind.getIndex()));
            if (auto destination = value.getDefiningOp<fc::schedule::BindingOp>())
              for (auto name : {"role", "initializer_config"})
                if (auto attr = bind->getAttr(name)) destination->setAttr(name, attr);
            // Scalar constants may have been staged through an internal binding.
            // Packing metadata belongs on the external byte upload as well.
            const auto &operand = node.inputs.at(bind.getIndex());
            if (operand.external())
              for (auto &entry : statics) {
                auto &constant = inputs.at(entry.second.index);
                if (constant.constant != operand.constant || constant.shape != operand.shape ||
                    constant.data != operand.data) continue;
                auto destination = entry.second.binding.getDefiningOp<fc::schedule::BindingOp>();
                for (auto name : {"role", "initializer_config"})
                  if (auto attr = bind->getAttr(name)) destination->setAttr(name, attr);
              }
            mapping.map(
                bind.getResult(),
                mapping.lookup(node.function.getArgument(bind.getIndex())));
            continue;
          }
          // This result's only SSA use was the return of the inlined
          // subprogram. Its actual consumers issue native MEM reads from
          // the two planned banks; no runtime binding owns the result.
          if (bind.getAccess()=="output" && (text(bind.getPlacement(),"kind")=="fp32_hemisphere_pair_planar" ||
              text(bind.getPlacement(),"kind")=="fp16_hemisphere_pair_planar") &&
              field(bind.getPlacement(),"bank_tile_rows") &&
              llvm::all_of(bind.getResult().getUsers(),[](auto *user){return llvm::isa<mlir::func::ReturnOp>(user);}))
            continue;
        }
        auto *copy = s.b.clone(op, mapping);
        if(commandLead>0 && stagedCopies.count(&op))
          s.set(copy,"packed_stream",integer(&op,"packed_stream")-20+16);
        copy->removeAttr("scale_binding");
        copy->removeAttr("address_binding");
        copy->removeAttr("address_binding_access");
        copy->removeAttr("ftlpu.schedule_stage");
        bool nativePage = false;
        if (auto index = op.getAttrOfType<mlir::IntegerAttr>("address_binding")) {
          auto it = relocated.find(index.getInt());
          if (it != relocated.end() && it->second.first.getAs<mlir::BoolAttr>("paged_weight")) {
            s.set(copy,"address_binding",it->second.second.index);
            s.set(copy,"weight_page",integer(&op,"weight_page",0));
            copy->setAttr("runtime_prefetch",s.b.getBoolAttr(true));
            if (residentAttention)
              s.set(copy,"weight_ready_cycle",start);
            nativePage = true;
          }
        }
        if (auto bind = llvm::dyn_cast<fc::schedule::BindingOp>(copy)) {
          copy->setAttr("access", s.b.getStringAttr("internal"));
          s.set(copy, "index", s.internal++);
        }
        if (auto mem = llvm::dyn_cast<fc::schedule::MemTransferOp>(copy))
          if (mem.getOpcode() == "read" && !nativePage && !copy->hasAttr("graph_scale_home"))
            for (auto &kv : relocated) {
              auto old = kv.second.first;
              auto now = kv.second.second;
              if (old.getAs<mlir::BoolAttr>("paged_weight")) continue;
              const I begin = field(old,"base_row"), finish = begin+field(old,"instruction_count");
              if (mem.getAddress() < begin || mem.getAddress() >= finish) continue;
              auto h = mem.getHemisphere() ? "west" : "east";
              if ((text(old, "hemisphere") != h &&
                   text(old, "hemisphere") != "both") ||
                  !contains(slices(old), mem.getSlice()) ||
                  integer(copy, "bank") != field(old, "bank"))
                continue;
              s.set(copy, "bank", field(now.p, "bank"));
              s.set(copy, "address",
                    mem.getAddress() + field(now.p, "base_row") -
                        field(old, "base_row"));
              if (now.p.getAs<mlir::BoolAttr>("paged_weight")) {
                s.set(copy, "address_binding", now.index);
                s.set(copy, "weight_page", 0);
                copy->setAttr("runtime_prefetch", s.b.getBoolAttr(true));
              }
            }
        if (copy->hasAttr("cycle")) {
          s.set(copy, "cycle", integer(copy, "cycle") + start);
          I span = 0;
          for (auto axis : {std::pair{"repeat_count", "repeat_interval"},
                            std::pair{"wave_count", "wave_interval"},
                            std::pair{"group_count", "group_interval"}})
            span += (integer(copy, axis.first, 1) - 1) *
                    integer(copy, axis.second, 1);
          // A native WS result has a complete MEM write domain. Its span
          // already counts the M rows; only the superlane skew is left.
          auto transfer=llvm::dyn_cast<fc::schedule::MemTransferOp>(copy);
          const bool nativeDrain=tightSerial && transfer && transfer.getOpcode()=="write" &&
              !node.function.getOps<fc::schedule::NativeW8TileOp>().empty();
          end = std::max<I>(end,integer(copy,"cycle")+span+
              (nativeDrain?s.target.throughput().tile_rows:fc::target::NativeProjectionTiming::graphIssueGuard));
          nativeFirst = std::min(nativeFirst, integer(copy, "cycle"));
          nativeLast = std::max(nativeLast, integer(copy, "cycle") + span + 1);
        }
        if (copy->hasAttr("start") && copy->hasAttr("end")) {
          s.set(copy, "start", integer(copy, "start") + start);
          s.set(copy, "end", integer(copy, "end") + start);
          end = std::max(end, integer(copy, "end"));
          if (auto n = copy->getAttrOfType<mlir::StringAttr>("name")) {
            auto name = n.getValue();
            if(name=="resident_ws.next_k")
              residentKStart=integer(copy,"end");
            if(name=="resident_ws.page_stop")
              residentWeightStop={integer(copy,"start"),integer(copy,"end")};
            constexpr llvm::StringLiteral prefix("c2c.window.binding:");
            if (name.starts_with(prefix)) {
              auto suffix = name.drop_front(prefix.size());
              auto parts = suffix.split(".page:");
              int64_t localBinding = -1;
              if (parts.first.getAsInteger(10, localBinding)
                  || parts.second.empty() || !relocated.count(localBinding))
                throw std::runtime_error("cannot relocate native C2C window binding");
              copy->setAttr("name", s.b.getStringAttr(prefix.str()
                  + std::to_string(relocated.at(localBinding).second.index)
                  + ".page:" + parts.second.str()));
            } else if (name == "common_barrier.drain_cost") {
              // Protocol timelines retain their reserved names after linking.
            } else {
              copy->setAttr("name", s.b.getStringAttr(node.name + "." + name));
            }
          }
        }
        if(copy->hasAttr("result_cycle"))
          s.set(copy,"result_cycle",integer(copy,"result_cycle")+start);
        if (copy->hasAttr("ready_cycle"))
          s.set(copy, "ready_cycle", integer(copy, "ready_cycle") + start);
      }
      if(graphRegion)graphRegion->nativeEnd=&s.function.front().back();
      if(pageRows && !continueK && nativeFirst>=start && !overlapConv)
        if(const I shift=placePanelsInReduction(ni,ingressBegin,start,end)) {
          ingressBegin-=shift;
          start-=shift;
          end-=shift;
          nativeFirst-=shift;
          nativeLast-=shift;
          s.cursor-=shift;
          weightIngressWindows[ni]={ingressBegin,start};
        }
      llvm::json::Array layouts;
      for (auto p : node.out)
        layouts.push_back(J{{"kind", text(p, "kind")},{"bank_tile_rows",field(p,"bank_tile_rows")},
                            {"hemisphere", text(p, "hemisphere")},
                            {"slices", s.array(slices(p))},
                            {"bank", field(p, "bank")},
                            {"base_row", field(p, "base_row")},
                            {"rows", field(p, "instruction_count")}});
      llvm::json::Array pageWorkspaces;
      llvm::json::Array temporaryWorkspaces;
      llvm::json::Array retainedLayouts;
      for (I oi=0; oi<I(node.outputs.size()); ++oi)
        if (auto retained = retainedOutputHomes.find({ni,oi}); retained != retainedOutputHomes.end()) {
          const auto p = retained->second;
          retainedLayouts.push_back(J{{"output",oi},{"kind",text(p,"kind")},
              {"hemisphere",text(p,"hemisphere")},{"slices",s.array(slices(p))},
              {"bank",field(p,"bank")},{"base_row",field(p,"base_row")},
              {"rows",field(p,"instruction_count")}});
        }
      for (auto p : node.workspaces)
        if (auto paged = p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue())
          pageWorkspaces.push_back(J{{"hemisphere",text(p,"hemisphere")},
              {"slices",s.array(slices(p))},{"bank",field(p,"bank")},
              {"base_row",field(p,"base_row")},{"rows",field(p,"instruction_count")}});
        else if (text(p,"kind") == "bf16_swiglu_temp_byte")
          temporaryWorkspaces.push_back(J{{"hemisphere",text(p,"hemisphere")},
              {"slices",s.array(slices(p))},{"bank",field(p,"bank")},
              {"base_row",field(p,"base_row")},{"rows",field(p,"instruction_count")}});
      J nodeRange{{"node", ni},
                             {"access_plans", std::move(node.accessPlans)},
                             {"native_projections", std::move(node.nativeProjectionReport)},
                             {"name", node.name},
                             {"attention_core_schedule",node.function->hasAttr("ftlpu.attention_core_schedule")
                                 ? node.function->getAttrOfType<mlir::StringAttr>("ftlpu.attention_core_schedule").getValue().str() : ""},
                             {"projection_solve_peer",node.projectionSolvePeer},
                             {"projection_conv_group",node.projectionConvGroup},
                             {"projection_conv_enabled",node.projectionConvReady},
                             {"projection_vector_group",node.projectionVectorMember?node.projectionConvGroup:-1},
                             {"projection_vector_enabled",node.projectionVectorMember && node.projectionConvReady},
                             {"norm_weight_reused",reusedNormWeight},
                             {"projection_input_reused",reusedProjectionInput},
                             {"norm_tight_start",tightNorm},
                             {"tight_serial_schedule",tightSerial},
                             {"native_ffn",node.ffn},
                             {"stateful_mixer",node.recurrent},
                             {"native_chunkwise_state",node.nativeChunkwiseState},
                             {"state_output_index",node.nativeChunkwiseState?1:-1},
                             {"state_head_index",node.stateHeadIndex},
                             {"state_output_shape",node.nativeChunkwiseState?s.array(node.outputs[1].shape):llvm::json::Array{}},
                             {"state_dtype",node.nativeChunkwiseState?node.outputs[1].dtype:""},
                             {"weight_page_workspaces",std::move(pageWorkspaces)},
                             {"temporary_workspaces",std::move(temporaryWorkspaces)},
                             {"retained_output_layouts",std::move(retainedLayouts)},
                             {"nominal_start", nativeFirst},
                             {"nominal_end", nativeLast},
                             {"direct_output_layouts", std::move(layouts)}};
      // Plan clocks are anchored at the page launch. The first physical
      // scale read can shift when relocation changes its SR distance.
      if (node.projectionPageFamily >= 0 && node.inputs.size() == 2 &&
          node.inputs[1].dtype == "f8E4M3FN" &&
          !node.function.getOps<fc::schedule::NativeW8TileOp>().empty())
        nodeRange["schedule_origin"] = start;
      nodeRanges.push_back(std::move(nodeRange));
      verifyProjectionVectorEmission(ni,vectorWatermark,vectorPreparationEnd);
      // A serial FP8 WS page publishes its drained end, including the
      // result writeback. Keep the cut there and reserve the full ingress
      // window on the next page. A projection boundary can have additional
      // work (e.g. a retained output or RoPE), so only join siblings.
      const bool consecutiveFp8Pages = node.bandwidthPlannedPage && weightPingPong && pageRows && node.parallel < 0 &&
          node.projectionSolvePeer < 0 && !node.projectionConvReady &&
          node.projectionPageFamily >= 0 && ni + 1 < I(planner.nodes.size()) &&
          planner.nodes[ni + 1].projectionPageFamily == node.projectionPageFamily &&
          node.inputs.size() == 2 && node.inputs[1].dtype == "f8E4M3FN" &&
          node.inputs[0].dtype == "bf16" && node.inputs[0].shape[0] == s.target.throughput().mxm_rows &&
          node.function->hasAttr("ftlpu.imem_drain_after") &&
          llvm::any_of(node.function.getOps<fc::schedule::TimelineOp>(), [](auto timeline) {
            return timeline.getName() == "linear_projection";
          });
      if(node.projectionSolvePeer>=0) {
        projectionSolveEnd=std::max(projectionSolveEnd,end);
        s.cursor=projectionSolveEnd+96;
      } else if (node.parallel >= 0) {
        parallelEnd = std::max(parallelEnd, end);
        parallelNodes.push_back(ni);
        s.cursor = parallelEnd + 96;
      } else {
        // Native WS reduction timelines cover both the ACC tail and final
        // writes. The linker also accounts for every relocated MEM write span
        // and skew in end. Avoid a second generic drain on these pages;
        // the next page still gets its full runtime-validated ingress guard.
        const auto tiles=node.function.getOps<fc::schedule::NativeW8TileOp>();
        // A short final N band can use a single striped weight group.
        // Its paging attributes live on the relocated home, not necessarily
        // the original operand. Use the same binding that drives pageRows.
        const auto weightHome=relocated.find(1);
        const bool relocatedPage=weightHome!=relocated.end() &&
            field(weightHome->second.second.p,"page_rows")>0 &&
            text(weightHome->second.second.p,"kind")=="w8a16_mxm_weight_striped";
        const bool nativePageDrain=weightPingPong && pageRows && node.in.size()>1 &&
            (relocatedPage || node.in[1].get("paired_w8_stripes") || node.in[1].get("paged_weight")) &&
            !tiles.empty() && s.target.throughput().tile_rows<=32 &&
            !node.function.getOps<fc::schedule::TimelineOp>().empty() &&
            llvm::all_of(node.function.front(),[](mlir::Operation &op) {
              return !op.hasAttr("cycle") || llvm::isa<fc::schedule::NativeW8TileOp,
                  fc::schedule::MemTransferOp>(op);
            });
        s.cursor = end + ((tightSerial || consecutiveFp8Pages || nativePageDrain)
            ? 0 : fc::target::GraphWeightPaging::graph_drain_cycles);
      }
      if(node.projectionConvReady) {
        if(node.projectionConvGroup==ni) {
          // The concurrent conv groups use their existing bilateral scheduler.
          // Hand it the same launch cycle, then advance between conv groups
          // on their own cursor while the continuous projection issues.
          projectionConvEnd=end;
          // Vector operands may need new MEM/SXM transfers. They can start
          // only after the projection's first native issue, which is the
          // compiler-generated paging consumer rendezvous. Launching their
          // preparation at the kernel's earlier base would occupy its drain.
          s.cursor=node.projectionVectorMember?nativeFirst:start-64;
        } else if(ni+1==I(planner.nodes.size()) ||
                  planner.nodes[ni+1].projectionConvGroup!=node.projectionConvGroup) {
          s.cursor=std::max(s.cursor,projectionConvEnd+96);
          if(overlapConv)
            s.emit("timeline",J{{"name","imem.drain.after."+node.name},{"start",s.cursor-1},{"end",s.cursor}});
        }
      }
      if(node.pairedColumnReader>=0 && node.replicateColumns &&
         !deferredPeerColumns.count(ni) && !localPageExports.count(ni)) {
        const auto output=node.out.at(0);
        const I rows=node.outputs.at(0).shape[0];
        if(text(output,"hemisphere")!="both" || field(output,"instruction_count")!=2*rows ||
           output.get("planar_read") || output.get("storage_offset"))
          throw GraphSramAllocationFailure("paired VXM peer write needs two planar columns at "+node.name);
        // A terminal paired sum has no internal reader. Honour the physical
        // export selected above: only copy columns missing on a side that
        // actually reads this value. Retained, gathered or mixed outputs
        // still require the complete mirrored representation.
        auto terminalExportSide = [&]() -> I {
          const Key key{ni,0};
          const bool finalSum=node.projectionPageSum && node.outputs.size()==1 &&
              node.outputs.front().dtype=="f32";
          const bool finalRound=pairedSumRounds.count(ni);
          if((!finalSum && !finalRound) || consumersByValue.count(key) ||
             retainedOutputHomes.count(key) || externalOutputs.size()!=finals.size())
            return -1;
          I side=-1;
          auto requireSide=[&](mlir::DictionaryAttr placement) {
            const auto hemisphere=text(placement,"hemisphere");
            if(hemisphere!="east" && hemisphere!="west")return false;
            const I next=hemisphere=="west";
            if(side>=0 && side!=next)return false;
            side=next;
            return true;
          };
          for (I index:externalOutputs) {
            if(!llvm::is_contained(finals[index].refs.producers(),key))continue;
            const auto& home=outputHomes.at(index);
            if(home.gather || !home.placement)return -1;
            if(auto pieces=home.placement.getAs<mlir::ArrayAttr>("output_pieces")) {
              if(pieces.empty())return -1;
              for(auto attr:pieces)
                if(!requireSide(llvm::cast<mlir::DictionaryAttr>(attr)))return -1;
            } else if(!requireSide(home.placement))return -1;
          }
          return side;
        };
        // A sole FIFO reader may consume the complete pair from a
        // single side. Derive ownership from its bound word walk, never
        // from a preferred placement or a logical column number.
        auto fifoSide = [&]() -> I {
          const Key key{ni,0};
          const I word=s.target.memory().bytes_per_word;
          if(ni+1>=I(planner.nodes.size()) || node.outputs.size()!=1 ||
             node.outputs[0].dtype!="bf16" || node.outputs[0].shape!=V{rows,2*word} ||
             2*rows!=word || node.parallel>=0 || node.materializedView ||
             node.deviceTaskDrain || node.activationWindow>=0 ||
             publicTileSources.count(key) || retainedOutputHomes.count(key) ||
             !last.count(key) || last.at(key)!=ni+1 ||
             !consumersByValue.count(key) || consumersByValue.at(key)!=V{ni+1} ||
             !tileReaders.count(key) || tileReaders.at(key).size()!=1 ||
             tileReaders.at(key).front()!=Key{ni+1,0} ||
             text(output,"kind")!="fp16_pair_planar" || cache.at(key)!=output ||
             field(output,"bank_tile_rows") || field(output,"address_stride",1)!=1 ||
             output.get("storage_shape") || output.get("native_read_home"))return -1;
          const auto &next=planner.nodes[ni+1];
          if(!next.gatheredFifo || !next.in.empty() || next.inputs.size()!=1 ||
             next.materializedView || next.deviceTaskDrain || next.parallel>=0 ||
             next.activationWindow>=0 || next.drainedFifoTile ||
             !savedFifoReadSides.count(ni+1) || savedFifoReadSides.at(ni+1)!=next.fifoCaptureSide ||
             (next.fifoCaptureSide!=0 && next.fifoCaptureSide!=1))return -1;
          const auto &value=next.inputs.front();
          if(value.dtype!="bf16" || value.shape.size()!=2 || value.shape[0]!=word ||
             value.shape[1]<=0 || value.shape[1]>word ||
             value.refs.size()!=size_t(value.size()))return -1;
          for(I r=0;r<word;++r) {
            auto read=fifoCaptureWord(value,r);
            if(!read || read->home!=output || read->offset!=r ||
               (read->side>=0 && read->side!=next.fifoCaptureSide))return -1;
          }
          return next.fifoCaptureSide;
        };
        const I exportSide=terminalExportSide();
        const I readerSide=exportSide<0?fifoSide():exportSide;
        const auto transfers=s.transferRegions.size();
        const auto begin=s.cursor;
        // Both peer copies and a disjoint adjacent tap follow the same
        // serial cut. The cut covers the final superlane, the complete
        // VXM command, MEM refill and the entire SR flight. Keep the
        // original launch policy for other regions and non-affine moves.
        I passiveReady=-1;
        if (localFrameEnd>=0 && node.parallel<0 && graphRegion &&
            graphRegion->barrier=="dynamic_prefetch" && onlyBindings(graphRegion->nativeEnd) &&
            begin==end && end==nativeLast-1+fc::target::NativeProjectionTiming::graphIssueGuard &&
            exportSide<0 && node.outputs.size()==1 && node.outputs[0].dtype=="bf16" &&
            text(output,"kind")=="fp16_pair_planar" && slices(output).size()==2 &&
            !retainedOutputHomes.count({ni,0}) && !s.deferTransportDrains &&
            !s.pendingTransportDrain && !s.independentTapStreams &&
            s.concurrentTransportStreams.empty()) {
          const auto &topology=s.target.streams();
          const I flight=2*topology.system_register_columns+topology.mem_boundary_register_columns;
          const I refill=physicalIcuRefill();
          passiveReady=std::max<I>({begin,start+localFrameEnd+refill,nativeLast+flight,
                                  nativeLast+s.target.throughput().tile_rows+refill});
        }
        for(I col=0;col<2;++col) {
          const bool west=(col==node.pairedColumnReader);
          if(readerSide==I(west))continue;
          const auto words=range(rows,col*rows);
          s.copy(s.change(output,J{{"hemisphere",west?"west":"east"}}),
                 s.change(output,J{{"hemisphere",west?"east":"west"}}),words,words,false,
                 (col==0 || readerSide>=0) ? passiveReady : -1);
        }
        s.emit("timeline",J{{"name",node.name+".peer_columns"},{"start",begin},{"end",s.cursor}});
        if(graphRegion && graphRegion->barrier=="dynamic_prefetch" && readerSide<0 &&
           node.parallel<0 && !node.residentAttention && !node.projectionConvReady &&
           !node.projectionVectorMember && !node.deviceTaskDrain &&
           !node.function->hasAttr("ftlpu.reduction_tile_drain") &&
           !node.function->hasAttr("ftlpu.imem_drain_after") &&
           !s.deferTransportDrains && !s.pendingTransportDrain && !s.independentTapStreams &&
           s.concurrentTransportStreams.empty() && s.transferRegions.size()==transfers+2 &&
           node.outputs.size()==1 && node.outputs[0].dtype=="bf16" &&
           text(output,"kind")=="fp16_pair_planar" && slices(output).size()==2 &&
           2*rows==s.target.memory().bytes_per_word && !retainedOutputHomes.count({ni,0}))
          adjacentPeer=PeerDrain{ni,begin,s.cursor,passiveReady,output,transfers+2,&s.function.front().back()};
      }
      for (I oi=0; oi<I(node.outputs.size()); ++oi)
        if (auto home = retainedOutputHomes.find({ni,oi}); home != retainedOutputHomes.end()) {
          const I begin = s.cursor;
          const auto &shape = node.outputs[oi].shape;
          move(node.out[oi], home->second, shape, shape,
               range(node.outputs[oi].size()), range(node.outputs[oi].size()));
          s.emit("timeline", J{{"name", node.name + ".retain_on_chip"},
                               {"start", begin}, {"end", s.cursor}});
        }
      const bool concurrentGroupEnd=node.projectionVectorMember && node.projectionConvReady &&
          node.projectionConvGroup!=ni && (ni+1==I(planner.nodes.size()) ||
              planner.nodes[ni+1].projectionConvGroup!=node.projectionConvGroup);
      if(concurrentGroupEnd)s.deferTransportDrains=false;
      if(node.deviceTaskDrain)
        s.emit("timeline",J{{"name","device_task.drain."+node.name},
                            {"start",s.cursor-1},{"end",s.cursor}});
      if(node.function->hasAttr("ftlpu.reduction_tile_drain") && node.parallel<0 &&
          node.projectionSolvePeer<0 && !node.projectionConvReady && node.residentStripeFirst<0)
        s.emit("timeline",J{{"name","imem.drain.reduction_tile."+node.name},
            {"start",s.cursor-1},{"end",s.cursor}});
      if(node.function->hasAttr("ftlpu.imem_drain_after") ||
          (concurrentGroupEnd && s.pendingTransportDrain)) {
        if(node.parallel>=0)throw std::runtime_error("iMEM drain cannot split parallel nodes");
        s.emit("timeline",J{{"name","imem.drain."+node.name},
            {"start",s.cursor-1},{"end",s.cursor}});
        s.pendingTransportDrain=false;
        // A tight serial emitter already publishes a fully drained end.
        // Keep the reload boundary without adding another launch allowance.
        if(!tightSerial && !(consecutiveFp8Pages && s.cursor==end))
          s.cursor+=fc::target::GraphWeightPaging::graph_drain_cycles;
      }
      normSafeStart=nativeRmsNorm && s.cursor==end+96?end:-1;
      normNextCursor=s.cursor;
      if(localFrameEnd>=0 && s.cursor==end &&
         s.cursor==nativeLast-1+fc::target::NativeProjectionTiming::graphIssueGuard &&
         onlyBindings(graphRegion->nativeEnd)) {
        serialFrameNode=ni;
        conversionBegin=conversionEnd=nullptr;
        if(node.inputs.size()==1 && node.outputs.size()==1 &&
           node.inputs.front().dtype=="f32" && node.outputs.front().dtype=="bf16" &&
           node.residentComputeRegion && ni<lastPrefetchConsumer &&
           graphRegion->barrier.empty() && !s.pendingTransportDrain &&
           !s.deferTransportDrains && !pageRows && !node.residentAttention) {
          conversionBegin=graphRegion->preparationEnd;
          conversionEnd=graphRegion->nativeEnd;
        }
        serialFrameCursor=s.cursor;
        serialFrameReady=std::max<I>(start+localFrameEnd+physicalIcuRefill(),
                                      nativeLast-1+s.target.throughput().tile_rows);
      }
      for (auto it = live.begin(); it != live.end();)
        if (last[it->first] == ni)
          it = live.erase(it);
        else
          ++it;
    }
    finishGraphRegion();
    parallelRowReductions();
    packTerminalColumnFrames();
    s.consumerMulticast=false;
    transportNode=planner.nodes.size();
    for(I i:externalOutputs) {
      const auto &home=outputHomes[i];
      s.transportPhase="validation_export."+std::to_string(i);
      s.transportReason="graph_result_export";
      if(home.gather) {
        auto gathered=finals[i];gathered.shape=home.shape;
        materialize(gathered,home.placement);
      }
      Tensor exported=finals[i];
      exported.shape=home.shape;
      s.binding(exported,home.placement,"output",i,"output"+std::to_string(i));
    }
    // Preserve semantic output coverage independently of the selected kernel
    // strategy and any validation-export gather. Persistent state can be one
    // scan result, per-head native results, or public-operator fragments.
    llvm::json::Array finalOutputSources;
    for(I i=0;i<I(finals.size());++i) {
      const auto &value=finals[i];llvm::json::Array segments;
      if (auto arg = returnedInputs.find(i); arg != returnedInputs.end())
        segments.push_back(J{{"logical_offset",0},{"elements",value.size()},
                             {"input_binding",arg->second.index},{"logical_argument",value.constant},
                             {"source_offset",value.sourceOffset},{"live_until","graph_output"}});
      for(I at=0;at<I(value.refs.size());) {
        const auto ref=value.refs[at];I count=1,stride=1;
        if(at+1<I(value.refs.size()) && value.refs[at+1].node==ref.node &&
           value.refs[at+1].output==ref.output && value.refs[at+1].index>ref.index)
          stride=value.refs[at+1].index-ref.index;
        while(at+count<I(value.refs.size()) && value.refs[at+count].node==ref.node &&
              value.refs[at+count].output==ref.output && value.refs[at+count].index==ref.index+count*stride)++count;
        if(terminalBands.count(ref.node)) {
          const I columns=planner.nodes.at(ref.node).outputs[0].shape[1];
          count=std::min(count,1+(columns-1-ref.index%columns)/stride);
        }
        J segment{{"logical_offset",at},{"elements",count},{"producer_node",ref.node},
            {"producer_output",ref.output},{"source_offset",ref.index},{"source_stride",stride},
            {"live_until","graph_output"}};
        if(ref.node>=0 && ref.node<I(planner.nodes.size()) &&
           ref.output>=0 && ref.output<I(planner.nodes[ref.node].outputs.size())) {
          const auto &source=planner.nodes[ref.node].outputs[ref.output];
          segment["source_shape"]=s.array(source.shape);
          segment["source_dtype"]=source.dtype;
        }
        if(auto found=cache.find({ref.node,ref.output});found!=cache.end()) {
          auto p=found->second;
          if(terminalBands.count(ref.node)) {
            const auto &shape=planner.nodes[ref.node].outputs[0].shape;
            const I rows=shape[0],row=ref.index/shape[1];
            auto band=terminalBand(ref.node,row);
            p=band.first;
            segment["physical_row_offset"]=band.second;
            segment["physical_column_stride"]=row<rows/4?rows:I(0);
            segment["west_column"]=planner.nodes[ref.node].pairedColumnReader;
          }
          segment["layout"]=J{{"kind",text(p,"kind")},{"hemisphere",text(p,"hemisphere")},
              {"bank",field(p,"bank")},{"slices",s.array(slices(p))},
              {"base_row",field(p,"base_row")},{"rows",field(p,"instruction_count")},
              {"bank_tile_rows",field(p,"bank_tile_rows")}};
        }
        segments.push_back(std::move(segment));at+=count;
      }
      finalOutputSources.push_back(J{{"index",i},{"shape",s.array(value.shape)},
          {"dtype",value.dtype},{"segments",std::move(segments)}});
    }
    llvm::json::Array residentOutputs;
    for(I i=0;i<I(finals.size());++i)if(!externalOutputs.count(i)) {
      const auto &value=finals[i];llvm::json::Array segments;
      for(I at=0;at<I(value.refs.size());) {
        const auto ref=value.refs[at];I count=1;
        while(at+count<I(value.refs.size()) && value.refs[at+count].node==ref.node &&
              value.refs[at+count].output==ref.output && value.refs[at+count].index==ref.index+count)++count;
        segments.push_back(J{{"logical_offset",at},{"elements",count},{"producer_node",ref.node},
            {"producer_output",ref.output},{"source_offset",ref.index}});
        at+=count;
      }
      residentOutputs.push_back(J{{"index",i},{"shape",s.array(value.shape)},{"dtype",value.dtype},
          {"storage","native_sram"},{"gathered",false},{"segments",std::move(segments)}});
    }
    pipelineLoadedPanels();
    foldColumnReductions();
    auto panelColumnPairs=pairPanelColumns();
    std::set<I> pairedCaptures;
    pipePanelFifo(pairedCaptures);
    auto panelQueryPlacements=pipelinePanelQueries(pairedCaptures);
    packProjectionCaptures();
    pruneSingleSideHeadReturns();
    const bool groupedIngress=pairPageIngress(true);
#include "CompactEpochCaptures.inc"
    pipelineResidentHeads();
    pairPageIngress(false,groupedIngress);
    fuseTerminalPageSums();
    compactResidentPageCuts();
    compactHeadPageCuts();
    const bool deferredSums=planner.directColumnRows &&
        planner.columnRows()>s.target.throughput().mxm_rows;
    if(!deferredSums)advanceTerminalPageSums(ReductionPlacement::Advance);
    interleaveIndependentPanels();
    if(deferredSums) {
      compactLongAccumulatorCuts();
      overlapTerminalActivation();
      advanceTerminalPageSums(ReductionPlacement::Advance);
    }
    advanceTerminalPageSums(ReductionPlacement::BalanceReceivers);
    compactTerminalReductionTail();
    recolorColumnInputs();
    routePageBridges();
    placeIndependentGroups();
    s.b.create<mlir::func::ReturnOp>(s.loc);
    (*s.module)->setAttr("ftlpu.graph_lowering",
                         s.b.getStringAttr("native_cpp"));
    std::string plan;
    llvm::raw_string_ostream planStream(plan);
    llvm::json::Array weightPlacements;
    for (const auto& entry:statics) {
      const auto& value=entry.second;
      if (!field(value.p,"page_rows")) continue;
      weightPlacements.push_back(J{{"binding",value.index},
          {"bank",field(value.p,"bank")},{"base_row",field(value.p,"base_row")},
          {"consumer_node",field(value.p,"page_consumer_node",-1)},
          {"last_consumer_node",field(value.p,"page_last_consumer_node",field(value.p,"page_consumer_node",-1))},
          {"release_before_node",field(value.p,"page_release_before_node",-1)},
          {"rows",field(value.p,"page_rows")},{"slices",s.array(slices(value.p))}});
    }
    llvm::json::Array inputSourceReport;
    for (I i=0;i<I(inputs.size());++i) {
      const auto &input=inputs[i];
      inputSourceReport.push_back(J{{"binding_index",i},{"logical_argument",input.constant},
          {"source_offset",input.sourceOffset},{"source_contiguous",input.sourceContiguous},
          {"shape",s.array(input.shape)},{"dtype",input.dtype}});
      // A non-contiguous input may be a gather, a reshape or a padded
      // column band. Only the last of these admits the shared row binder.
      // Preserve the producer's exact typed view for that proof.
      if(!input.sourceContiguous && input.sourceView.size()<=128 &&
         input.sourceView.rfind("/columns@",0)==0)
        (*inputSourceReport.back().getAsObject())["column_view"]=input.sourceView;
      if(mixedWeightSources.count(i))
        (*inputSourceReport.back().getAsObject())["panel_sources"]=std::move(mixedWeightSources.at(i));
    }
    planStream << llvm::json::Value(
        J{{"planning", "tensor_subgraph_before_schedule"},
          {"physical_schedule",J{{"enabled",graphScheduleEnabled},
                                 {"boundary",graphScheduleBoundary},
                                 {"last_prefetch_consumer",lastPrefetchConsumer},
                                 {"query_pipeline",std::move(panelQueryPlacements)},
                                 {"panel_column_pairs",std::move(panelColumnPairs)},
                                 {"advanced_regions",advancedRegionCount},
                                 {"overlapping_regions",overlappingRegionCount},
                                 {"private_stream_allocations",std::move(privateStreamAllocations)},
                                 {"regions",std::move(physicalPlacements)}}},
          {"input_sources",std::move(inputSourceReport)},
          {"memory_resource_planner","shared_resource_constraints_v1"},
          {"memory_placement_policy",tightFitMemory?"tight_fit":"first_fit"},
          {"memory_resource_allocations",std::move(memoryResourceAllocations)},
          {"external_output_indices",s.array(V(externalOutputs.begin(),externalOutputs.end()))},
          {"resident_output_views",std::move(residentOutputs)},
          {"final_output_sources",std::move(finalOutputSources)},
          {"weight_paging_policy",weightPingPong?"auto":"serialized"},
          {"weight_page_ping_pong",weightPingPong},
          {"weight_slot_base_row",weightPolicy.base_row},
          {"weight_slot_rows",weightPolicy.rows},
          {"weight_slot_slices",s.array(V(weightSlotSlices.begin(),weightSlotSlices.end()))},
          {"weight_page_placements",std::move(weightPlacements)},
          {"transport_buffer_allocations",std::move(transportBufferPlan)},
          {"strategy_selections",std::move(planner.strategySelections)},
          {"planar_handoffs",std::move(handoffReport)},
          {"linker_mem_transports",std::move(s.transportDomains)},
          {"native_output_archive_copies", I(retainedOutputHomes.size())},
          {"distributed_conv_output",planner.distributedConvOutput},
          {"projection_solve_overlap",std::move(projectionSolveReport)},
          {"projection_conv_overlap",std::move(projectionConvReport)},
          {"projection_vector_overlap",std::move(projectionVectorReport)},
          {"head_ingress_bindings",std::move(headIngressReport)},
          {"nodes", std::move(nodeRanges)}});
    std::ofstream(directory / "graph_plan.json") << plan << '\n';
    std::ofstream listing(directory / "inputs.txt");
    for (I i = 0; i < I(inputs.size()); ++i) {
      auto p = fs::absolute(directory / ("input" + std::to_string(i) + ".bin"));
      std::ofstream f(p, std::ios::binary);
      f.write(reinterpret_cast<const char *>(inputs[i].data.data()),
              inputs[i].data.size());
      listing << p.string() << "\n";
    }
  }
