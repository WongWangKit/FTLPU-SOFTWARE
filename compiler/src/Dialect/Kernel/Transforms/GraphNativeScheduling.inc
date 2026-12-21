  void scheduleNativeRegions() {
    for (auto &node : planner.nodes) {
      if (!node.module) continue;
      const I nodeIndex=&node-planner.nodes.data();
      mlir::PassManager pm(&s.context);
      pm.enableVerifier(false);
      pm.addNestedPass<mlir::func::FuncOp>(
          fc::create_lower_tensor_to_stream_pass());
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
        result.vxm |= name.starts_with("ftlpu.schedule.vxm");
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
            planner.nodes[next].function.walk([&](fc::schedule::VxmOp op) {
              slots[op.getQueue()]+=2;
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
          // Runtime C2C sinks use the highest westbound stream IDs.
          if(sr >= 2*s.target.streams().streams_per_direction -
                   s.target.streams().c2c_streams_per_direction)reason="serialized_c2c_sr";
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
        projectionUsesVector |= name.starts_with("ftlpu.schedule.vxm") || name.starts_with("ftlpu.schedule.sxm");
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
      } else if(preparing && op->getName().getStringRef().starts_with("ftlpu.schedule.vxm")) {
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
  Static nodeInput(I ni,I idx) {
    if(auto it=overlapExternalBindings.find({ni,idx});it!=overlapExternalBindings.end())
      return it->second;
    const auto& node=planner.nodes[ni];
    return input(node.inputs[idx],node.in[idx],node.name+".input"+std::to_string(idx));
  }
  // Materialize the physical dataflow before emitting native Schedule domains.
  // Each port names either a checkpoint region or an SSA producer and relative
  // element ranges. Placed native operator bodies keep their private ABI.
  mlir::OwningOpRef<mlir::ModuleOp> placedTile(Node &node) {
    mlir::OwningOpRef<mlir::ModuleOp> module=node.module->clone();
    // Tiled kernels may expose a logical subview of a larger native result.
    // The bound tile operation carries the logical view. Its private native
    // function must describe the actual SSA values that it reads and returns.
    for (auto f:module->getOps<mlir::func::FuncOp>()) {
      if (f.isDeclaration()) continue;
      auto ret=llvm::cast<mlir::func::ReturnOp>(f.front().getTerminator());
      f.setType(mlir::FunctionType::get(f.getContext(),f.front().getArgumentTypes(),ret.getOperandTypes()));
    }
    return module;
  }
