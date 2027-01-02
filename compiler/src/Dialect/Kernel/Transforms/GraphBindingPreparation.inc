// Linker methods for the physical binding stage.
  mlir::OwningOpRef<mlir::ModuleOp> build() {
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: building input bindings\n";
    fs::create_directories(directory);
    reserveRecurrentStates();
    // External K words are bound before planMemory. Seed sibling port
    // preferences now so those immutable inputs can be read together.
    if(planner.panelQueryPipeline) {
      indexWideWavePorts();
      indexPanelPorts();
    }
    // The reserved state lifetime is already part of the whole-graph plan.
    // Upload a nonzero initial image directly there, without an archive copy.
    for (I ni=0;ni<I(planner.nodes.size());++ni) {
      const auto& node=planner.nodes[ni];
      if (!node.recurrent || !node.inputs[5].external()) continue;
      const auto& state=node.inputs[5];
      if (llvm::all_of(state.data,[](uint8_t x){return x==0;})) continue;
      const I index=inputs.size(); inputs.push_back(state);
      s.function.insertArgument(s.function.getNumArguments(),type(&s.context,state),mlir::DictionaryAttr{},s.loc);
      initialStateBindings[ni]=s.binding(state,recurrentStates.at(ni),"input",index,
          "initial_recurrent_state",s.function.getArgument(s.function.getNumArguments()-1));
    }
    // Direct C2C bindings for an isolated attention core have fixed native
    // ports. Reserve their live ranges before placing movable graph constants.
    if (planner.nodes.size()==1) {
      auto &node=planner.nodes.front();
      for (I i=0; i<I(node.in.size()); ++i) {
        if (!node.inputs[i].external() || !node.in[i].get("dense_attention_role")) continue;
        bindDenseIngress(node.inputs[i],node.in[i],node.name+".input"+std::to_string(i));
        overlapExternalBindings[{0,i}]={node.in[i],-1,{}};
      }
    }
    Tensor mask;
    mask.shape = {4, 32};
    mask.dtype = "f32";
    mask.constant = 100000;
    mask.data.resize(4 * 32 * 4);
    for (I tile = 0; tile < 4; ++tile)
      for (I lane = 0; lane < 32; ++lane) {
        float x = lane / 8 == tile ? 1.f : 0.f;
        std::memcpy(mask.data.data() + (tile * 32 + lane) * 4, &x, 4);
      }
    const auto maskHome=s.placement("fp32_quad_planar", range(4,s.linkerScratchSlice()), "east",1,0,4);
    try {
      s.maskPlacement=input(mask,maskHome,"layout_tile_masks",false,I(planner.nodes.size()),
          s.planarTransport()?std::vector<mlir::DictionaryAttr>{}:
          std::vector<mlir::DictionaryAttr>{s.placement("fp32_quad_planar",range(s.linkerScratchSlice()),"east",1,0,1)}).p;
    } catch(const std::runtime_error &error) {
      if(std::string(error.what()).find("graph SRAM allocation failed") == std::string::npos)throw;
      // A large FFN can occupy all upper slices. Only the packer's ping-pong
      // queues (0..7) and staging queues (32..47) must be excluded; ordinary
      // activation queues remain legal when lifetime/row checks permit.
      V excluded=range(8);const auto staging=range(16,32);
      excluded.insert(excluded.end(),staging.begin(),staging.end());
      s.maskPlacement=input(mask,maskHome,"layout_tile_masks",false,I(planner.nodes.size()),
          {s.placement("fp32_quad_planar",excluded,"east",1,0,1)}).p;
    }
    Tensor zero;
    zero.shape = {1, 1};
    zero.dtype = "f32";
    zero.constant = 100001;
    zero.data.resize(4);
    auto zeroP = input(zero,
                       s.placement("fp32_scalar_broadcast_planar",
                                   range(4,s.linkerScratchSlice()), "east", 1, 0, 1),
                       "state_zero_word",false,I(planner.nodes.size()))
                     .p;
    std::map<Key,Static> packedTails;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if (!node.module) {
        if (node.videoGather) { bindVideoGather(ni); continue; }
        if (node.inputs[0].external()) {
          const auto& value=node.inputs[0];
          auto prototype=s.placement(value.dtype=="f32"?"fp32_quad_planar":"fp16_pair_planar",
              value.dtype=="f32"?V{44,45,46,47}:V{44,45},
              node.mirroredJoin?"both":node.headIngressArgument>=0 && !node.headIngressWest?"east":"west",1,0,
              value.shape[0]*((value.shape[1]+s.target.memory().bytes_per_word-1)/s.target.memory().bytes_per_word));
          const I word = s.target.memory().bytes_per_word;
          if(node.partitionQueryIngress)
            prototype=s.change(prototype,J{{"kind","token_partition_east_first_planar"},
                {"instruction_count",value.shape[0]/2*(value.shape[1]/word)}});
          const Key ingressKey{ni,0};
          auto saved=ingressGeometry.find(ingressKey);
          auto geometry=saved!=ingressGeometry.end() ? saved->second : mlir::DictionaryAttr{};
          if (geometry) {
            const I pairs=field(geometry,"word_groups");
            prototype=s.change(prototype,J{{"kind",text(geometry,"layout")},
                {"hemisphere",text(geometry,"hemisphere")},{"instruction_count",field(geometry,"rows_per_group")}});
            if (pairs>1) prototype=s.change(prototype,J{{"slices",s.array(range(2*pairs,32))}});
          }
          auto busy=sharedReadExclusions(ingressKey,node.mirroredJoin ? mirroredJoinQueues(ni) :
              std::vector<mlir::DictionaryAttr>{});
          I rotaryFirst=planner.nodes.size(),rotaryLast=-1;
          if(rotaryTileOverlap())for(I ci=0;ci<I(planner.nodes.size());++ci) {
            const auto &consumer=planner.nodes[ci];
            if(!consumer.planarRotaryDim || !llvm::any_of(consumer.inputs[1].refs,
                [ni](const Ref &r){return r.node==ni;}))continue;
            rotaryFirst=std::min(rotaryFirst,ci);rotaryLast=std::max(rotaryLast,ci);
            // Earlier external producers already have C2C homes; later
            // retained producers will honor the queue reservation below.
            std::set<Key> producers;
            for(const auto &r:consumer.inputs[0].refs)producers.insert({r.node,r.output});
            for(const auto &key:producers)if(auto it=cache.find(key);it!=cache.end())
              if(!llvm::is_contained(busy,it->second))busy.push_back(it->second);
          }
          // Keep retained graph inputs off the native core's destination
          // queues. Row-disjoint storage on the same ICU would still require
          // a two-hop copy through scratch to serialize read and write.
          // Multi-row tensors retain C2C striping: forcing their native
          // queue exclusions can cost more DDR time than the copy saves.
          if(value.shape[0]==1) for (const auto &consumer : planner.nodes)
            for (I ai=0;ai<I(consumer.inputs.size()) && ai<I(consumer.in.size());++ai)
              if (consumer.in[ai].get("dense_attention_role") &&
                  llvm::any_of(consumer.inputs[ai].refs,[&](const Ref &ref){return ref.node==ni;}) &&
                  !llvm::is_contained(busy,consumer.in[ai])) {
                busy.push_back(consumer.in[ai]);
                if(auto segments=consumer.in[ai].getAs<mlir::ArrayAttr>("segments"))
                  for(auto attr:segments) {
                    auto segment=llvm::cast<mlir::DictionaryAttr>(attr);
                    busy.push_back(s.change(consumer.in[ai],J{{"slices",s.array(slices(segment))},
                        {"bank",field(segment,"bank")}}));
                  }
              }
          if(node.headIngressArgument>=0)for(auto& consumer:planner.nodes) {
            if(!consumer.module || consumer.inputs.empty() ||
                !llvm::any_of(consumer.inputs[0].refs,[&](Ref ref){return ref.node==ni;}))continue;
            consumer.function.walk([&](fc::tensor::L2NormTaskOp norm) {
              // Wide SXM simultaneously reads subsequent words and taps
              // earlier transposed data into feedback scratch on both sides.
              const auto scratch=norm.getScratchAllocations();
              if(!scratch.empty()) {
                auto replay=llvm::cast<mlir::DictionaryAttr>(scratch[0]).getAs<mlir::DictionaryAttr>("placement");
                if(replay)busy.push_back(s.change(replay,J{{"hemisphere","both"}}));
              }
            });
          }
          // A projected current row and its external history can be consumed
          // while the next projection reads X. SRAM rows are not independent
          // issue slots on the same MEM ICU. Prevent the history binding
          // allocator from reusing X's queues just because row ranges fit.
          for(I j=ni+1;j<I(planner.nodes.size());++j) {
            const auto& peer=planner.nodes[j];
            if(peer.projectionConvGroup<0 || peer.projectionConvGroup==j ||
               peer.inputs.empty() || !llvm::any_of(peer.inputs[0].refs,
                   [ni](const Ref& ref){return ref.node==ni;}))continue;
            const auto used=projectionSolveQueues(peer.projectionConvGroup);
            for(auto q:used)if(q && !llvm::is_contained(busy,q))busy.push_back(q);
          }
          const auto users=consumersByValue.find(ingressKey);
          // A single-side ingress cannot alias a view backed by the opposite fabric.
          const bool singleOwnerInput=planner.panelQueryPipeline && node.mirroredJoin && geometry &&
              text(geometry,"hemisphere")!="both";
          const auto residentPolicy=planner.policies.getAs<mlir::BoolAttr>("ftlpu.vxm_output_each");
          const bool inwardTap=residentPolicy && residentPolicy.getValue() &&
              !weightPingPong && !node.mirroredJoin && !node.partitionQueryIngress &&
              value.dtype=="bf16" && value.shape[1]%word==0 && users!=consumersByValue.end() &&
              llvm::any_of(users->second,[&](I user) {
                return planner.nodes[user].mirroredJoin && joinedRegions.count({user,0});
              });
          const auto home=input(value,prototype,node.name,false,
              busy.empty() && !node.mirroredJoin && node.headIngressArgument<0 ? 0:ni,
              busy,false,node.mirroredJoin && !singleOwnerInput,singleOwnerInput || node.headIngressArgument>=0 || node.partitionQueryIngress,
              false,{},inwardTap,
              planner.panelQueryPipeline && node.mirroredJoin ?
                  std::optional<Key>{ingressKey} : std::nullopt);
          if (saved!=ingressGeometry.end() &&
              (I(slices(home.p).size())!=field(geometry,"word_groups")*value.bytes() ||
               field(home.p,"instruction_count")!=field(geometry,"rows_per_group")))
            throw GraphSramAllocationFailure("C2C word grouping or row count conflicts at "+node.name);
          cache[{ni,0}]=home.p;
          for(I user=ni+1;user<I(planner.nodes.size());++user) {
            const auto &consumer=planner.nodes[user];
            if(consumer.projectionBias && consumer.inputs[1].refs.front().node==ni)
              exclusiveReadQueues.push_back({{-2,home.index},user,user,home.p});
          }
          if(rotaryLast>=0)
            exclusiveReadQueues.push_back({{-2,home.index},rotaryFirst,rotaryLast,home.p});
          if(node.headIngressArgument>=0)
            headIngressReport.push_back(J{{"source_argument",node.headIngressArgument},
               {"binding",home.index},{"offset_bytes",node.headIngressOffset},
               {"size_bytes",value.size()*value.bytes()},{"hemisphere",text(home.p,"hemisphere")}});
        }
        continue;
      }
      bool initialRmsNorm = false;
      if (ni == 0)
        node.function.walk([&](fc::tensor::RmsNormTaskOp) {
          initialRmsNorm = true;
        });
      for (I i = 0; i < I(node.inputs.size()); ++i)
        if (node.inputs[i].external() && !(node.recurrent && i == 5)) {
          if (planner.nodes.size()==1 && node.in[i].get("dense_attention_role")) continue;
          std::vector<mlir::DictionaryAttr> concurrentInputs;
          if(node.projectionSolvePeer>=0)
            concurrentInputs=projectionSolveQueues(node.projectionSolvePeer);
          reserveReaderSources({ni,i},concurrentInputs);
          reserveScanReaders(ni,i,concurrentInputs);
          bool directGramMask = false;
          for (const auto &slot : node.inputSlots[i]) {
            auto mask = llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if (!mask || mask.getKind() != "head_mask" ||
                slot.attr != "ftlpu.vector_rhs_placement") continue;
            auto scale = mask.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
            if (!scale || scale.getKind() != "gram_row_scale") continue;
            // The mask and broadcast beta are read while the product is
            // written. All three streams require distinct physical queues.
            for (const char *name : {"gram_scale.broadcast", "gram_scale.masked"})
              if (auto home = scale->getAttrOfType<mlir::DictionaryAttr>(name))
                concurrentInputs.push_back(slot.reflect(home));
            directGramMask = true;
          }
          // Every Conv coefficient home must reach the native emitter before
          // scheduling, including an independent Conv. Late legacy relocation
          // adjusts only row/bank, so moving an eight-plane coefficient bank
          // there would leave its reads on the old slices and SR latencies.
          const bool convTaps=text(node.in[i],"kind")=="fp16_depthwise_kernel4"
              && !node.inputSlots[i].empty()
              && llvm::all_of(node.inputSlots[i],[](const auto& slot) {
                   return llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(slot.op);
                 });
          if(convTaps) {
            reserveProjectionConvQueues(ni,concurrentInputs);
            concurrentInputs.insert(concurrentInputs.end(),node.workspaces.begin(),node.workspaces.end());
            // Public native roles are preferences until graph allocation.
            // Protect actual ingress/producer homes, never an unassigned
            // standalone prototype (which can be outside a compact target).
            // Producers not assigned yet will exclude this coefficient home
            // through consumerConcurrentQueues when their request is made.
            if(auto binding=overlapExternalBindings.find({ni,0});binding!=overlapExternalBindings.end())
              concurrentInputs.push_back(binding->second.p);
            for(const auto& ref:node.inputs[0].refs)
              if(auto home=cache.find({ref.node,ref.output});home!=cache.end()
                  && !llvm::is_contained(concurrentInputs,home->second))
                concurrentInputs.push_back(home->second);
            // The native window reads history/projected words at their
            // producer homes rather than node.in[0]. Coefficients arrive
            // on distinct SRs on those very cycles, so they also require
            // independent MEM issue queues.
            // One coefficient upload is shared by the independent requests
            // in this wave. Reserve against *all* their history homes before
            // selecting that upload's queues; a later request may use a
            // different slice pair even though its coefficient bytes match.
            const I leader=node.projectionConvGroup;
            for(I peer=leader+1;leader>=0 && peer<I(planner.nodes.size()) &&
                planner.nodes[peer].projectionConvGroup==leader;++peer) {
              const auto& member=planner.nodes[peer];
              if(member.in.empty() || member.function->hasAttr("ftlpu.depthwise_conv_mirror")!=
                  node.function->hasAttr("ftlpu.depthwise_conv_mirror"))continue;
              Key prev{-1,-1};
              for(const auto& ref:member.inputs[0].refs) {
                Key key{ref.node,ref.output};
                if(key==prev)continue;
                prev=key;
                auto home=cache.find(key);
                if(home!=cache.end() && !llvm::is_contained(concurrentInputs,home->second))
                  concurrentInputs.push_back(home->second);
              }
            }
          }
          const auto fp32InputPolicy=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_fp32_ingress");
          bool binaryFp32=false;
          if(fp32InputPolicy && fp32InputPolicy.getValue())
            node.function.walk([&](fc::kernel::VectorAluOp op) {
              binaryFp32 |= !op.getUseImmediate() && op.getLhs()!=op.getRhs()
                  && (op.getKind()=="add" || op.getKind()=="subtract"
                      || op.getKind()=="multiply" || op.getKind()=="max" || op.getKind()=="head_last_row_scale_transpose" || op.getKind()=="head_scale" || (op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked"));
            });
          // Concurrent fixed-port operands need independent MEM ICU queues,
          // even when the C2C allocator could place them in disjoint rows.
          if(node.function->hasAttr("ftlpu.channel_affine")) {
            for(I j=0;j<I(node.inputs.size());++j) {
              if(node.inputs[j].refs.empty())continue;
              const auto &ref=node.inputs[j].refs.front();
              if(auto p=cache.find({ref.node,ref.output});p!=cache.end())concurrentInputs.push_back(p->second);
            }
          }
          if(binaryFp32 || node.function->hasAttr("ftlpu.channel_affine") ||
              !node.function.getOps<fc::kernel::ScaledMatvecOp>().empty())
            for(I earlier=0;earlier<i;++earlier)
              concurrentInputs.push_back(externalVectorHomes.count({ni,earlier})
                  ? externalVectorHomes.at({ni,earlier}) : node.in[earlier]);
          bool planarGamma=false;
          if(ni>0 && i==1 && node.inputSlots[i].size()==1)
            if(auto norm=llvm::dyn_cast<fc::tensor::RmsNormTaskOp>(node.inputSlots[i][0].op))
              if(auto flag=norm.getConfig().getAs<mlir::BoolAttr>("planar_streaming"))
                planarGamma=flag.getValue() && slices(node.in[i]).size()==2;
          if(planarGamma) {
            concurrentInputs.push_back(node.in[0]);
            concurrentInputs.insert(concurrentInputs.end(),node.workspaces.begin(),node.workspaces.end());
            concurrentInputs.insert(concurrentInputs.end(),node.out.begin(),node.out.end());
          }
          const bool directIngress = directGramMask || (initialRmsNorm &&
                    (text(node.in[i], "kind") == "fp16_mxm_distributed_16" ||
                     text(node.in[i], "kind") == "fp16_pair_planar" ||
                     text(node.in[i], "kind") == "fp16_vxm_gamma_broadcast"))
                    || (ni == 0
                        && (text(node.in[i], "kind") == "fp16_mxm_distributed_16"
                            || (node.ffn && i == 0 &&
                                text(node.in[i], "kind") == "fp16_mxm_activation_planar")));
          auto packedInput=node.inputs[i];
          auto wanted=node.in[i];
          I repeat=1,tail=0;
          std::optional<Static> reuse;
          Key origin{-1,-1};
          if(auto it=repeatedInputs.find(packedInput.constant);it!=repeatedInputs.end()) {
            if(!node.function->hasAttr("ftlpu.column_affine") || packedInput.dtype!="bf16" ||
               packedInput.shape.size()!=2 || packedInput.shape[1]!=s.target.memory().bytes_per_word ||
               packedInput.hasUnboundPayload())
              throw GraphSramAllocationFailure("unsupported affine broadcast");
            consumedRepeats.insert(it->first);
            repeat=it->second;
            const I pitch=packedInput.shape[1],rows=packedInput.shape[0];
            const I bytes=pitch*packedInput.bytes();
            if(auto t=broadcastTailStart.find(it->first);t!=broadcastTailStart.end()) {
              const I width=finals.front().shape[1],first=packedInput.sourceOffset/width;
              const I col=packedInput.sourceOffset%width;
              origin={it->first,col};
              if(!planner.isArgument(packedInput) || first%rows || first+rows>finals.front().shape[0] ||
                 col<0 || col%pitch || t->second>=rows)
                throw GraphSramAllocationFailure("unsupported segmented affine view");
              if(first==0)tail=t->second;
              else {
                auto found=packedTails.find(origin);
                if(found==packedTails.end())
                  throw GraphSramAllocationFailure("missing terminal broadcast producer");
                reuse=found->second;
                repeat=rows;
              }
            }
            const I prefix=tail?tail:rows;
            if(prefix%repeat)
              throw GraphSramAllocationFailure("unsupported affine broadcast");
            V indices;
            for(I r=0;r<rows;) {
              I length=r<prefix?repeat:rows-r;
              for(I j=1;j<length;++j)
                if(std::memcmp(packedInput.data.data()+r*bytes,
                               packedInput.data.data()+(r+j)*bytes,bytes))
                  throw GraphSramAllocationFailure("non-uniform affine broadcast: "+node.name);
              for(I k=0;k<pitch;++k)indices.push_back(r*pitch+k);
              r+=length;
            }
            const I count=indices.size()/pitch;
            packedInput=view(packedInput,indices,{count,pitch});
            wanted=s.change(wanted,J{{"instruction_count",count}});
            if(reuse) {
              const auto &source=inputs.at(reuse->index);
              if(count!=1 || source.constant!=it->first || I(source.data.size())<bytes ||
                 std::memcmp(source.data.data()+source.data.size()-bytes,packedInput.data.data(),bytes) ||
                 llvm::any_of(concurrentInputs,[&](auto p){return overlap(p,reuse->p);}))
                throw GraphSramAllocationFailure("incompatible terminal broadcast reuse: "+node.name);
              reuse->p=s.change(reuse->p,J{{"base_row",field(reuse->p,"base_row")+
                      field(reuse->p,"instruction_count")-1},{"instruction_count",1}});
            }
          }
          auto prior=reuse?*reuse:input(packedInput, wanted,
                node.name + ".input" + std::to_string(i), directIngress,
                node.ffn || tail ? I(planner.nodes.size()) : ni,
                concurrentInputs,node.projectionSolvePeer>=0,false,false,planarGamma);
          if(tail) {
            if(!packedTails.emplace(origin,prior).second)
              throw GraphSramAllocationFailure("duplicate terminal broadcast origin");
            prior.p=s.change(prior.p,J{{"broadcast_tail_start",tail}});
          }
          // Preserve this exact upload binding even if the consumer's copy
          // destination is subsequently relocated. Re-keying input() from a
          // new staging slice would otherwise create another initial upload.
          if(repeat>1) {
            if(field(prior.p,"instruction_count")!=packedInput.shape[0] ||
               text(prior.p,"kind")!="fp16_pair_planar" || text(prior.p,"hemisphere")!="both")
              throw GraphSramAllocationFailure("broadcast lost its packed home");
            prior.p=s.change(prior.p,J{{"broadcast_row_repeat",repeat},{"broadcast_head_base",0},
                                           {"broadcast_head_stride",1}});
          }
          if(retainedInputs.count(packedInput.constant) || repeat>1)
            externalVectorHomes[{ni,i}]=prior.p;
          overlapExternalBindings[{ni,i}]=prior;
          if (directIngress && (text(prior.p,"kind")=="fp16_pair_planar" ||
                                text(prior.p,"kind")=="fp32_quad_planar"))
            externalVectorHomes[{ni,i}]=prior.p;
          if(planarGamma) {
            externalVectorHomes[{ni,i}]=prior.p;
            overlapExternalBindings[{ni,i}]=prior;
          }
          if(convTaps) {
            externalVectorHomes[{ni,i}]=prior.p;
            overlapExternalBindings[{ni,i}]=prior;
            // The coefficient and activation ports read concurrently. The
            // activation producer is assigned later, so row-disjoint live
            // allocations are insufficient: publish the actual coefficient
            // read queues for this execution interval before planning any
            // producer/input staging home. Mirrored/overlapped peers share
            // the same interval and must honor each other's reservations.
            I begin=ni,end=ni;
            if(node.parallel>=0) {
              while(begin>0 && planner.nodes[begin-1].parallel==node.parallel)--begin;
              while(end+1<I(planner.nodes.size()) && planner.nodes[end+1].parallel==node.parallel)++end;
            }
            if(node.projectionConvGroup>=0) {
              begin=std::min(begin,node.projectionConvGroup);
              while(end+1<I(planner.nodes.size()) &&
                  planner.nodes[end+1].projectionConvGroup==node.projectionConvGroup)++end;
            }
            exclusiveReadQueues.push_back({{-2,prior.index},begin,end,prior.p});
          }
          if(node.projectionSolvePeer>=0) {
            overlapExternalBindings[{ni,i}]=prior;
            // Resolve configurable native inputs before emitting their read
            // domains. Late bank relocation would invalidate queue isolation.
            const auto kind=text(prior.p,"kind");
            if(kind==text(node.in[i],"kind") &&
                text(prior.p,"hemisphere")==text(node.in[i],"hemisphere") &&
                (kind=="token_partition_planar" || kind=="token_partition_east_first_planar"))
              externalVectorHomes[{ni,i}]=prior.p;
          }
          // Packed VXM inputs have configurable slice/base addresses. Read
          // the lifetime-safe C2C home directly instead of copying the whole
          // tensor back into the emitter's provisional input slots.
          if (!node.inputSlots[i].empty() &&
              llvm::all_of(node.inputSlots[i],[&](const auto &slot) {
                if(llvm::isa<fc::kernel::VectorAluOp,fc::kernel::ScaledMatvecOp>(slot.op)) return true;
                auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(slot.op);
                return i==0 && projection && projection.getKind()=="linear";
              }) && text(prior.p,"kind")==text(node.in[i],"kind") &&
              text(prior.p,"hemisphere")==text(node.in[i],"hemisphere") &&
              (text(prior.p,"kind")=="fp32_quad_planar" ||
               text(prior.p,"kind")=="fp16_pair_planar"))
            externalVectorHomes[{ni,i}]=prior.p;
          // Linear projection's activation read domains accept arbitrary
          // slices/base/bank. All pages can use the immutable C2C home; a
          // provisional bank-0 address is not an execution requirement.
          if(i==0 && !node.inputSlots[i].empty() &&
              llvm::all_of(node.inputSlots[i],[](const auto &slot) {
                auto projection=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(slot.op);
                return projection && projection.getKind()=="linear";
              }) && text(prior.p,"kind")=="fp16_pair_planar" && slices(prior.p).size()==2
              && text(prior.p,"hemisphere")=="both" && !prior.p.get("storage_shape"))
            externalVectorHomes[{ni,i}]=prior.p;
        }
    }
    // A returned graph argument has no FU producer. Bind its readback to a
    // real ingress allocation that externalLastUse retains until graph exit.
    std::map<I, Static> returnedInputs;
    for (I i : externalOutputs) {
      const auto &value = finals[i];
      if (!value.external()) continue;
      if (!value.sourceContiguous || (value.dtype != "bf16" && value.dtype != "f32" && value.dtype != "f16"))
        throw std::runtime_error("external result requires a contiguous floating-point input view");
      const auto planar = value.bytes() == 4 ? "fp32_quad_planar" : "fp16_pair_planar";
      for (const auto &entry : statics) {
        const auto &binding = entry.second;
        const auto &src = inputs.at(binding.index);
        if (src.constant == value.constant && src.sourceContiguous &&
            src.sourceOffset == value.sourceOffset && src.shape == value.shape &&
            src.dtype == value.dtype && text(binding.p,"kind") == planar &&
            slices(binding.p).size() == size_t(value.bytes()) && !binding.p.get("storage_shape") &&
            !field(binding.p,"bank_tile_rows")) {
          returnedInputs.emplace(i,binding);
          break;
        }
      }
      if (!returnedInputs.count(i)) {
        const I lanes = s.target.memory().bytes_per_word;
        const I width = value.shape.back();
        const I rows = value.size() / width * ((width + lanes - 1) / lanes);
        auto home = s.placement(planar,range(value.bytes()),"west",1,0,rows);
        returnedInputs.emplace(i,input(value,home,"returned_input"+std::to_string(i),
                                      true,I(planner.nodes.size()),{},false,false,true));
      }
    }
    if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: planning retained memory\n";
    // Immutable tile scales are ordinary planar C2C inputs. Reserve them
    // before activation/temporary planning so every consumer sees a stable row.
    // A scale table can serve several token stripes. Rank candidates against
    // every known activation home before allocating the one shared upload.
    auto scaleTable=[](mlir::DictionaryAttr cfg) {
      auto scales=cfg.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
      if(auto second=cfg.getAs<mlir::DenseF32ArrayAttr>("rhs_second_scales")) {
        if(!scales || second.size()*2!=scales.size() || !cfg.get("rhs_scale_split"))
          throw std::runtime_error("invalid secondary projection scales");
        llvm::SmallVector<float> table(scales.asArrayRef());
        table.append(second.asArrayRef().begin(),second.asArrayRef().end());
        return mlir::DenseF32ArrayAttr::get(cfg.getContext(),table);
      }
      return scales;
    };
    llvm::DenseMap<mlir::Attribute,V> scaleActivationSlices;
    for (I n:independentProjectionScales) {
      auto home=externalVectorHomes.find({n,0});
      auto incoming=overlapExternalBindings.find({n,0});
      if (home==externalVectorHomes.end() && incoming==overlapExternalBindings.end()) continue;
      auto placement=home!=externalVectorHomes.end()?home->second:incoming->second.p;
      auto op=llvm::cast<fc::tensor::ProjectionTaskOp>(planner.nodes[n].inputSlots[0][0].op);
      auto &ports=scaleActivationSlices[scaleTable(op.getConfig())];
      for (I slice:slices(placement))
        if (!llvm::is_contained(ports,slice)) ports.push_back(slice);
      // A following page can consume its scales while the previous page
      // is still reading its last activation stripe.
      const I group=planner.nodes[n].projectionWeightGroup;
      if(n>0 && group>=0 && planner.nodes[n-1].projectionWeightGroup>=0 &&
         planner.nodes[n-1].projectionWeightGroup!=group)
        for(I j=n-1;j>=0 && planner.nodes[j].projectionWeightGroup==planner.nodes[n-1].projectionWeightGroup;--j)
          if(auto previous=externalVectorHomes.find({j,0});previous!=externalVectorHomes.end())
            for(I slice:slices(previous->second))
              if(!llvm::is_contained(ports,slice))ports.push_back(slice);
    }
    // Keep a single upload for an immutable table reused across stripes.
    // On interleaved projections, adjacent tables can share a planar C2C
    // binding. Only the upload is shared: each IW port reads its own
    // subrange, in exactly the original K and N order.
    struct ScaleRange {
      mlir::DenseF32ArrayAttr values;
      std::string name;
      std::vector<fc::tensor::ProjectionTaskOp> users;
      bool fuse;
      I groups;
    };
    std::vector<ScaleRange> tables;
    llvm::DenseMap<mlir::Attribute,size_t> tableIndex,wideTableIndex;
    I previousScaleNode=-1;
    for (auto &node : planner.nodes) if (node.module)
      for (auto op : node.function.getOps<fc::tensor::ProjectionTaskOp>()) {
        auto scales=scaleTable(op.getConfig());
        const auto element=op.getWeight().getType().getElementType();
        // E8M0 powers of two are exact on the existing BF16 parameter
        // port. Weight bytes remain E4M3FN through the native MXM load.
        if(!scales || (!element.isInteger(8) && !llvm::isa<mlir::Float8E4M3FNType>(element))) continue;
        // When a resident panel crosses the stop the next Parameter
        // can coincide with its last activation stripe. Include every
        // projection, even those consuming an internal activation.
        if(planner.pipelinedColumns && planner.independentHalfScales) {
          // Mirrored ingress panels have individual C2C bindings. Account
          // for their real activation ports, also across a page cut.
          if(planner.directColumnRows) {
            auto &ports=scaleActivationSlices[scales];
            for(I reader:{I(&node-planner.nodes.data()),previousScaleNode}) {
              if(reader<0 || planner.nodes[reader].inputs.empty())continue;
              const auto &activation=planner.nodes[reader].inputs.front();
              if(activation.external())continue;
              for(auto source:activation.refs.producers()) {
                auto home=cache.find(source);
                if(home==cache.end() || !isLongProjectionIngress(source))continue;
                for(I id:slices(home->second))
                  if(!llvm::is_contained(ports,id))ports.push_back(id);
              }
            }
          }
          if(previousScaleNode>=0)
            if(auto prev=externalVectorHomes.find({previousScaleNode,0});prev!=externalVectorHomes.end()) {
              auto &ports=scaleActivationSlices[scales];
              for(I slice:slices(prev->second))
                if(!llvm::is_contained(ports,slice))ports.push_back(slice);
            }
          previousScaleNode=&node-&planner.nodes.front();
        }
        // A parameter row has one BF16 scale per K lane. Feed the shift
        // loader in descending N, keeping the logical grid in the IR.
        const I groups=element.isInteger(8)?1:s.target.throughput().mxm_rows/32;
        auto key=scales;
        if (groups>1) {
          const I k=op.getWeight().getType().getDimSize(0)/32;
          if (!k || k%groups || scales.size()%(k*groups))
            throw std::runtime_error("invalid physical FP8 scale grid");
          llvm::SmallVector<float> packed;
          for (I n=0;n<scales.size()/k;n+=groups)
            for (I col=0;col<k;col+=groups)
              for (I row=n+groups;row>n;--row) {
                auto part=scales.asArrayRef().slice((row-1)*k+col,groups);
                packed.append(part.begin(),part.end());
              }
          scales=mlir::DenseF32ArrayAttr::get(scales.getContext(),packed);
          for(I slice:scaleActivationSlices.lookup(key))
            if(!llvm::is_contained(scaleActivationSlices[scales],slice))
              scaleActivationSlices[scales].push_back(slice);
        }
        auto [pos,inserted]=(groups>1?wideTableIndex:tableIndex).try_emplace(scales,tables.size());
        // During a resident K handoff the next scale is read while the
        // previous page is still streaming activations. Allocate the table
        // against every active port, even across table packing boundaries.
        const bool fuse=element.isInteger(8) && op.getConfig().get("acc_reduction") &&
            (op.getConfig().contains("resident_k_chain") ||
             (planner.packActivationScales && op.getConfig().get("resident_activation_overlap")));
        if(inserted)tables.push_back({scales,node.name+".w8_scales",{},fuse,groups});
        auto &range=tables[pos->second];
        range.fuse &= fuse;
        range.users.push_back(op);
      }
    // A mixed output wave opens the narrow band before the last full
    // band. Keep its immutable scale allocations independent of that
    // execution order so they do not fragment earlier attention panels.
    // Move the complete range (values, binding name and readers) together.
    auto orderOutputScales=[&] {
      if(!planner.groupedOutputPipeline)return;
      const I count=2*s.target.throughput().mxm_accumulator_blocks+2;
      if(count<=2 || I(planner.nodes.size())<count || I(tables.size())<count)return;
      V wave;
      for(I i=I(planner.nodes.size())-count;i<I(planner.nodes.size());++i)wave.push_back(i);
      if(!groupedOutputChains(planner,wave,false))return;
      const size_t first=tables.size()-count;
      for(I i=0;i<count;++i) {
        auto &range=tables[first+i];
        auto ops=planner.nodes[wave[i]].function.getOps<fc::tensor::ProjectionTaskOp>();
        if(range.fuse || range.users.size()!=1 || range.users.front()!=*ops.begin())return;
      }
      // Full bands first, then ascending K, preserving N order for ties.
      auto key=[](const ScaleRange &range) {
        auto op=range.users.front();
        auto cfg=op.getConfig();
        auto acc=cfg.getAs<mlir::DictionaryAttr>("acc_reduction");
        return std::make_pair(-cfg.getAs<mlir::IntegerAttr>("n").getInt(),
                              acc.getAs<mlir::IntegerAttr>("first_k").getInt());
      };
      std::stable_sort(tables.begin()+first,tables.end(),
          [&](const ScaleRange &a,const ScaleRange &b){return key(a)<key(b);});
    };
    orderOutputScales();
    // A narrow projection may later share a physical panel with an
    // independent narrow projection. Its scale reads can then overlap the
    // other projection's activation train. Prefer queues outside the union
    // of real ingress homes, including those from nonadjacent K chains.
    // concurrentReadSlices only changes allocation order. The final
    // interleaver must still prove both complete physical port calendars.
    const I panelWidth=2*s.target.memory().bytes_per_word;
    const auto narrowChain=[&](const ScaleRange &range) {
      return planner.directColumnRows && planner.pipelinedColumns &&
             planner.independentHalfScales && llvm::any_of(range.users,[&](fc::tensor::ProjectionTaskOp task) {
        auto n=task.getConfig().getAs<mlir::IntegerAttr>("n");
        auto m=task.getConfig().getAs<mlir::IntegerAttr>("m");
        return n && n.getInt()==panelWidth && m && m.getInt()>panelWidth/2 &&
               task.getConfig().contains("acc_reduction") &&
               task.getWeight().getType().getElementType().isInteger(8);
      });
    };
    V panelActivations;
    for(const auto &r:scaleActivationSlices)
      for(I slice:r.second)
        if(!llvm::is_contained(panelActivations,slice))panelActivations.push_back(slice);
    for (size_t first=0;first<tables.size();) {
      const I word=s.target.memory().bytes_per_word;
      I rows=tables[first].values.size()/tables[first].groups;
      size_t end=first+1;
      // Limit contiguous reservations so a group does not monopolize a
      // bank. Exclude the union of all concurrent activation read ports.
      const I limit=s.target.memory().words_per_bank/4;
      while(tables[first].fuse && end<tables.size() && tables[end].fuse &&
            rows+tables[end].values.size()<=limit)rows+=tables[end++].values.size();
      Tensor table;
      table.shape={rows,word}; table.dtype="bf16"; table.constant=100001;
      table.data.resize(rows*word*2);
      V ports;
      I row=0;
      for(size_t i=first;i<end;++i) {
        if(narrowChain(tables[i]))
          for(I slice:panelActivations)
            if(!llvm::is_contained(ports,slice))ports.push_back(slice);
        if(llvm::any_of(tables[i].users,[](auto op) {return op.getConfig().contains("resident_k_chain");}))
          for(const auto &item:scaleActivationSlices)
            for(I slice:item.second)if(!llvm::is_contained(ports,slice))ports.push_back(slice);
        for(I slice:scaleActivationSlices.lookup(tables[i].values))
          if(!llvm::is_contained(ports,slice))ports.push_back(slice);
        const I groups=tables[i].groups;
        if (word%groups) throw std::runtime_error("scale word width mismatch");
        for(float scale:tables[i].values.asArrayRef()) {
          if(!std::isfinite(scale) || scale<=0)throw std::runtime_error("invalid native block scale");
          const auto bits=ftlpu::Bf16::from_float(scale).bits();
          for(I lane=0;lane<word/groups;++lane)
            std::memcpy(table.data.data()+2*(row*(word/groups)+lane),&bits,2);
          ++row;
        }
      }
      auto proto=s.placement("fp16_pair_planar",range(2),"both",1,0,rows);
      auto home=input(table,proto,tables[first].name,true,I(planner.nodes.size()),
                      {},false,true,false,false,ports).p;
      row=0;
      for(size_t i=first;i<end;++i) {
        const I count=tables[i].values.size()/tables[i].groups;
        auto view=count==rows ? home : s.change(home,J{{"base_row",field(home,"base_row")+row},
                                                       {"instruction_count",count}});
        for(auto op:tables[i].users) {
          mlir::NamedAttrList cfg(op.getConfig());
          cfg.set("w8_scale_home",view);
          op->setAttr("config",cfg.getDictionary(&s.context));
        }
        row+=count;
      }
      first=end;
    }
    // The later input binding is a physical decision, reconstructed on
    // every Plan replay before comparing any supplied Tensor program.
    for(auto &n:planner.nodes)if(n.function) {
      n.function->removeAttr("ftlpu.split_half_rhs");
      n.function->removeAttr("ftlpu.projected_row_lhs");
      n.function->removeAttr("ftlpu.projected_row_rhs");
      n.function->removeAttr("ftlpu.retained_row_rhs");
      n.function->removeAttr("ftlpu.retained_row_lhs");
    }
    planMemory();
    for(auto &n:planner.nodes)if(n.function) {
      n.function->removeAttr("ftlpu.peer_receive_halves");
      n.function->removeAttr("ftlpu.split_seed_write");
      n.function->removeAttr("ftlpu.split_seed_read");
    }
    std::set<I> deferredPeerColumns;
    for(I i=0;i<I(planner.nodes.size());++i) {
      auto &n=planner.nodes[i];
      if(n.function)n.function->removeAttr("ftlpu.split_peer_rhs");
      if(i>=2 && n.preferSplitPeerRhs && bindSplitPeerRhs(i))
        deferredPeerColumns.insert(i-2);
    }
    for (const auto &[ni,region]:localSumRhs) {
      const auto &n=planner.nodes.at(ni);
      const auto r=n.inputs[0].refs.front();
      if (n.in[0]!=cache.at({r.node,r.output}) || n.in[1]!=localRowSumView(ni,1) ||
          overlap(n.in[0],n.in[1]) || retainedOutputHomes.count(region.source))
        throw GraphSramAllocationFailure("return to planning: local sum source changed at "+n.name);
      for (I arg=0;arg<2;++arg)
        if (!n.stagedInputs.at(arg) || n.inputSlots.at(arg).empty() ||
            llvm::any_of(n.inputSlots.at(arg),[&](const auto &slot){
              return !slot.op || slot.get()!=n.in.at(arg);
            }) || overlap(n.in.at(arg),n.out.at(0)))
          throw GraphSramAllocationFailure("return to planning: local sum port changed at "+n.name);
    }
    for (const auto &[port,region]:pageSumReads) {
      const auto [ni,arg,group]=port;
      const auto &n=planner.nodes.at(ni);
      if (n.pairedPageSum) continue;
      if (group!=0 || !n.stagedInputs.at(arg) || n.in.at(arg)!=localRowSumView(ni,arg) ||
          n.inputSlots.at(arg).empty() || llvm::any_of(n.inputSlots.at(arg),[&](const auto &slot){
            return !slot.op || slot.get()!=n.in.at(arg);
          }) ||
          overlap(n.in.at(0),n.in.at(1)) || overlap(n.in.at(arg),n.out.at(0)))
        throw GraphSramAllocationFailure("return to planning: lost local sum read at "+n.name);
    }
    for (const auto &[port,read]:serialMatrixReads) {
      const auto &node=planner.nodes[port.first];
      if (!node.stagedInputs[port.second])
        throw GraphSramAllocationFailure("cannot retain "+read.contract+" at "+node.name+
            " operand "+std::to_string(port.second)+" on its producer MEM queue");
      for (I other=0;other<I(node.in.size());++other)
        if (separatePlanarPorts(node,port.second,other) && overlap(node.in[port.second],node.in[other]))
          throw GraphSramAllocationFailure("simultaneous planned reads share a MEM ICU at "+node.name);
    }
    for (const auto &[port,previous]:flashKvPreparation) {
      const auto &n=planner.nodes[port.first];
      if (previous>=0 && n.in[port.second]!=planner.nodes[previous].in[port.second])
        throw GraphSramAllocationFailure("resident Flash K/V port changed binding at "+n.name+
            " input "+std::to_string(port.second));
    }
    for (const auto &[port,handoff]:planarHandoffs) {
      const auto &node=planner.nodes[port.first];
      if (node.inputs[port.second].dtype!="f32") continue;
      if (!node.stagedInputs[port.second] ||
          node.in[port.second]!=withPlanarRead(cache.at(handoff.source),handoff.view))
        throw GraphSramAllocationFailure("cannot realize saved FP32 word view at "+node.name);
      for (I j=0;j<I(node.in.size());++j)
        if (separatePlanarPorts(node,port.second,j) && overlap(node.in[port.second],node.in[j]))
          throw GraphSramAllocationFailure("simultaneous FP32 reads share a MEM ICU at "+node.name);
    }
    for (const auto &[port,source]:independentMatrixPorts) {
      const auto &n=planner.nodes[port.first];
      if (!n.stagedInputs.at(port.second) || n.in.at(port.second)!=cache.at(source))
        throw GraphSramAllocationFailure("contraction lost its planned direct MEM input at "+n.name+
            " operand "+std::to_string(port.second)+"; replan its simultaneous reads");
    }
    for (const auto &[key, required] : constrainedHomes) {
      auto home=cache.at(key);
      if (text(home,"kind")!=required.first || text(home,"hemisphere")!=required.second)
        throw GraphSramAllocationFailure("cannot bind "+planner.nodes[key.first].name+" result "+
            std::to_string(key.second)+" to the planned "+required.first+" layout on "+required.second+
            "; placed "+text(home,"kind")+" on "+text(home,"hemisphere"));
    }
    // Check read-port conflicts before publishing a physical Tensor.
    auto handoffReport=reportPlanarHandoffs();
    bindPublicOutputs(returnedInputs);
    for(I index:terminalBands) {
      if(!localPageExports.count(index))
        throw GraphSramAllocationFailure("separate output bands need complete owner-specific reads");
      planner.nodes[index].function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
    }
    peerRelayBindings=bindPeerRelays();
    return boundTensorGraph(zeroP,returnedInputs,deferredPeerColumns,handoffReport);
  }
