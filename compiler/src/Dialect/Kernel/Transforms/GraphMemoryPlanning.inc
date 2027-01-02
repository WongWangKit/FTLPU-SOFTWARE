// Linker methods for the physical binding stage.
  void planMemory() {
    // A shared unary result may feed a second, later whole RHS.
    // Tentatively hold its three extra queues, but retain the usual
    // assembly unless both readers can use the exact original homes.
    // Input 0 is a single, complete local BF16 column pair. Input 1 can
    // be an FP32 value also read by the preceding unary operation.
    std::map<I,Key> delayedRows;
    // An FP32 binary result split in two can be the whole RHS of a
    // four-head binary reader. Keep the second half through the intervening
    // left producer. The actual bypass requires the final physical bindings.
    std::map<I,I> delayedHalves;
    auto halfReader=[&](I writer) -> I {
      const I end=writer+2;
      if(end>=I(planner.nodes.size()))return -1;
      const Key key{writer,0};
      auto &src=planner.nodes[writer], &dst=planner.nodes[end];
      if(src.inputs.size()!=2 || src.outputs.size()!=1 || src.replicateColumns ||
         src.pairedColumnReader<0 || src.projectionPageSum || src.materializedView ||
         src.outputs[0].dtype!="f32" || src.outputs[0].shape.size()!=2 ||
         !src.outputs[0].shape[0] || src.outputs[0].shape[0]%4 ||
         publicTileSources.count(key) || retainedOutputHomes.count(key) ||
         !last.count(key) || last.at(key)!=end || !consumersByValue.count(key) ||
         consumersByValue.at(key)!=V{end} || !directPeerPorts.count({end,1}) ||
         !tileReaders.count(key) || tileReaders.at(key).size()!=1 ||
         dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
         dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.projectionPageSum || dst.materializedView)return -1;
      for(I i=writer;i<=end;++i) {
        const auto &n=planner.nodes[i];
        if(!n.function || n.parallel>=0 || n.activationWindow>=0 || n.deviceTaskDrain ||
           n.function->hasAttr("ftlpu.imem_drain_after"))return -1;
      }
      auto left=dst.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
      auto a=src.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      auto b=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!left || left.getInt()!=0 || !a || !b || a.size()!=3 || b.size()!=9 ||
         !llvm::all_of(a.asArrayRef(),[](I x){return x==4;}) ||
         !llvm::all_of(b.asArrayRef(),[](I x){return x==4;}))return -1;
      const auto &x=dst.inputs[1];
      if(x.external() || x.dtype!="f32" || x.shape!=src.outputs[0].shape ||
         x.refs.empty())return -1;
      const auto ref=x.refs.front();
      return ref.node==writer && ref.output==0 && ref.index==0 &&
             x.refs.isWholeProducer(ref,x.size()) ? end : -1;
    };
    auto localPairReader=[&](I writer) -> I {
      const Key key{writer,0};
      auto &src=planner.nodes.at(writer);
      if(!src.function || src.outputs.size()!=1 || src.inputs.size()!=1 ||
         src.outputs[0].dtype!="bf16" || src.replicateColumns ||
         src.outputs[0].shape.size()!=2 || src.outputs[0].shape[0]%4 ||
         src.parallel>=0 || src.activationWindow>=0 ||
         retainedOutputHomes.count(key) || !last.count(key))return -1;
      auto written=src.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!written || written.size()!=6 || !consumersByValue.count(key))return -1;
      for(I k:{1,3,5})if(written.asArrayRef()[k]!=2)return -1;
      const I user=last.at(key);
      const Key port{user,0};
      auto it=localColumnInputs.find(port);
      if(user<=writer || user>=I(planner.nodes.size()) || it==localColumnInputs.end() ||
         it->second!=key || !directPeerPorts.count(port) ||
         consumersByValue.at(key)!=V{user})return -1;
      auto &dst=planner.nodes.at(user);
      if(!dst.function || dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.inputs[1].dtype!="bf16" || dst.inputs[1].shape!=src.outputs[0].shape ||
         dst.parallel>=0 || dst.activationWindow>=0 ||
         dst.function->hasAttr("ftlpu.previous_row_chain_input"))return -1;
      auto vec=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!vec || vec.size()!=9)return -1;
      for(I h:{0,3,6})
        if(vec.asArrayRef()[h]!=2 || vec.asArrayRef()[h+1]!=2 ||
           vec.asArrayRef()[h+2]!=4)return -1;
      for(I i=writer;i<user;++i) {
        auto &n=planner.nodes[i];
        if(n.deviceTaskDrain || (n.function && n.function->hasAttr("ftlpu.imem_drain_after")))return -1;
      }
      return user;
    };
    auto secondRowReader=[&](I writer) -> I {
      auto &src=planner.nodes.at(writer);
      const Key key{writer,0};
      if(!src.function || !src.function->hasAttr("ftlpu.share_row_chain_output") ||
         src.outputs.size()!=1 || src.replicateColumns || src.inputs.size()!=1 ||
         src.pairedColumnReader<0 || src.outputs[0].dtype!="f32" ||
         src.outputs[0].shape.size()!=2 || src.outputs[0].shape[0]%4 ||
         publicTileSources.count(key) || retainedOutputHomes.count(key) ||
         !last.count(key) || !consumersByValue.count(key))return -1;
      const I end=last.at(key);
      if(end<=writer+1 || end>=I(planner.nodes.size()) ||
         consumersByValue.at(key)!=V{writer+1,end} ||
         !directPeerPorts.count({writer+1,0}) || !directPeerPorts.count({end,1}))return -1;
      auto &dst=planner.nodes.at(end);
      if(!dst.function || dst.inputs.size()!=2 || dst.outputs.size()!=1 ||
         dst.outputs[0].dtype!="f32" || dst.outputs[0].shape!=src.outputs[0].shape ||
         dst.pairedColumnReader!=(src.pairedColumnReader^1) ||
         dst.function->hasAttr("ftlpu.previous_row_chain_input") ||
         dst.function->hasAttr("ftlpu.subdivide_row_chains") ||
         dst.function->hasAttr("ftlpu.stream_quarter_pairs"))return -1;
      auto planes=dst.function->getAttrOfType<mlir::DenseI64ArrayAttr>("ftlpu.row_chain_planes");
      if(!planes || planes.size()!=9)return -1;
      for(I i:{1,4,7})if(planes.asArrayRef()[i]!=4)return -1;
      for(I i=writer;i<end;++i)
        if(planner.nodes[i].deviceTaskDrain || planner.nodes[i].parallel>=0 ||
           (planner.nodes[i].activationWindow>=0 &&
            (i!=writer || !closesSplitWindow(planner,i))) || !planner.nodes[i].function ||
           planner.nodes[i].function->hasAttr("ftlpu.imem_drain_after"))return -1;
      return end;
    };
    indexIndependentPorts();
    reserveAttentionInitializers();
    std::set<I> residentFamilies;
    std::map<I,mlir::DictionaryAttr> residentHomes;
    for(auto &n:planner.nodes)if(n.module && n.projectionPageFamily>=0)
      for(auto op:n.function.getOps<fc::tensor::ProjectionTaskOp>())
        if(auto flag=op.getConfig().getAs<mlir::BoolAttr>("projection_consumer_overlap");flag && flag.getValue())
          residentFamilies.insert(n.projectionPageFamily);
    I joined = 0;
    for (I ni = 0; ni < I(planner.nodes.size()); ++ni) {
      auto &node = planner.nodes[ni];
      if(std::getenv("FTLPU_GRAPH_PROGRESS"))llvm::errs()<<"graph: memory "<<ni<<" "<<node.name<<"\n";
      I first = ni;
      if(node.planarBf16Product) first=wideCandidateFirst(ni);
      if(node.projectionSolvePeer>=0)first=std::min(first,node.projectionSolvePeer);
      if(node.projectionConvGroup>=0)first=std::min(first,node.projectionConvGroup);
      if (node.parallel >= 0)
        while (first > 0 && planner.nodes[first - 1].parallel == node.parallel)
          --first;
      for (auto it = live.begin(); it != live.end();)
        if (last.count(it->first) && last.at(it->first) < first) {
          if(weightPingPong && planner.quarterFifoPanels)
            retiredCaptureHomes.emplace_back(last.at(it->first),it->second);
          it = live.erase(it);
        }
        else
          ++it;
      if (!node.module) {
        requireGraphNativeReadPorts(ni);
        if (node.planarBf16Product) { planWideBf16Product(ni); continue; }
        if (node.videoGather) { planVideoGather(ni); continue; }
        if (node.gatheredFifo) { planGatheredFifo(ni); continue; }
        if (node.planarRotaryDim) { planPlanarRotary(ni); continue; }
        if (node.projectionBias) { planProjectionBias(ni); continue; }
        if (node.pairedPageSum) { planPairedProjectionSum(ni); continue; }
        if (node.planarNormEpsilon > 0) { planPlanarRmsNorm(ni); continue; }
        if (node.inputs[0].external()) live[{ni,0}] = cache.at({ni,0});
        else if(node.mirroredJoin) {
          auto otherQueues=mirroredJoinQueues(ni);
          if(planner.channelAffine && factorWordExpansion(node)) {
            for(auto consumer:consumersByValue.at({ni,0})) {
              const auto &use=planner.nodes[consumer];
              for(I j=0;j<I(use.inputs.size());++j) {
                if(auto it=externalVectorHomes.find({consumer,j});it!=externalVectorHomes.end())
                  otherQueues.push_back(it->second);
                if(use.inputs[j].refs.empty())continue;
                auto r=use.inputs[j].refs.front();
                if(auto p=cache.find({r.node,r.output});p!=cache.end())otherQueues.push_back(p->second);
              }
            }
          }
          if(windowOwner.count(ni)) {
            const auto &window=pairedWindows.at(windowOwner.at(ni));
            for(auto home:windowHomes.at(window.cast))otherQueues.push_back(home);
          }
          auto port=graphNativeReadPorts.find({ni,0});
          if (port!=graphNativeReadPorts.end() && port->second=="gather_unique_matrix_rows") {
            auto geometry=matrixJoinReadViews.at({ni,0});
            auto wrapped=s.b.getDictionaryAttr({s.b.getNamedAttr("planar_read",geometry)});
            bindCompactMxmRows(ni,otherQueues,*fc::analysis::decodePlanarRead(wrapped));
          } else if (auto selected=matrixJoinReadViews.find({ni,0}); selected!=matrixJoinReadViews.end()) {
            if (!planDirectPlanarJoin(ni,otherQueues) || cache.at({ni,0}).get("planar_read")!=selected->second)
              throw GraphSramAllocationFailure("cannot bind saved matrix column view at "+node.name+": "+node.viewReason);
          } else if (port!=graphNativeReadPorts.end() && port->second=="read_mirrored_region_view") {
            if (!planDirectPlanarJoin(ni,otherQueues))
              throw GraphSramAllocationFailure("cannot retain planned mirrored region at "+node.name+": "+node.viewReason);
          } else if (port!=graphNativeReadPorts.end() && port->second=="stream_transpose_words") {
            if (!planStreamingMatmulLhs(ni,otherQueues))
              throw GraphSramAllocationFailure("cannot bind the planned VXM to SXM transpose at "+node.name);
          } else if (port!=graphNativeReadPorts.end() && port->second=="gather_compact_mirrored_region") {
            allocateMatmulJoin(ni,otherQueues);
            node.viewReason="consumer_requires_materialized_layout";
          } else if (port!=graphNativeReadPorts.end() &&
                     (port->second=="gather_mirrored_fifo_tiles" || port->second=="gather_paired_fifo_rows")) {
            node.fifoLocalRows=port->second=="gather_paired_fifo_rows";
            auto exclusions=sharedReadExclusions({ni,0},otherQueues);
            for(auto key:node.inputs[0].refs.producers())exclusions.push_back(cache.at(key));
            allocateMatmulJoin(ni,exclusions);
            node.fifoTileTrain=true;
            node.viewReason="independent_fifo_transpose_queues";
          } else if (joinedRegions.count({ni,0})) {
            allocateMatmulJoin(ni,sharedReadExclusions({ni,0},otherQueues));
            node.viewReason="planned_mirrored_word_assembly";
          } else if(!planStreamingMatmulLhs(ni,otherQueues) && !planDirectPlanarJoin(ni,otherQueues) && !planCompactPlanarJoin(ni,otherQueues) && !planDistributedMatmulLhs(ni,otherQueues))
            allocateMatmulJoin(ni,otherQueues);
        }
        else {
          const Key key{ni,0};
          auto saved=joinedRegions.find(key);
          const auto side=saved==joinedRegions.end() ? (joined%2 ? "east" : "west") : saved->second.second;
          ++joined;
          allocate(key,node.outputs[0],side);
        }
        continue;
      }
      node.stagedInputs.assign(node.inputs.size(), false);
      if(residentFamilies.count(node.projectionPageFamily) && node.inputs[0].external()) {
        const I family=node.projectionPageFamily;
        if(!residentHomes.count(family)) {
          std::vector<mlir::DictionaryAttr> busy;
          I end=ni;
          for(I pi=ni;pi<I(planner.nodes.size());++pi) {
            auto &page=planner.nodes[pi];
            if(page.projectionPageFamily!=family)continue;
            end=pi;busy.push_back(page.in[1]);
            reserveProjectionConvQueues(pi,busy);
            for(I ci=pi+1;ci<I(planner.nodes.size()) && planner.nodes[ci].projectionConvGroup==pi;++ci)
              end=ci;
          }
          const Key inputKey{ni,-200};last[inputKey]=end;
          residentHomes[family]=allocate(inputKey,node.inputs[0],"both",1,node.in[0],busy);
        }
        node.residentProjectionInput=true;
        node.in[0]=residentHomes.at(family);
        for(auto &slot:node.inputSlots[0])slot.set(node.in[0]);
      } else if(node.projectionVectorMember && node.projectionConvGroup==ni) {
        std::vector<mlir::DictionaryAttr> busy;
        reserveProjectionConvQueues(ni,busy);
        busy.push_back(node.in[1]);
        const Key inputKey{ni,-200};
        I end=ni;
        while(end+1<I(planner.nodes.size()) && planner.nodes[end+1].projectionConvGroup==ni)++end;
        last[inputKey]=end;
        auto home=allocate(inputKey,node.inputs[0],"both",1,node.in[0],busy);
        node.in[0]=home;
        for(auto &slot:node.inputSlots[0])slot.set(home);
      }
      for (I idx=0;idx<I(node.inputs.size());++idx) {
        // This activation has a queue-exclusive home for the whole concurrent
        // group. Ordinary producer aliases would bypass that reservation.
        if(idx==0 && (node.residentProjectionInput ||
            (node.projectionVectorMember && node.projectionConvGroup==ni)))continue;
        auto home=externalVectorHomes.find({ni,idx});
        if(home==externalVectorHomes.end()) continue;
        node.in[idx]=home->second;
        for(auto &slot:node.inputSlots[idx]) slot.set(home->second);
        node.stagedInputs[idx]=true;
      }
      if (node.recurrent) {
        node.in[5] = recurrentStates.at(ni);
        if (auto read=serialMatrixReads.find({ni,5}); read!=serialMatrixReads.end() &&
            read->second.contract=="read_serial_identity") {
          const auto source=node.inputs[5].refs.front();
          if (cache.at({source.node,source.output})!=node.in[5])
            throw GraphSramAllocationFailure("saved GDN State producer changed home at "+node.name);
          node.stagedInputs[5]=true;
        }
        for (auto &slot : node.inputSlots[5])
          slot.set(node.in[5]);
      }
      // The FP32 update drains to the opposite side. An explicit RNE
      // conversion drains back to the original side.
      // Use it only if that drain and both direct inputs satisfy the Plan.
      const auto savedDrain=constrainedHomes.find({ni,0});
      if (boundPackedUpdates.count(ni)) {
        if (!planNativePackedUpdate(node))
          throw GraphSramAllocationFailure("cannot bind planned local packed update at "+node.name);
        const auto sides=node.out[0].getAs<mlir::ArrayAttr>("partition_row_sides");
        if (!sides || !std::equal(sides.begin(),sides.end(),packedResultSides.at(ni).begin(),packedResultSides.at(ni).end(),
            [](mlir::Attribute a,I v){return llvm::cast<mlir::IntegerAttr>(a).getInt()==v;}))
          throw GraphSramAllocationFailure("packed update drain disagrees with planned row ownership at "+node.name);
      } else if ((savedDrain==constrainedHomes.end() ||
           savedDrain->second==std::make_pair(std::string("token_partition_planar"),std::string("both"))) &&
          !explicitGathers.count({ni,0}) && !explicitGathers.count({ni,1}))
        planNativePackedUpdate(node);
      if (node.function->hasAttr("native_packed_update_lhs") &&
          node.outputs[0].dtype=="bf16" && planner.policies.get("ftlpu.vxm_rne_boundaries")) {
        Tensor temp;
        temp.shape={node.outputs[0].shape[0]/2,node.outputs[0].shape[1]};
        temp.dtype="f32";
        const I count=packedChains.count(ni)?packedChains.at(ni).count:1;
        temp.shape[1]/=count;
        llvm::SmallVector<mlir::Attribute> buffers;
        if(count>1)for(auto home:scaleCoefficients.at(ni))node.workspaces.push_back(home);
        for(I c=0;c<count;++c) {
          const Key scratch{ni,-17-c};
          last[scratch]=ni;
          auto placement=allocate(scratch,temp,"both",1,{},node.workspaces);
          node.workspaces.push_back(placement);
          buffers.push_back(placement);
        }
        node.function->setAttr("native_packed_rne_scratch",buffers.front());
        if(count>1) {
          node.function->setAttr("native_scale_scratch",s.b.getArrayAttr(buffers));
          llvm::SmallVector<mlir::Attribute> coeff;
          for(auto h:scaleCoefficients.at(ni))coeff.push_back(h);
          node.function->setAttr("native_scale_coefficients",s.b.getArrayAttr(coeff));
        }
      }
      const auto materializationPlacements = node.in;
      if(windowOwner.count(ni)) {
        const auto &window=pairedWindows.at(windowOwner.at(ni));
        llvm::SmallVector<mlir::Attribute> sources;
        if(ni==window.scale) {
          for(auto key:window.scores)sources.push_back(cache.at(key));
          node.stagedInputs[0]=true;
          node.accessPlans.push_back(J{{"input",0},{"decision","direct_local_score_stripes"},
                                      {"stripes",I(sources.size())}});
        } else if(ni!=window.peak) {
          const I parent=ni==window.maximum || ni==window.shifted?window.scale:window.shifted;
          for(auto h:windowHomes.at(parent))sources.push_back(h);
        }
        if(!sources.empty())node.function->setAttr("window_reads",s.b.getArrayAttr(sources));
        const auto ports=windowPort(ni);
        if(ni==window.scale)node.function->setAttr("window_scale_chains",ports.get("chains"));
        if(ports.get("max_inputs_per_issue"))
          node.function->setAttr("window_pair_max",s.b.getUnitAttr());
        if(ni==window.shifted)node.function->setAttr("window_peak_copy",windowHomes.at(window.peak).at(1));
      }
      bindLocalRowSum(ni);
      // Exact compatible edges are true aliases. Layout changes and tensor
      // views remain explicit transports at the consumer, never an archive.
      for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
        auto &value = node.inputs[idx];
        if(node.stagedInputs[idx]) continue;
        if (node.recurrent && idx == 5)
          continue;
        if (value.refs.empty())
          continue;
        auto firstRef = value.refs[0];
        if (auto read=contiguousRowReads.find({ni,idx});read!=contiguousRowReads.end()) {
          auto home=cache.at(read->second.first);
          if (text(home,"kind")!=text(node.in[idx],"kind") || text(home,"hemisphere")!="both" ||
              home.get("storage_offset") || home.get("storage_shape") || home.get("planar_read"))
            throw GraphSramAllocationFailure("contiguous VXM rows need a mirrored planar producer at "+node.name);
          node.in[idx]=s.change(home,J{{"base_row",field(home,"base_row")+read->second.second},
                                      {"instruction_count",value.shape[0]}});
          for (auto &slot:node.inputSlots[idx]) slot.set(node.in[idx]);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (explicitGathers.count({ni,idx})) continue;
        if (auto selected=serialMatrixReads.find({ni,idx}); selected!=serialMatrixReads.end()) {
          const auto &contract=selected->second.contract;
          const auto home=cache.at({firstRef.node,firstRef.output});
          if (contract=="read_sibling_projection_word") {
            const I w=s.target.memory().bytes_per_word;
            const I rows=value.shape.at(0);
            const auto planes=slices(home);
            const I group=firstRef.index/(2*w);
            const I row=field(home,"base_row")+group*rows;
            if(node.inputs.size()!=2 || !planner.localColumnPair(node.inputs[0],node.inputs[1]) ||
               (rows!=w && (!planner.columnPipeline || !planner.independentHalfScales ||
                !fc::target::NativeProjectionTiming::supportsLongSweep(s.target,rows))) ||
               text(home,"kind")!="fp16_hemisphere_pair_planar" || text(home,"hemisphere")!="both" ||
               field(home,"bank_tile_rows")!=rows || field(home,"instruction_count")!=2*rows ||
               field(home,"address_stride")!=1 || planes.size()!=2 || planes[1]!=planes[0]+1 ||
               group!=1-idx || row<0 || row+rows>s.target.memory().words_per_bank)
              {
                std::string reason;
                llvm::raw_string_ostream os(reason);
                os<<"invalid local sibling MXM word at "<<node.name<<" operand "<<idx
                  <<" word "<<firstRef.index/w<<" layout "<<home;
                throw GraphSramAllocationFailure(os.str());
              }
            const auto side=(firstRef.index/w)%2?"west":"east";
            auto view=s.placement("fp16_pair_planar",planes,side,field(home,"bank")^group,row,rows);
            node.in[idx]=view;
            for(auto &slot:node.inputSlots[idx])slot.set(view);
            node.stagedInputs[idx]=true;
          } else if (contract=="read_mxm_weight_columns") {
            if (!planMxmWeightColumns(ni,idx)) {
              std::string detail;
              llvm::raw_string_ostream os(detail);
              os<<" weight="<<home<<" activation="<<node.in[0]<<" output="<<node.out[0];
              throw GraphSramAllocationFailure("cannot bind the planned column-major MXM weight read at "+node.name+os.str());
            }
            if (node.in[idx].get("planar_read")!=selected->second.relativeWords)
              throw GraphSramAllocationFailure("bound MXM column view differs from saved Plan at "+node.name);
          } else if (contract=="read_serial_identity" || contract=="read_mirrored_solve_matrix") {
            const auto required=contract=="read_serial_identity"?text(node.in[idx],"kind"):"fp32_quad_planar";
            const bool score=contract=="read_serial_identity" && idx==0 &&
                ((planner.columnFlash && planner.columnQK) || planner.panelSoftmaxColumns) &&
                node.inputs.size()==1 &&
                node.function && node.function->hasAttr("ftlpu.column_rows") &&
                planner.nodes[firstRef.node].planarBf16Product && required=="fp32_quad_planar" &&
                (text(home,"hemisphere")=="east" ||
                 (planner.panelSoftmaxColumns && text(home,"hemisphere")=="west")) &&
                wordPlaneCount(home)==4;
            if(score && planner.panelSoftmaxColumns) {
              const auto side=fixedDrainLayout({firstRef.node,firstRef.output}).second;
              if(side!=text(home,"hemisphere") || field(home,"instruction_count")!=value.shape[0] ||
                 field(home,"bank_tile_rows") || field(home,"address_stride",1)!=1 ||
                 field(home,"broadcast_row_repeat"))
                throw GraphSramAllocationFailure("panel score owner or bounds changed at "+node.name);
              node.function->setAttr("ftlpu.single_score_input",s.b.getUnitAttr());
            }
            if (text(home,"kind")!=required || (!score && text(home,"hemisphere")!="both") ||
                (contract=="read_mirrored_solve_matrix" && wordPlaneCount(home)!=4) ||
                home.get("storage_offset") || home.get("storage_shape") || home.get("planar_read"))
              throw GraphSramAllocationFailure("planned identity view lost its native layout at "+node.name);
            node.in[idx]=home;
            for (auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
          } else if (contract=="read_mirrored_product_operand") {
            if (text(home,"kind")!="fp16_pair_planar" || text(home,"hemisphere")!="both" ||
                (idx && overlap(home,node.in[0])))
              throw GraphSramAllocationFailure("incompatible paired MXM input at "+node.name);
            node.in[idx]=home;
            for (auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
          } else {
            std::string reason;
            auto access=analyzePlanarView(value,home,reason);
            if (!access || text(home,"kind")!=text(node.in[idx],"kind") ||
                fc::analysis::encodePlanarRead(s.b,*access)!=selected->second.relativeWords)
              throw GraphSramAllocationFailure("cannot bind the planned vector word read at "+node.name+": "+reason);
            node.in[idx]=withPlanarRead(home,*access);
            for (auto &slot:node.inputSlots[idx]) slot.set(node.in[idx]);
            node.stagedInputs[idx]=true;
          }
          continue;
        }
        if (mxmWholeLhsReads.count({ni,idx})) {
          std::string reason;
          if (!handlePlanarInput(ni,idx,&reason) || !node.stagedInputs[idx])
            throw GraphSramAllocationFailure("cannot bind the planned whole-word MXM LHS at "+node.name+": "+reason);
          continue;
        }
        if (mxmPartialReads.count({ni,idx})) {
          const Key src{firstRef.node,firstRef.output};
          auto home=cache.at(src);
          const auto planned=constrainedHomes.find(src);
          if (planned==constrainedHomes.end() ||
              (planned->second.first!="token_partition_planar" && planned->second.first!="token_partition_east_first_planar") ||
              planned->second.second!="both" || text(home,"kind")!=planned->second.first || text(home,"hemisphere")!="both")
            throw GraphSramAllocationFailure("cannot bind the preceding FP32 K-tile sum at "+node.name);
          node.in[idx]=home;
          for(auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto rhs=mxmRhsReads.find({ni,idx});rhs!=mxmRhsReads.end()) {
          bindMxmRhsSegments(ni,idx,rhs->second);
          continue;
        }
        auto query=flashQueryReaders.find({firstRef.node,firstRef.output});
        if (idx==0 && query!=flashQueryReaders.end() && query->second.count(ni)) {
          if (!planFlashQueryAddresses(ni,idx))
            throw GraphSramAllocationFailure("cannot bind the saved Flash Q channel words on independent queues at "+node.name);
          continue;
        }
        if (auto planned=planarHandoffs.find({ni,idx}); value.dtype=="f32" && planned!=planarHandoffs.end()) {
          const auto home=cache.at(planned->second.source);
          if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
              wordPlaneCount(home)!=4 || field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
              home.get("storage_shape") || home.get("storage_offset") || home.get("planar_read"))
            throw GraphSramAllocationFailure("cannot bind planned FP32 word view at "+node.name);
          auto p=withPlanarRead(home,planned->second.view);
          node.in[idx]=p;
          for (auto &slot:node.inputSlots[idx]) slot.set(p);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto port=independentMatrixPorts.find({ni,idx});port!=independentMatrixPorts.end()) {
          auto home=cache.at(port->second);
          const auto other=independentMatrixPorts.at({ni,1-idx});
          if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
              slices(home).size()!=4 || overlap(home,cache.at(other)))
            throw GraphSramAllocationFailure("independent FP32 contraction operands require distinct MEM ICUs at "+node.name);
          node.in[idx]=home;
          for(auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        if (!idx && node.independentActivationSides) {
          if(!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("independent MXM side input cannot be staged at "+node.name);
          continue;
        }
        if (stripedProjectionPorts.count({ni,idx})) {
          if (!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("cannot bind local MXM words and their shared peer replica at "+node.name);
          continue;
        }
        if (repeatedProjectionRows.count({ni,idx})) {
          if (!planProjectionNativeAddresses(ni,idx))
            throw GraphSramAllocationFailure("zero-stride activation row conflicts with the MXM input port at "+node.name);
          continue;
        }
        if (pairedProjectionReads.count({ni,idx})) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto ids=slices(source); const I word=firstRef.index/32;
          if (ids.size()!=4 || word<0 || word>1 || text(source,"kind")!="fp16_pair_planar" ||
              text(source,"hemisphere")!="both" || source.get("storage_shape"))
            throw GraphSramAllocationFailure("paired projection word cannot bind at "+node.name);
          auto home=s.change(source,J{{"slices",s.array({ids[2*word],ids[2*word+1]})},
                                      {"instruction_count",value.shape[0]}});
          for (auto &slot:node.inputSlots[idx]) slot.set(home);
          node.in[idx]=home; node.stagedInputs[idx]=true; continue;
        }
        if (auto window=convWindowReads.find({ni,idx}); window!=convWindowReads.end()) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const I block=firstRef.index/32,rows=value.shape[0];
          const bool striped=window->second;
          const auto side=striped ? (block%2 ? "west" : "east") : text(source,"hemisphere");
          if (text(source,"kind")!=(striped ? "fp16_hemisphere_pair_planar" : "fp16_pair_planar") ||
              source.get("storage_shape") || (!striped && side!=text(node.in[idx],"hemisphere")))
            throw GraphSramAllocationFailure("saved Conv window cannot bind the projection drain at "+node.name);
          auto view=s.change(source,J{{"kind","fp16_pair_planar"},{"hemisphere",side},
              {"base_row",field(source,"base_row")+(striped ? block/2 : block)*rows},
              {"instruction_count",value.size()/32}});
          node.in[idx]=view;
          for (auto &slot:node.inputSlots[idx]) slot.set(view);
          node.function->setAttr("ftlpu.depthwise_conv_direct_input",s.b.getBoolAttr(true));
          node.stagedInputs[idx]=true;
          continue;
        }
        if (auto state=stateFeedbackReads.find({ni,idx}); state!=stateFeedbackReads.end()) {
          auto home=cache.at(state->second.source);
          if (state->second.tokenRow) {
            const I width=planner.nodes[firstRef.node].outputs[firstRef.output].shape[1];
            if (text(home,"kind")!="fp32_quad_planar" || text(home,"hemisphere")!="both" ||
                home.get("storage_shape") || home.get("storage_offset"))
              throw GraphSramAllocationFailure("saved coefficient row cannot bind at "+node.name);
            home=s.change(home,J{{"base_row",field(home,"base_row")+firstRef.index/width},{"instruction_count",1}});
          } else if (text(home,"kind")!=text(node.in[idx],"kind") ||
                     text(home,"hemisphere")!=text(node.in[idx],"hemisphere"))
            throw GraphSramAllocationFailure("saved FP32 matrix alias has an incompatible home at "+node.name);
          node.in[idx]=home;
          for (auto &slot:node.inputSlots[idx]) slot.set(home);
          node.stagedInputs[idx]=true;
          continue;
        }
        // A joint pair writes each output word directly into its own mirrored
        // byte pair. A narrow pointwise consumer aliases that pair; neither
        // splitting the matrix nor establishing token ownership needs a copy.
        if(value.shape.size()==2 && value.shape[1]<=32 && !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);})) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          const auto ids=slices(source);
          const I word=shape.size()==2 && shape[1]>0 ? firstRef.index%shape[1]/32 : -1;
          bool valid=shape.size()==2 && shape[0]==value.shape[0] && shape[1]==64 && ids.size()==4 &&
              text(source,"kind")=="fp16_pair_planar" && text(source,"hemisphere")=="both" &&
              firstRef.index==word*32 && !source.get("storage_shape") && value.dtype=="bf16";
          for(I j=0;valid && j<value.size();++j) {
            const auto ref=value.refs[j];valid=ref.node==firstRef.node && ref.output==firstRef.output &&
                ref.index==(j/value.shape[1])*64+word*32+j%value.shape[1];
          }
          if(valid) {
            auto home=s.change(source,J{{"slices",s.array({ids[2*word],ids[2*word+1]})},{"instruction_count",value.shape[0]}});
            node.in[idx]=home;for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.stagedInputs[idx]=true;continue;
          }
        }
        // Shared-weight contractions may use the same native D in two ops.
        // Alias all operand slots together; a second use is not a layout copy.
        if(text(node.in[idx],"kind")=="token_partition_east_first_planar" &&
           !node.inputSlots[idx].empty() && llvm::all_of(node.inputSlots[idx],[](const auto &slot) {
             auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
             return op && (op.getKind()=="head_matmul" || op.getKind()=="head_cross_product");
           })) {
          auto home=cache.at({firstRef.node,firstRef.output});
          bool identity=text(home,"kind")=="token_partition_east_first_planar" &&
              planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
          for(I j=0;identity && j<value.size();++j)
            identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
          if(identity) {
            node.in[idx]=home;for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.stagedInputs[idx]=true;continue;
          }
        }
        if(node.inputSlots[idx].size()==1) {
          auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.inputSlots[idx][0].op);
          if(op && idx==0 && op.getKind()=="head_matmul") {
            auto home=cache.at({firstRef.node,firstRef.output});
            if(home.get("mxm_lhs_head_rows")) {
              node.in[idx]=home;node.inputSlots[idx][0].set(home);
              node.stagedInputs[idx]=true;continue;
            }
          }
          if(op && idx==2 && node.in.size()==3 && op.getRhs()==node.function.getArgument(idx)) {
            auto product=op.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
            const auto fullMirrored=[](mlir::DictionaryAttr p) {
              return text(p,"hemisphere")=="both" &&
                  (p.get("mxm_lhs_head_rows") || (text(p,"kind")=="fp16_pair_planar" && slices(p).size()==2) ||
                   (text(p,"kind")=="fp32_quad_planar" && slices(p).size()==4));
            };
            // With full matrix operands on both sides, choose their logical
            // half to match the prior sum already resident on each side.
            // Otherwise retain the normal full-quad staging fallback.
            if(isNativeMatmulAdd(product,op) && product.getLhs()==node.function.getArgument(0) &&
               product.getRhs()==node.function.getArgument(1) &&
               fullMirrored(node.in[0]) && fullMirrored(node.in[1])) {
              auto home=cache.at({firstRef.node,firstRef.output});
              const auto kind=text(home,"kind");
              bool identity=value.dtype=="f32" && slices(home).size()==4 &&
                  text(home,"hemisphere")=="both" && !home.get("storage_shape") &&
                  (kind=="token_partition_planar" || kind=="token_partition_east_first_planar") &&
                  planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
              for(I j=0;identity && j<value.size();++j)
                identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
              if(identity) {
                node.in[idx]=home;node.inputSlots[idx][0].set(home);node.stagedInputs[idx]=true;continue;
              }
            }
          }
          if(op && ((op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked") || op.getKind()=="head_scale" || op.getKind()=="unit_lower_inverse" || op.getKind()=="head_matmul" || op.getKind()=="head_cross_product")) {
            if(op.getKind()=="head_scale" && idx==0) {
              llvm::SmallVector<mlir::Attribute> words;
              for(I at=0;at<value.size();at+=32) {
                const auto ref=value.refs[at];auto home=cache.at({ref.node,ref.output});
                const auto shape=planner.nodes[ref.node].outputs[ref.output].shape;
                const auto ids=slices(home);const I token=ref.index/shape[1],col=ref.index%shape[1];
                for(I lane=0;lane<32;++lane) {
                  auto q=value.refs[at+lane];
                  if(q.node!=ref.node || q.output!=ref.output || q.index!=ref.index+lane)
                    throw std::runtime_error("head_scale requires contiguous feature vectors");
                }
                I address=0;
                if(text(home,"kind")=="fp16_mxm_distributed_16" && ids.size()==16) {
                  address=((token/32)*(shape[1]/32)+col/32)*4+(token%32)/8;
                  home=s.change(home,J{{"kind","fp16_pair_planar"},{"slices",s.array({ids[2*(token%8)],ids[2*(token%8)+1]})}});
                } else if(text(home,"kind")=="fp16_pair_planar" && ids.size()==2) address=(col/32)*shape[0]+token;
                else throw std::runtime_error("head_scale requires a native planar/distributed value producer");
                words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",home),s.b.getNamedAttr("address",s.b.getI64IntegerAttr(field(home,"base_row")+address))}));
              }
              op->setAttr("solve.value_words",s.b.getArrayAttr(words));node.stagedInputs[idx]=true;continue;
            }
            bool identity=planner.nodes[firstRef.node].outputs[firstRef.output].shape==value.shape;
            for(I j=0;identity && j<value.size();++j) identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
            if(identity) {
              auto home=cache.at({firstRef.node,firstRef.output});
              const auto kind=text(home,"kind");
              const bool mxmSolve=op.getKind()=="unit_lower_inverse" || op.getKind()=="head_matmul";
              const auto required=op.getKind()=="unit_lower_inverse"?"token_partition_east_first_planar":"token_partition_planar";
              bool matchingMatmulHomes=false;
              const auto mirroredBf16=[](mlir::DictionaryAttr p) {
                return text(p,"kind")=="fp16_pair_planar" && text(p,"hemisphere")=="both" && slices(p).size()==2;
              };
              if(op.getKind()=="head_matmul" && idx<2 && node.inputs.size()>=2 &&
                 (kind=="token_partition_east_first_planar" || kind=="fp32_quad_planar" || mirroredBf16(home)) && !node.inputs[1-idx].refs.empty()) {
                const auto other=node.inputs[1-idx].refs.front();
                const auto found=cache.find({other.node,other.output});
                matchingMatmulHomes=found!=cache.end() &&
                    (text(found->second,"kind")=="token_partition_east_first_planar" ||
                     text(found->second,"kind")=="fp32_quad_planar" || mirroredBf16(found->second) ||
                     found->second.get("mxm_lhs_head_rows"));
                const auto &otherValue=node.inputs[1-idx];
                matchingMatmulHomes &= planner.nodes[other.node].outputs[other.output].shape==otherValue.shape;
                for(I j=0;matchingMatmulHomes && j<otherValue.size();++j)
                  matchingMatmulHomes=otherValue.refs[j].node==other.node &&
                      otherValue.refs[j].output==other.output && otherValue.refs[j].index==j;
              }
              if((kind=="fp32_quad_planar" && op.getKind()!="head_matmul") || (op.getKind()=="head_cross_product" && kind=="token_partition_east_first_planar") || matchingMatmulHomes || (mxmSolve ? kind==required :
                  (kind=="token_partition_east_first_planar" || kind=="token_partition_planar"))) {
                node.in[idx]=home;node.inputSlots[idx][0].set(home);node.stagedInputs[idx]=true;continue;
              }
            }
          }
        }

        if(idx<=1 && !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot) {
                auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
            })) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          bool identity=value.size()==product(shape) && firstRef.index==0;
          for(I j=0;identity && j<value.size();++j)
            identity=value.refs[j].node==firstRef.node && value.refs[j].output==firstRef.output && value.refs[j].index==j;
          if(identity && text(source,"kind")=="fp16_mxm_distributed_16" && slices(source).size()==16 &&
              llvm::isa<fc::tensor::L2NormTaskOp>(planner.nodes[firstRef.node].outputSlots[firstRef.output].op)) {
            node.in[idx]=source;
            for(auto &slot:node.inputSlots[idx]) slot.set(source);
            node.stagedInputs[idx]=true;
            // This consumer reads alternating native L2 heads on their home
            // hemisphere. Do not mirror the producer merely for this edge.
            bool partitionConsumers=true;
            for(auto &consumer:planner.nodes) for(I operand=0;operand<I(consumer.inputs.size());++operand) {
              const bool uses=llvm::any_of(consumer.inputs[operand].refs,[&](const Ref &ref) {
                return ref.node==firstRef.node && ref.output==firstRef.output;
              });
              if(!uses)continue;
              partitionConsumers &= operand<=1 && I(consumer.inputSlots.size())>operand && !consumer.inputSlots[operand].empty() &&
                  llvm::all_of(consumer.inputSlots[operand],[](const auto &slot) {
                    auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                    return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
                  });
            }
            if(partitionConsumers)
              planner.nodes[firstRef.node].function->setAttr("ftlpu.l2_native_partition_output",s.b.getUnitAttr());
            continue;
          }
        }
        // Publish the two native operands atomically. A partial word plan
        // would skip staging one operand while the other still needs the
        // ordinary path, leaving the native SiLU emitter without an input.
        if(node.function->hasAttr("ftlpu.native_silu_multiply") && node.inputs.size()==2) {
          struct WordPlan {
            llvm::SmallVector<mlir::Attribute> words;
            V rowSides,rowIndices;
          } plans[2];
          bool valid=true;
          for(I operand=0;valid && operand<2;++operand) {
            const auto &input=node.inputs[operand];auto &plan=plans[operand];
            valid=!input.external() && input.dtype=="bf16" && input.shape.size()==2 &&
                input.shape==node.inputs[0].shape && input.shape[0]%2==0 && input.shape[1]%32==0 &&
                I(input.refs.size())==input.size();
            if(!valid)break;
            I localRows[2]={0,0};const I rows=input.shape[0],blocks=input.shape[1]/32;
            for(I block=0;valid && block<blocks;++block) for(I row=0;valid && row<rows;++row) {
              const I at=row*input.shape[1]+block*32;
              const auto ref=input.refs[at];auto p=cache.at({ref.node,ref.output});
              const auto &shape=planner.nodes[ref.node].outputs[ref.output].shape;
              valid=shape.size()==2 && shape[1]%32==0 && ref.index%32==0 && slices(p).size()==2 && !p.get("storage_shape");
              for(I lane=0;valid && lane<32;++lane) {
                const auto r=input.refs[at+lane];
                valid=r.node==ref.node && r.output==ref.output && r.index==ref.index+lane;
              }
              if(!valid)break;
              I side=0,address=0;
              if(text(p,"kind")=="fp16_hemisphere_pair_planar") {
                const I col=ref.index%shape[1];side=col/32%2;
                address=field(p,"base_row")+(col/64)*shape[0]+ref.index/shape[1];
              } else if(text(p,"kind")=="token_partition_planar" && p.get("partition_row_sides")) {
                const I logicalRow=ref.index/shape[1];
                side=llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("partition_row_sides")[logicalRow]).getInt();
                const I local=llvm::cast<mlir::IntegerAttr>(p.getAs<mlir::ArrayAttr>("partition_row_indices")[logicalRow]).getInt();
                address=field(p,"base_row")+(ref.index%shape[1]/32)*field(p,"partition_storage_rows")+local;
              } else {valid=false;break;}
              if(side<0 || side>1 || (block>0 && plan.rowSides[row]!=1-side)) {valid=false;break;}
              p=s.change(p,J{{"kind","fp16_pair_planar"},{"hemisphere",side?"west":"east"}});
              plan.words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",p),s.b.getNamedAttr("address",s.b.getI64IntegerAttr(address))}));
              if(block==0) {plan.rowSides.push_back(1-side);plan.rowIndices.push_back(localRows[side]++);}
            }
            valid &= localRows[0]==rows/2 && localRows[1]==rows/2;
          }
          valid &= plans[0].rowSides==plans[1].rowSides && plans[0].rowIndices==plans[1].rowIndices &&
              plans[0].words.size()==plans[1].words.size();
          if(valid) {
            for(I operand=0;operand<2;++operand) {
              node.function->setAttr("native_pointwise_words_"+std::to_string(operand),s.b.getArrayAttr(plans[operand].words));
              node.stagedInputs[operand]=true;
            }
            node.out[0]=s.change(node.out[0],J{{"kind","token_partition_planar"},{"hemisphere","both"},
                {"partition_row_sides",s.array(plans[0].rowSides)},{"partition_row_indices",s.array(plans[0].rowIndices)},
                {"partition_storage_rows",node.inputs[0].shape[0]/2}});
            continue;
          }
        }
        // A row-wise scalar broadcast can retain a compact table of vectors:
        // repeat a packed coefficient word 32 times through the wide SXM.
        // The consumer repeats table addresses instead of expanding to state size.
        if(value.shape.size()==2 && value.shape[1]%32==0 && !node.inputSlots[idx].empty() &&
            node.function->hasAttr("ftlpu.vector_bf16_spill") &&
            llvm::all_of(node.inputSlots[idx],[](const auto &slot){return llvm::isa<fc::kernel::VectorAluOp>(slot.op);}) &&
            (*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide")) {
          const Key sourceKey{firstRef.node,firstRef.output};
          const auto &sourceTensor=planner.nodes[firstRef.node].outputs[firstRef.output];
          auto source=cache.at(sourceKey);
          const I heads=sourceTensor.shape.back(), width=value.shape[1];
          std::optional<fc::plan::ScalarBroadcastRows> rows;
          auto saved=plannedScalarTables.find({ni,idx});
          if(saved!=plannedScalarTables.end()) {
            auto g=saved->second;
            rows=fc::plan::ScalarBroadcastRows{field(g,"source_row",-1),field(g,"head_base",-1),
                field(g,"row_repeat",0),field(g,"head_stride",0),true};
          } else if(sourceTensor.shape.size()==2 && value.dtype=="f32") {
            rows=fc::plan::scalarBroadcastRows(value.refs,value.shape[0],width,sourceTensor.shape[0],heads,32);
          }
          const bool canBind=text(source,"kind")=="fp32_quad_planar" && text(source,"hemisphere")=="both" &&
              !source.get("storage_shape") && !source.get("storage_offset");
          if(saved!=plannedScalarTables.end() && !canBind)
            throw GraphSramAllocationFailure("cannot bind planned wide scalar table at "+node.name);
          if(rows && rows->singleTable && canBind) {
            const I repeat=rows->repeat,headBase=rows->headBase,headStride=rows->stride;
            const BroadcastKey tableKey{firstRef.node,firstRef.output,rows->sourceRow};
            if(!wideBroadcastHomes.count(tableKey)) {
              Tensor table=sourceTensor;table.shape={heads,32};
              const Key reservation{-5,I(wideBroadcastHomes.size())};last[reservation]=last[sourceKey];
              wideBroadcastHomes[tableKey]=allocate(reservation,table,"both",1);
            }
            auto home=s.change(wideBroadcastHomes.at(tableKey),J{{"broadcast_row_repeat",repeat},
                {"broadcast_head_base",headBase},{"broadcast_head_stride",headStride}});
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
            wideBroadcastOperands[{ni,idx}]=tableKey;
            continue;
          }
        }
        // A single packed row of a mirrored pointwise producer is already a
        // complete vector operand. Preserve its address instead of copying a
        // token view into the consumer's provisional activation allocation.
        if (value.shape.size()==2 && value.shape[0]==1 && value.shape[1]<=32 &&
            !node.inputSlots[idx].empty() &&
            llvm::all_of(node.inputSlots[idx],[&](const auto &slot){
              return (node.function->hasAttr("ftlpu.vector_bf16_spill") &&
                      llvm::isa<fc::kernel::VectorAluOp>(slot.op)) ||
                  ((idx==1 || idx==4) && llvm::isa<fc::kernel::ScaledMatvecOp>(slot.op));
            })) {
          auto source=cache.at({firstRef.node,firstRef.output});
          const auto &shape=planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          const auto kind=text(source,"kind");
          bool valid=shape.size()==2 && shape[1]==value.shape[1] &&
              firstRef.index%shape[1]==0 && text(source,"hemisphere")=="both" &&
              !source.get("storage_shape") && !source.get("storage_offset") &&
              ((value.dtype=="f32" && kind=="fp32_quad_planar" && slices(source).size()==4) ||
               (value.dtype=="bf16" && kind=="fp16_pair_planar" && slices(source).size()==2));
          for(I j=0;valid && j<value.size();++j) {
            const auto r=value.refs[j];
            valid=r.node==firstRef.node && r.output==firstRef.output && r.index==firstRef.index+j;
          }
          if(valid) {
            auto home=s.change(source,J{{"base_row",field(source,"base_row")+firstRef.index/shape[1]},
                {"instruction_count",1}});
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx]) slot.set(home);
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        // Decode causal windows are logical views of history and projection
        // words. Describe those homes directly instead of joining a window.
        if (idx==0 && node.function->hasAttr("ftlpu.depthwise_conv_paired") &&
            value.shape.size()==2 && value.shape[0]<=4 &&
            value.shape[1]%32==0 && node.inputSlots[idx].size()==1 &&
            llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)) {
          llvm::SmallVector<mlir::Attribute> words;
          bool valid=true;
          for(I block=0;valid && block<value.shape[1]/32;++block)
            for(I row=0;valid && row<value.shape[0];++row) {
              I at=row*value.shape[1]+block*32;
              const auto ref=value.refs[at];
              auto p=cache.at({ref.node,ref.output});
              const auto shape=planner.nodes[ref.node].outputs[ref.output].shape;
              const bool paired=text(p,"kind")=="fp16_hemisphere_pair_planar";
              valid=shape.size()==2 && !p.get("storage_shape") &&
                  (paired || text(p,"kind")=="fp16_pair_planar") &&
                  ref.index%shape[1]%32==0;
              for(I lane=0;valid && lane<32;++lane) {
                const auto r=value.refs[at+lane];
                valid=r.node==ref.node && r.output==ref.output && r.index==ref.index+lane;
              }
              if(!valid) break;
              if(paired) p=s.change(p,J{{"hemisphere",ref.index%shape[1]/32%2?"west":"east"}});
              const I address=ref.index%shape[1]/(paired?64:32)*shape[0]+ref.index/shape[1];
              words.push_back(s.b.getDictionaryAttr({s.b.getNamedAttr("placement",p),
                  s.b.getNamedAttr("row",s.b.getI64IntegerAttr(address))}));
            }
          if(valid) {
            // Native words may live on either hemisphere. The emitter stages
            // opposite-side words into a real local window before the MAC
            // phase. Allocate that window even though no generic graph copy
            // is needed; a standalone slice preference is not physical SRAM.
            std::vector<mlir::DictionaryAttr> busy=node.workspaces;
            for(I other=1;other<I(node.in.size());++other)busy.push_back(node.in[other]);
            for(const auto& word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if(!llvm::is_contained(busy,p))busy.push_back(p);
            }
            const Key staging{ni,-idx-1};last[staging]=ni;
            auto home=allocate(staging,value,text(node.in[idx],"hemisphere"),true,node.in[idx],busy);
            node.in[idx]=home;
            for(auto &slot:node.inputSlots[idx])slot.set(home);
            node.inputSlots[idx][0].op->setAttr("native_window_words",s.b.getArrayAttr(words));
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        // Packed beta/decay rows live on their producer's token hemisphere.
        // Broadcast locally through SXM; VXM can select that hemisphere for
        // its RHS while the recurrent state remains in its retained home.
        if (node.recurrent && text(node.in[idx],"hemisphere") != "both" && (idx == 3 || idx == 4)) {
          auto source = cache.at({firstRef.node, firstRef.output});
          const auto &shape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          std::string hemisphere = text(source,"hemisphere");
          if (text(source,"kind") == "token_partition_planar")
            hemisphere = firstRef.index / shape[1] < (shape[0]+1)/2 ? "west" : "east";
          if (hemisphere != "both") {
            node.in[idx] = s.change(node.in[idx], J{{"hemisphere",hemisphere}});
            for (auto &slot : node.inputSlots[idx]) slot.set(node.in[idx]);
          }
        }

        // A grouped last-axis reduction may view columns from several native
        // distributed producers. Describe those columns before scheduling;
        // the L2 emitter transposes each group directly from its producer.
        const auto planarNorm = [&]() {
          if(node.inputSlots[idx].empty())return false;
          auto config=node.inputSlots[idx][0].op->getAttrOfType<mlir::DictionaryAttr>("config");
          auto flag=config?config.getAs<mlir::BoolAttr>("planar_streaming"):mlir::BoolAttr{};
          return flag && flag.getValue();
        }();
        if (idx == 0 && node.inputSlots[idx].size() == 1 && (!planarNorm || node.localNormalizationRows) &&
            llvm::isa<fc::tensor::L2NormTaskOp,fc::tensor::RmsNormTaskOp>(node.inputSlots[idx][0].op)) {
          // Wide SXM accepts row vectors directly from a planar producer.
          // Describe the logical view rather than materializing distributed16
          // (including duplicated padding heads) before the transpose.
          const auto widePolicy=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
          bool planar=widePolicy && widePolicy.getValue() && value.shape[0]==32
              && value.shape[1]%32==0;
          llvm::SmallVector<mlir::Attribute> words;
          for(I i=0;planar && i<value.size();i+=32) {
            const auto ref=value.refs[i];auto p=cache.at({ref.node,ref.output});
            const auto &shape=planner.nodes[ref.node].outputs[ref.output].shape;
            I storageRows=shape[0],storageRow=ref.index/shape[1];
            // A semantic FP32 -> BF16 truncating view aliases the upper
            // two byte planes. Readout is already mirrored on both fabrics;
            // assign complete heads to each side without moving the data.
            if(value.dtype=="bf16" && planner.nodes[ref.node].outputs[ref.output].dtype=="f32"
                && (text(p,"kind")=="fp32_quad_planar" || text(p,"kind")=="token_partition_planar"
                    || text(p,"kind")=="token_partition_east_first_planar") && slices(p).size()==4) {
              const auto ids=slices(p);
              auto side=text(p,"hemisphere")=="both"
                  ? (ref.index/shape[1]<shape[0]/2?"west":"east") : text(p,"hemisphere");
              if(text(p,"kind")!="fp32_quad_planar") {
                storageRows=(shape[0]+1)/2;
                if(text(p,"kind")=="token_partition_east_first_planar")side=storageRow<storageRows?"east":"west";
                storageRow%=storageRows;
              }
              p=s.change(p,J{{"kind","fp16_pair_planar"},{"slices",s.array({ids[2],ids[3]})},
                  {"hemisphere",side}});
            }
            // Mirrored BF16 readouts already contain each complete row on
            // both fabrics. Alternate reduction rows between them; the norm
            // result naturally leaves on the opposite fabric. No copy is
            // needed to establish the paired-head ownership.
            if(value.dtype=="bf16" && text(p,"kind")=="fp16_pair_planar"
                && text(p,"hemisphere")=="both" && slices(p).size()==2)
              p=s.change(p,J{{"hemisphere",(i/value.shape[1])%2?"east":"west"}});
            planar=shape.size()==2 && shape[1]%32==0 && ref.index%32==0
                && text(p,"kind")=="fp16_pair_planar" && !p.get("storage_shape")
                && slices(p).size()==2;
            if(planar && node.localNormalizationRows) {
              for(I id:slices(p))
                planar &= s.target.transport_latency(fc::target::StreamEndpoint::Mem,
                    fc::target::StreamEndpoint::SxmInput,fc::target::StreamDirection::East,id).has_value();
              planar &= llvm::none_of(node.workspaces,[&](auto scratch){return overlap(scratch,p);});
              if(!planar)node.accessPlans.push_back(J{{"input",idx},{"decision","materialize"},
                  {"reason","producer_queue_cannot_feed_sxm_concurrently_with_replay"}});
            }
            // Single-vector BF16 rows retain the generic reduction schedule:
            // its accumulator drain does not use this multi-vector feedback.
            if(value.shape[1]==32 && planner.nodes[ref.node].outputs[ref.output].dtype=="bf16")
              planar=false;
            for(I j=0;planar && j<32;++j) {
              auto r=value.refs[i+j];planar=r.node==ref.node && r.output==ref.output && r.index==ref.index+j;
            }
            if(planar) {
              mlir::NamedAttrList d;d.set("placement",p);
              d.set("address",s.b.getI64IntegerAttr(field(p,"base_row")+
                  (ref.index%shape[1]/32)*storageRows+storageRow));
              words.push_back(d.getDictionary(&s.context));
            }
          }
          if(!planar && node.localNormalizationRows)
            throw NormalizationHandoffRetry(node.name+": planned source words cannot feed the local SXM/replay queues");
          if(planar && node.localNormalizationRows) {
            const I blocks=value.shape[1]/32;
            std::set<std::string> sides;
            for(I row=0;planar && row<32;++row) {
              auto side=[&](I b) {
                auto w=llvm::cast<mlir::DictionaryAttr>(words[row*blocks+b]);
                return text(w.getAs<mlir::DictionaryAttr>("placement"),"hemisphere");
              };
              const auto owner=side(0);sides.insert(owner);
              for(I b=1;b<blocks;++b)planar &= side(b)==owner;
            }
            planar &= sides.size()==2;
            // A tile with a single fabric owner or split heads uses the legal
            // original mirrored ingress, retaining the logical channel view.
            if(!planar)throw NormalizationHandoffRetry(node.name+
                ": planned reduction tile does not have two local row groups");
          }
          if(planar) {
            node.inputSlots[idx][0].op->setAttr("native_planar_words",s.b.getArrayAttr(words));
            if(!node.localNormalizationRows)node.out[0]=s.change(node.out[0],J{{"kind","fp16_pair_planar"},
                {"slices",s.array(range(2,s.linkerScratchSlice()))},{"hemisphere","west"},
                {"instruction_count",value.size()/32}});
            const auto partition=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
            if(localNormResults.count({ni,0}) || (partition && partition.getValue())) {
              const I blocks=value.shape[1]/32;
              V heads[2],rowSides,rowIndices;
              for(I row=0;row<32;++row) {
                const auto p=llvm::cast<mlir::DictionaryAttr>(words[row*blocks]).getAs<mlir::DictionaryAttr>("placement");
                const I side=text(p,"hemisphere")=="west"?1:0;
                for(I b=1;b<blocks;++b)
                  if(text(llvm::cast<mlir::DictionaryAttr>(words[row*blocks+b]).getAs<mlir::DictionaryAttr>("placement"),"hemisphere")!=text(p,"hemisphere"))
                    throw std::runtime_error("decode L2 head spans hemispheres after producer partition");
                I local=0;
                for(;local<I(heads[side].size());++local) {
                  bool same=true;
                  for(I b=0;b<blocks;++b) same &= words[row*blocks+b]==words[heads[side][local]*blocks+b];
                  if(same) break;
                }
                if(local==I(heads[side].size())) heads[side].push_back(row);
                // Fixed VXM outputs leave on the opposite fabric. Retain that
                // native home rather than copying normalized heads back.
                rowSides.push_back(1-side);rowIndices.push_back(local);
              }
              llvm::SmallVector<mlir::Attribute> paired;
              for(I side=0;side<2;++side) {
                if(heads[side].empty()) throw std::runtime_error("decode head partition needs heads on both fabrics");
                for(I row=0;row<32;++row) for(I b=0;b<blocks;++b)
                  paired.push_back(words[heads[side][std::min<I>(row,heads[side].size()-1)]*blocks+b]);
              }
              node.inputSlots[idx][0].op->setAttr("native_partitioned_planar_words",s.b.getArrayAttr(paired));
              node.out[0]=s.change(node.out[0],J{{"kind","token_partition_planar"},{"hemisphere","both"},
                  {"partition_row_sides",s.array(rowSides)},{"partition_row_indices",s.array(rowIndices)},
                  {"partition_storage_rows",32}});
            }
            if(node.localNormalizationRows)node.accessPlans.push_back(J{{"input",idx},
                 {"decision","direct_partitioned_normalization"},{"logical_words",value.size()/32}});
            node.stagedInputs[idx]=true;continue;
          }
          if(llvm::isa<fc::tensor::RmsNormTaskOp>(node.inputSlots[idx][0].op)) continue;
          const auto &firstShape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
          I tokens = firstShape[0];
          const I width = value.shape[1];
          // A consumer may normalize one aligned token chunk of a larger
          // Conv producer. Infer the logical head stride from its view;
          // producer row count is not the consumer's token count.
          for (I row=1; row<value.shape[0]; ++row) {
            const auto ref=value.refs[row*width];
            if(ref.node==firstRef.node && ref.output==firstRef.output &&
                ref.index==firstRef.index+firstShape[1] && value.shape[0]%row==0) {
              tokens=value.shape[0]/row; break;
            }
          }
          const I groups = tokens ? value.shape[0] / tokens : 0;
          bool compatible = tokens > 0 && tokens % 32 == 0 && width % 32 == 0 &&
              groups > 1 && value.shape[0] == tokens * groups;
          llvm::SmallVector<mlir::Attribute> sources;
          for (I g = 0; compatible && g < groups; ++g) {
            auto ref = value.refs[g * width];
            auto src = cache.at({ref.node, ref.output});
            const auto &shape = planner.nodes[ref.node].outputs[ref.output].shape;
            I column = ref.index % shape[1], firstToken = ref.index / shape[1];
            compatible = shape.size() == 2 && firstToken%32==0 && shape[0] >= firstToken+tokens &&
                column % 32 == 0 && column + width <= shape[1] &&
                text(src, "kind") == "fp16_mxm_distributed_16" &&
                !src.get("storage_shape") && slices(src).size() == 16;
            for (I t = 0; compatible && t < tokens; ++t)
              for (I f = 0; compatible && f < width; ++f) {
                auto r = value.refs[(t * groups + g) * width + f];
                compatible = r.node == ref.node && r.output == ref.output &&
                    r.index == (firstToken+t) * shape[1] + column + f;
              }
            if (compatible) {
              mlir::NamedAttrList descriptor;
              descriptor.set("placement", s.change(src,J{{"base_row",
                  field(src,"base_row")+(firstToken/32)*(shape[1]/8)}}));
              descriptor.set("column", s.b.getI64IntegerAttr(column));
              descriptor.set("columns", s.b.getI64IntegerAttr(shape[1]));
              sources.push_back(descriptor.getDictionary(&s.context));
            }
          }
          if (!compatible && tokens > 0 && tokens % 32 == 0 && width % 32 == 0
              && groups > 1 && value.shape[0] == tokens * groups) {
            // A head may span native words on both hemispheres. Describe each
            // word to the transpose itself instead of copying the full head.
            compatible = true; sources.clear();
            for (I g = 0; compatible && g < groups; ++g) {
              llvm::SmallVector<mlir::Attribute> chunks;
              for (I c = 0; compatible && c < width; c += 32) {
                const auto ref = value.refs[g * width + c];
                auto src = cache.at({ref.node, ref.output});
                const auto &shape = planner.nodes[ref.node].outputs[ref.output].shape;
                const I column = ref.index%shape[1], firstToken=ref.index/shape[1];
                compatible = shape.size() == 2 && firstToken%32==0 && shape[0]>=firstToken+tokens && column % 32 == 0
                    && column + 32 <= shape[1] && text(src,"kind") == "fp16_mxm_distributed_16"
                    && !src.get("storage_shape") && slices(src).size() == 16;
                for (I t = 0; compatible && t < tokens; ++t)
                  for (I f = 0; compatible && f < 32; ++f) {
                    const auto r = value.refs[(t * groups + g) * width + c + f];
                    compatible = r.node == ref.node && r.output == ref.output
                        && r.index == (firstToken+t) * shape[1] + column + f;
                  }
                mlir::NamedAttrList d;
                d.set("placement",s.change(src,J{{"base_row",
                    field(src,"base_row")+(firstToken/32)*(shape[1]/8)}})); d.set("column",s.b.getI64IntegerAttr(column));
                d.set("columns",s.b.getI64IntegerAttr(shape[1]));
                chunks.push_back(d.getDictionary(&s.context));
              }
              mlir::NamedAttrList d; d.set("chunks",s.b.getArrayAttr(chunks));
              sources.push_back(d.getDictionary(&s.context));
            }
          }
          if (compatible) {
            auto *owner = node.inputSlots[idx][0].op;
            owner->setAttr("native_input_groups", s.b.getArrayAttr(sources));
            owner->setAttr("native_input_rows", s.b.getI64IntegerAttr(tokens));
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        // A packed pointwise consumer can read a column-word view of a
        // paired projection directly, including a partially occupied word.
        // Keep logical head count unchanged; padding lanes are independent.
        const auto firstPlacement = cache.at({firstRef.node, firstRef.output});
        const auto &producerShape = planner.nodes[firstRef.node].outputs[firstRef.output].shape;
        // A channel block of a planar causal window occupies consecutive
        // vector words. Rebind its base address instead of staging a second
        // window before every Conv group. Preserve the selected hemisphere.
        if (idx == 0 && node.inputSlots[idx].size() == 1
            && llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)
            && text(firstPlacement,"kind") == "fp16_pair_planar"
            && text(firstPlacement,"hemisphere") == text(node.in[idx],"hemisphere")
            && !firstPlacement.get("storage_shape")
            && producerShape.size() == 2 && value.shape.size() == 2
            && value.shape[0] == producerShape[0]
            && firstRef.index % 32 == 0 && firstRef.index < producerShape[1]
            && value.shape[1] % 32 == 0) {
          bool contiguous = true;
          for (I j=0; contiguous && j<value.size(); ++j) {
            const auto ref=value.refs[j];
            contiguous = ref.node==firstRef.node && ref.output==firstRef.output
                && ref.index==firstRef.index+(j/value.shape[1])*producerShape[1]+j%value.shape[1];
          }
          if (contiguous) {
            auto p=s.change(firstPlacement,J{
                {"base_row",field(firstPlacement,"base_row")+(firstRef.index/32)*producerShape[0]},
                {"instruction_count",value.size()/32}});
            node.in[idx]=p;node.inputSlots[idx][0].set(p);
            node.function->setAttr("ftlpu.depthwise_conv_direct_input",s.b.getBoolAttr(true));
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        if (idx == 0 && node.inputSlots[idx].size() == 1
            && llvm::isa<fc::tensor::DepthwiseConv1DTaskOp>(node.inputSlots[idx][0].op)
            && text(firstPlacement, "kind") == "fp16_hemisphere_pair_planar"
            && !firstPlacement.get("storage_shape") && slices(firstPlacement).size() == 2
            && producerShape.size() == 2 && value.shape.size() == 2
            && firstRef.index % 32 == 0 && value.shape[1] % 32 == 0) {
          const I col = firstRef.index % producerShape[1];
          bool affine = firstRef.index / producerShape[1] == 0 && value.shape[0] == producerShape[0];
          for (I j = 0; affine && j < value.size(); ++j) {
            const auto ref = value.refs[j]; const I c = j % value.shape[1];
            affine = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == (j / value.shape[1]) * producerShape[1] + col + (c / 32) * 64 + c % 32;
          }
          if (affine) {
            auto p = s.change(firstPlacement, J{{"kind", "fp16_pair_planar"},
                {"hemisphere", (col / 32) % 2 ? "west" : "east"},
                {"base_row", field(firstPlacement,"base_row") + (col / 64) * producerShape[0]},
                {"instruction_count", value.size() / 32}});
            node.in[idx] = p;
            node.inputSlots[idx][0].set(p);
            node.function->setAttr("ftlpu.depthwise_conv_direct_input", s.b.getBoolAttr(true));
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        if (text(firstPlacement,"kind")=="token_partition_planar"
            && node.function->hasAttr("ftlpu.vector_bf16_token_halves")
            && value.shape.size()==2 && value.shape[0]==32 && value.shape[1]<=32
            && producerShape.size()==2 && producerShape[0]==32 && firstRef.index==0
            && !firstPlacement.get("partition_row_sides")) {
          bool direct=true;
          for(I j=0;j<value.size();++j) {
            const auto ref=value.refs[j];
            direct &= ref.node==firstRef.node && ref.output==firstRef.output
                && ref.index==(j/value.shape[1])*producerShape[1]+j%value.shape[1];
          }
          if(direct) {
            node.in[idx]=firstPlacement;
            for(auto &slot:node.inputSlots[idx]) slot.set(firstPlacement);
            node.stagedInputs[idx]=true;
            continue;
          }
        }
        if (text(firstPlacement, "kind") == "token_partition_planar"
            && value.shape.size() == 2 && producerShape.size() == 2
            && value.shape[1] <= s.target.memory().bytes_per_word) {
          const I half = (producerShape[0] + 1) / 2;
          const I row = firstRef.index / producerShape[1], col = firstRef.index % producerShape[1];
          const I side = row >= half, local = row - side * half;
          bool view = col % s.target.memory().bytes_per_word == 0
              && local + value.shape[0] <= half;
          for (I j = 0; view && j < value.size(); ++j) {
            auto ref = value.refs[j];
            view = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == firstRef.index + j / value.shape[1] * producerShape[1] + j % value.shape[1];
          }
          if (view && text(node.in[idx], "hemisphere") == (side ? "east" : "west")) {
            auto p = s.change(firstPlacement, J{{"kind", value.dtype == "f32" ? "fp32_quad_planar" : "fp16_pair_planar"},
                {"hemisphere", side ? "east" : "west"},
                {"base_row", field(firstPlacement,"base_row") + col / s.target.memory().bytes_per_word * half + local},
                {"instruction_count", value.shape[0]}});
            node.in[idx] = p;
            for (auto &slot : node.inputSlots[idx]) slot.set(p);
            node.stagedInputs[idx] = true;
            continue;
          }
        }
        const I wordElements = s.target.memory().bytes_per_word;
        if (!node.function->hasAttr("ftlpu.vector_bf16_spill")
            && !node.function->hasAttr("ftlpu.vector_fixed_ports")
            && text(firstPlacement, "kind") == "fp16_hemisphere_pair_planar"
            && text(node.in[idx], "kind") == "fp16_pair_planar"
            && slices(firstPlacement).size() == 2 && !firstPlacement.get("storage_shape")
            && producerShape.size() == 2 && value.shape.size() == 2
            && firstRef.index / producerShape[1] + value.shape[0] <= producerShape[0]
            && value.shape[1] <= wordElements
            && firstRef.index % producerShape[1] % wordElements == 0
            && firstRef.index % producerShape[1] + value.shape[1] <= producerShape[1]
            && (!node.function->hasAttr("ftlpu.vector_token_partition")
                || text(node.in[idx], "hemisphere") ==
                    (firstRef.index % producerShape[1] / wordElements % 2 ? "west" : "east"))
            && !node.inputSlots[idx].empty()
            && llvm::all_of(node.inputSlots[idx], [](const auto &slot) {
                 return llvm::isa<fc::kernel::VectorAluOp>(slot.op);
               })) {
          bool view = true;
          for (I j = 0; view && j < value.size(); ++j) {
            const auto ref = value.refs[j];
            view = ref.node == firstRef.node && ref.output == firstRef.output
                && ref.index == (j / value.shape[1]) * producerShape[1]
                                    + firstRef.index + j % value.shape[1];
          }
          if (view) {
            auto p = s.change(firstPlacement, J{{"kind", "fp16_pair_planar"},
                {"hemisphere", (firstRef.index % producerShape[1] / wordElements) % 2 ? "west" : "east"},
                {"base_row", field(firstPlacement, "base_row")
                    + (firstRef.index % producerShape[1]) / (2 * wordElements) * producerShape[0]
                    + firstRef.index / producerShape[1]},
                {"instruction_count", value.shape[0]}});
            node.in[idx] = p;
            for (auto &slot : node.inputSlots[idx]) slot.set(p);
            // Per-channel constants should enter from the same fabric as
            // the packed projection operand. In particular an opposite-side
            // scalar broadcast must not delay the binary head while raw
            // projection lanes continue through its previous-result SRs.
            for (I ci = 0; ci < I(node.inputs.size()); ++ci) {
              const auto &constant = node.inputs[ci];
              if (!constant.external() || constant.shape != V{1, value.shape[1]}
                  || node.inputSlots[ci].empty() || scalar(node.in[ci])) continue;
              const bool rowOperand = llvm::all_of(node.inputSlots[ci], [&](const auto &slot) {
                auto op = llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && !op.getUseImmediate()
                    && op.getLhs() == node.function.getArgument(idx)
                    && op.getRhs() == node.function.getArgument(ci);
              });
              if (!rowOperand) continue;
              auto constantPlacement = s.change(node.in[ci], J{{"hemisphere", text(p, "hemisphere")}});
              node.in[ci] = constantPlacement;
              for (auto &slot : node.inputSlots[ci]) slot.set(constantPlacement);
            }
            node.stagedInputs[idx] = true; // already resident in the consumer layout
            continue;
          }
        }
        if(planProjectionNativeAddresses(ni,idx) || planFlashQueryAddresses(ni,idx) ||
           planMxmWeightColumns(ni,idx) || planSegmentedMxmRhs(ni,idx) || handlePlanarInput(ni,idx))continue;
        bool identity = true;
        for (I j = 0; j < value.size(); ++j)
          identity &= value.refs[j].node == firstRef.node &&
                      value.refs[j].output == firstRef.output &&
                      value.refs[j].index == j;
        auto key = Key{firstRef.node, firstRef.output};
        if (!identity ||
            planner.nodes[key.first].outputs[key.second].shape != value.shape)
          continue;
        auto src = cache.at(key), old = node.in[idx];
        if (auto shape = src.getAs<mlir::ArrayAttr>("storage_shape")) {
          V physical;
          for (auto d : shape) physical.push_back(llvm::cast<mlir::IntegerAttr>(d).getInt());
          if (physical != value.shape)
            continue; // The consumer must account for this physical view.
        }
        // A linear MXM consumes a two-slice activation pair, while the
        // preceding feedback RMSNorm produces sixteen distributed slices.
        // Stage that edge in the projection's own closed-form MEM/SR domain
        // instead of materializing it through the generic VXM copy bridge.
        if (text(src, "kind") == "fp16_mxm_distributed_16" &&
            text(old, "kind") == "fp16_pair_planar" &&
            slices(src).size() == 16 && slices(old).size() == 2 &&
            value.shape.size() == 2 && value.shape[0] % 32 == 0 &&
            value.shape[1] % 32 == 0 &&
            node.inputSlots[idx].size() == 1) {
          auto *owner = node.inputSlots[idx][0].op;
          if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(owner);
              projection && projection.getKind() == "linear") {
            mlir::NamedAttrList plan(projection.getMemoryPlan());
            if (!plan.get("source_input")) {
              plan.set("source_input", src);
              owner->setAttr("memory_plan", plan.getDictionary(owner->getContext()));
              node.stagedInputs[idx] = true;
            }
          }
        }
        if (node.stagedInputs[idx])
          continue;
        // Attention Q/K/V are mathematical ownership layouts, not generic
        // planar matrices. Equal shape and byte-plane count do not imply
        // equal physical token/head order. Keep the consumer transport when
        // a plain producer has not established that storage contract.
        if(old.get("dense_attention_role")!=src.get("dense_attention_role"))
          continue;
        if (text(src, "kind") != text(old, "kind") ||
            text(src, "hemisphere") != text(old, "hemisphere") ||
            slices(src).size() != slices(old).size())
          continue;
        // Conv's mirrored pipeline and RMSNorm's distributed transpose have
        // fixed input/output sides; compatible aliases preserve those sides.
        node.in[idx] = src;
        for (auto &slot : node.inputSlots[idx])
          slot.set(src);
      }
      // Every graph materialization writes a native input role. Plan that
      // destination by its actual copy/alias behavior, independently of the
      // native operator kind. External residency and private native tables
      // participate in the same lifetime check as retained producer outputs.
      bool tightFitVectorPorts=false;
      if(tightFitMemory)node.function.walk([&](fc::kernel::VectorAluOp op) {
        tightFitVectorPorts |= !op.getUseImmediate() && op.getLhs()!=op.getRhs();
      });
      for (I idx = 0; idx < I(node.inputs.size()); ++idx) {
        auto &value = node.inputs[idx];
        auto p = node.in[idx];
        if(idx==0 && node.residentProjectionInput)continue;
        bool tightFitConflict=false;
        // Two stream operands of one ALU issue must use independent MEM
        // queues, including when both inputs alias prior producers. Different
        // addresses on the same slice and bank do not provide a second port.
        for (const auto &slot : node.inputSlots[idx]) {
          auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
          if (!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs()) continue;
          auto peer=slot.attr=="ftlpu.vector_lhs_placement" ? alu.getRhs() : alu.getLhs();
          auto arg=llvm::dyn_cast<mlir::BlockArgument>(peer);
          if (arg && arg.getOwner()==&node.function.front() &&
              separatePlanarPorts(node,idx,arg.getArgNumber()) && overlap(p,node.in.at(arg.getArgNumber())))
            tightFitConflict=true;
        }
        // A compact ALU chain streams its ingress while writing the MEM
        // tails of earlier chains. Row-disjoint homes on a private tail's
        // ICU still cannot issue those two domains concurrently.
        if(node.function->hasAttr("ftlpu.vector_register_temporaries"))
          for(auto workspace:node.workspaces)
            if(overlap(p,workspace))tightFitConflict=true;
        if(tightFitVectorPorts) {
          for(I other=0;other<I(node.in.size());++other)
            if(separatePlanarPorts(node,idx,other) && overlap(p,node.in[other]))tightFitConflict=true;
          // Composite vector regions also read private intermediate values.
          // An external operand in a different row of that same queue is
          // still illegal when both operands are issued together.
          for(const auto& slot:node.inputSlots[idx]) {
            auto alu=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
            if(!alu || alu.getUseImmediate() || alu.getLhs()==alu.getRhs())continue;
            // A captured peer finishes reading before the streamed chain issues.
            auto peer=slot.attr=="ftlpu.vector_lhs_placement"?alu.getRhs():alu.getLhs();
            if (auto arg=llvm::dyn_cast<mlir::BlockArgument>(peer);
                arg && arg.getOwner()==&node.function.front() &&
                !separatePlanarPorts(node,idx,arg.getArgNumber()))continue;
            auto other=alu->getAttrOfType<mlir::DictionaryAttr>(
                slot.attr=="ftlpu.vector_lhs_placement"
                    ?"ftlpu.vector_rhs_placement":"ftlpu.vector_lhs_placement");
            if(other && overlap(p,slot.reflect(other)))tightFitConflict=true;
          }
        }
        // Native contraction reads K while scaling the matrix with its
        // private broadcast table. Public input aliases must preserve that
        // queue separation even when their SRAM row ranges do not overlap.
        // Phase-zero scale/coefficient ingress is already drained before
        // these reads and does not need a separate table queue here.
        for(const auto& slot:node.inputSlots[idx]) {
          auto contraction=llvm::dyn_cast<fc::kernel::ScaledMatvecOp>(slot.op);
          if(!contraction)continue;
          // Public inputs are materialized before native execution. A later
          // input (notably Q in readout) must survive private table writes
          // from earlier phases, even if its reads never overlap in time.
          for(const char* name:{"scale_table","coefficient_table",
                                "correction_table","correction_table_alt"}) {
            auto workspace=contraction->getAttrOfType<mlir::DictionaryAttr>(name);
            if(!workspace)continue;
            auto other=slot.reflect(workspace);
            if(overlap(p,other) &&
               field(p,"base_row")<field(other,"base_row")+field(other,"instruction_count") &&
               field(other,"base_row")<field(p,"base_row")+field(p,"instruction_count"))
              tightFitConflict=true;
          }
          if(slot.attr!="matrix_placement" && slot.attr!="vector_placement" &&
             slot.attr!="value_placement")continue;
          auto table=contraction->getAttrOfType<mlir::DictionaryAttr>("scale_table");
          if(table && overlap(p,slot.reflect(table)))tightFitConflict=true;
          // The beta capture/epilogue reads its broadcast table while C0
          // is still streaming matrix tiles. Distinct rows on that ICU
          // cannot carry the two simultaneously active read domains.
          auto coefficientTable=contraction->getAttrOfType<mlir::DictionaryAttr>("coefficient_table");
          if(coefficientTable && overlap(p,slot.reflect(coefficientTable)))tightFitConflict=true;
          for(const char* peer:{"matrix_placement","vector_placement","value_placement"})
            if(slot.attr!=peer)
              if(auto other=contraction->getAttrOfType<mlir::DictionaryAttr>(peer);
                  other && overlap(p,slot.reflect(other)))tightFitConflict=true;
        }
        std::vector<mlir::DictionaryAttr> concurrentQueues;
        if(node.projectionVectorMember && node.projectionConvGroup!=ni) {
          reserveProjectionConvQueues(ni,concurrentQueues);
          for(auto queue:concurrentQueues)if(overlap(p,queue))tightFitConflict=true;
        }
        if (tightFitConflict && (localSumRhs.count(ni) || pageSumReads.count({ni,idx,0}) || stripedProjectionPorts.count({ni,idx}) || stateFeedbackReads.count({ni,idx}) || repeatedProjectionRows.count({ni,idx}) ||
                                 convWindowReads.count({ni,idx}) || pairedProjectionReads.count({ni,idx})))
          throw GraphSramAllocationFailure("saved State read overlaps a simultaneous contraction port at "+node.name+" operand "+std::to_string(idx));
        if (node.recurrent) {
          reserveScanReaders(ni,idx,concurrentQueues);
          for (auto queue:concurrentQueues)
            if (overlap(p,queue)) tightFitConflict=true;
        }
        if ((node.stagedInputs[idx] && !tightFitConflict) || (node.recurrent && idx == 5)) continue;
        if (auto paged=p.getAs<mlir::BoolAttr>("paged_weight"); paged && paged.getValue()) continue;
        bool alias = false;
        if (value.external()) {
          // Match the actual external copy branches in prepare()/build().
          // Other native-format constants are bound directly and do not
          // write this prototype through a graph layout conversion.
          const auto kind=text(p,"kind");
          if (!(scalar(p) || p.get("dense_attention_role") ||
                kind=="fp16_pair_planar" || kind=="fp32_quad_planar" ||
                kind=="fp16_mxm_activation_planar" || kind=="fp16_mxm_distributed_16" ||
                kind=="fp16_projection_bias_x4")) continue;
          alias = nodeInput(ni,idx).p == p;
        } else if (!value.refs.empty()) {
          const auto ref = value.refs.front();
          alias = cache.at({ref.node,ref.output}) == p
              && planner.nodes[ref.node].outputs[ref.output].shape == value.shape;
          for (I j = 0; alias && j < value.size(); ++j)
            alias = value.refs[j].node == ref.node
                && value.refs[j].output == ref.output && value.refs[j].index == j;
        }
        // Two fixed VXM inputs are issued together. A row-scale operand
        // can be scalar-broadcast while the value operand is packed, but
        // their MEM ICUs must still be distinct, even for disjoint rows.
        const auto update=node.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
        // Unmaterialized public roles are only preferences. A view spanning
        // several projection pages cannot inherit one producer home, and its
        // historical staging slice may not exist on this target.
        bool conflict=tightFitConflict || field(p,"bank")<0 ||
            field(p,"bank")>=s.target.memory().banks_per_slice ||
            field(p,"base_row")<0 || field(p,"instruction_count")<=0 ||
            field(p,"base_row")+field(p,"instruction_count")>s.target.memory().sram_depth_rows ||
            llvm::any_of(slices(p),[&](I id){return id<0 || id>=s.target.memory().slices_per_hemisphere;});
        if((update && update.getValue()) || node.function->hasAttr("ftlpu.vector_independent_ports"))
          for(I other=0;other<I(node.in.size());++other)
            if(other!=idx && overlap(p,node.in[other])) conflict=true;
        if (alias && !conflict) continue;
        for (const auto &entry : live)
          conflict |= overlap(p,entry.second)
              && field(p,"base_row") < field(entry.second,"base_row") + field(entry.second,"instruction_count")
              && field(entry.second,"base_row") < field(p,"base_row") + field(p,"instruction_count");
        if (!conflict) continue;
        const Key staging{ni, -idx-1};
        last[staging] = ni;
        std::vector<mlir::DictionaryAttr> busy = node.workspaces;
        busy.insert(busy.end(),concurrentQueues.begin(),concurrentQueues.end());
        for (I other = 0; other < I(node.in.size()); ++other)
          if (other != idx) busy.push_back(node.in[other]);
        if(planner.channelAffine && node.function->hasAttr("ftlpu.channel_affine") && node.stagedInputs[idx]) {
          std::string detail;llvm::raw_string_ostream os(detail);
          for(auto home:node.in)os<<" in="<<home;
          for(auto scratch:node.workspaces)os<<" scratch="<<scratch;
          throw GraphSramAllocationFailure("concurrent affine queues at "+node.name+" operand "+
              std::to_string(idx)+os.str());
        }
        // A direct read's extent belongs to the producer. Once the alias
        // is dropped the copy writes the full native consumer operand.
        if (tightFitConflict && node.stagedInputs[idx] && p.get("planar_read")) {
          p = materializationPlacements[idx];
          for (auto &entry : node.accessPlans)
            if (auto *plan = entry.getAsObject(); plan && plan->getInteger("input") == idx &&
                plan->getString("decision") == "address_view")
              entry = J{{"input",idx},{"decision","materialize_or_legacy"},
                        {"reason", "adopted word view overlaps a concurrent execution queue"}};
        }
        p = allocate(staging,value,text(p,"hemisphere"),!scalar(p),p,busy);
        // The Key transport and the QK reader must address the same two
        // halves after moving a native four-plane staging allocation.
        if (auto role=p.getAs<mlir::StringAttr>("dense_attention_role"); role && role.getValue()=="key") {
          auto previous=p.getAs<mlir::ArrayAttr>("segments");
          if (previous) {
            auto ids=slices(p);
            if (ids.size()!=4 || previous.size()!=2)
              throw GraphSramAllocationFailure("invalid split Key port at "+node.name);
            llvm::SmallVector<mlir::Attribute> rebound;
            for (size_t half=0;half<2;++half) {
              mlir::NamedAttrList segment(llvm::cast<mlir::DictionaryAttr>(previous[half]));
              segment.set("base_row",p.get("base_row"));
              segment.set("bank",p.get("bank"));
              segment.set("slices",s.b.getI64ArrayAttr(llvm::ArrayRef<I>(ids).slice(half*2,2)));
              rebound.push_back(segment.getDictionary(&s.context));
            }
            mlir::NamedAttrList binding(p);
            binding.set("segments",s.b.getArrayAttr(rebound));
            p=binding.getDictionary(&s.context);
          }
        }
        node.in[idx] = p;
        // A previously adopted producer view now needs a normal planned
        // materialization; keep its immutable/source binding unchanged.
        if(tightFitConflict)node.stagedInputs[idx]=false;
        for (auto &slot : node.inputSlots[idx]) slot.set(p);
      }
      // Identity aliases do not necessarily set stagedInputs in the
      // first pass. Recheck after all competing operands were allocated.
      if (auto it=localColumnInputs.find({ni,0});it!=localColumnInputs.end()) {
        const auto home=cache.at(it->second);
        const auto &writer=planner.nodes.at(it->second.first);
        if (!home || retainedOutputHomes.count(it->second) || writer.out.at(it->second.second)!=home ||
            node.in.front()!=home || text(home,"hemisphere")!="both" ||
            text(home,"kind")!="fp16_pair_planar" || home.get("planar_read") ||
            home.get("storage_shape") || home.get("storage_offset") || overlap(home,node.in.at(1)))
          throw GraphSramAllocationFailure("paired column operand lost its local producer at "+node.name+
                                           "; replan with both peer columns");
      }
      for (I oi = 0; oi < I(node.outputs.size()); ++oi) {
        Key key{ni, oi};
        if (retainsMxmAccumulator(key)) {
          if (last.count(key)) throw GraphSramAllocationFailure("ACC partial has a MEM reader at "+node.name);
          continue;
        }
        if (!last.count(key))
          continue;
        const auto users=consumersByValue.find(key);
        const auto consumers=users==consumersByValue.end()?llvm::ArrayRef<I>{}:llvm::ArrayRef<I>(users->second);
        auto matmul=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
        bool matmulAdd=false;
        if(matmul) {
          auto prior=matmul.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
          if(isNativeMatmulCast(prior,matmul) &&
             isNativeMatmulAdd(prior.getLhs().getDefiningOp<fc::kernel::VectorAluOp>(),prior))matmul=prior;
        }
        if(matmul && node.in.size()==3) {
          auto product=matmul.getLhs().getDefiningOp<fc::kernel::VectorAluOp>();
          if(isNativeMatmulAdd(product,matmul) && product.getLhs()==node.function.getArgument(0) &&
             product.getRhs()==node.function.getArgument(1) && matmul.getRhs()==node.function.getArgument(2)) {
            matmul=product;matmulAdd=true;
          }
        }
        if(matmul && matmul.getKind()=="head_matmul" && node.in.size()>=2 &&
           !((mxmPartialReads.count({ni,2}) || mxmWholeLhsReads.count({ni,0}) || independentMatrixPorts.count({ni,0})) && constrainedHomes.count(key)) &&
           (node.in[0].get("mxm_lhs_head_rows") || text(node.in[0],"kind")=="token_partition_east_first_planar" || text(node.in[0],"kind")=="fp32_quad_planar" ||
            (text(node.in[0],"kind")=="fp16_pair_planar" && text(node.in[0],"hemisphere")=="both" && slices(node.in[0]).size()==2)) &&
           (text(node.in[1],"kind")=="token_partition_east_first_planar" || text(node.in[1],"kind")=="fp32_quad_planar" ||
            (text(node.in[1],"kind")=="fp16_pair_planar" && text(node.in[1],"hemisphere")=="both" && slices(node.in[1]).size()==2))) {
          // Read matching native head groups where their producers left them.
          // MXM drains across the passive bridge, so only the output ownership
          // changes; no H/D interleave or hemisphere copy is required.
          // Replicated quad-planar matrices also read logical heads 0..H/2
          // on East, unlike the default West-first partitioned inputs.
          node.out[oi]=s.change(node.out[oi],J{{"kind","token_partition_planar"}});
        }
        if(matmulAdd && !mxmPartialReads.count({ni,2}) && node.in.size()==3 &&
           text(node.in[0],"hemisphere")=="both" && text(node.in[1],"hemisphere")=="both" &&
           (node.in[0].get("mxm_lhs_head_rows") || text(node.in[0],"kind")=="fp16_pair_planar" || text(node.in[0],"kind")=="fp32_quad_planar") &&
           (text(node.in[1],"kind")=="fp16_pair_planar" || text(node.in[1],"kind")=="fp32_quad_planar") &&
           (text(node.in[2],"kind")=="token_partition_planar" || text(node.in[2],"kind")=="token_partition_east_first_planar")) {
          // VXM follows the prior sum's owner; the streamed result crosses
          // once to the opposite fabric. Successive K tiles alternate owners
          // instead of copying the partial sum back into mirrored storage.
          node.out[oi]=s.change(node.out[oi],J{{"kind",text(node.in[2],"kind")=="token_partition_planar"?
              "token_partition_east_first_planar":"token_partition_planar"}});
        }
        if (planRetainedRmsNorm(ni,oi) || planRetainedAttention(ni,oi) || planInPlacePointwise(ni,oi) || planGroupedPointwise(ni,oi))
          continue;
        if (oi==3 && llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op)) {
          // The contraction/product phase drains completely before rank-one
          // update begins. If KS has no graph consumer, its SRAM is dead at
          // this boundary (the correction uses the returning MXM stream).
          // Keep observable KS snapshots live; never retire scaled state or
          // correction, which the update still reads.
          const Key productKey{ni,1};
          if(last.count(productKey) && last.at(productKey)==ni) {
            live.erase(productKey);
            node.outputSlots[oi].op->setAttr("ftlpu.product_contraction_lifetime",s.b.getUnitAttr());
            node.accessPlans.push_back(J{{"decision","retire_internal_scaled_matvec_product"},
                {"output",1},{"before_output",3},{"boundary","contraction_drain_before_rank_one"}});
          }
          // The rank-one phase starts only after scaling/contraction drains.
          // Reuse a dead external matrix home, preserving the separately
          // retained scaled matrix. Never overwrite a shared/live snapshot.
          const auto &matrix=node.inputs[0];
          auto home=node.in[0];
          Key matrixKey{-1,-1};
          bool reusable=false;
          if(matrix.external()) reusable=externalVectorHomes.count({ni,0});
          else if(!matrix.refs.empty()) {
            const auto ref=matrix.refs[0];matrixKey={ref.node,ref.output};
            reusable=last.at(matrixKey)==ni && cache.at(matrixKey)==home &&
                planner.nodes[ref.node].outputs[ref.output].shape==matrix.shape;
            for(I j=0;reusable && j<matrix.size();++j)
              reusable=matrix.refs[j].node==ref.node && matrix.refs[j].output==ref.output && matrix.refs[j].index==j;
          }
          // Non-overlapping rows still share one MEM ICU queue. The update
          // writes must not interleave with K or broadcast-table reads.
          for(I operand=1;operand<I(node.in.size());++operand)
            if(overlap(home,node.in[operand]))reusable=false;
          for(auto workspace:node.workspaces)
            if(overlap(home,workspace))reusable=false;
          const auto sameSource=[&](const Tensor &t) {
            return t.external() && (t.constant==matrix.constant ||
                (!planner.isArgument(t) && !planner.isArgument(matrix) && t.dtype==matrix.dtype && t.data==matrix.data));
          };
          for(I future=ni+1;future<I(planner.nodes.size());++future)
            for(const auto &t:planner.nodes[future].inputs)
              if(sameSource(t))reusable=false;
          for(const auto &t:finals)if(sameSource(t))reusable=false;
          const auto intersects=[&](mlir::DictionaryAttr other) {
            return overlap(home,other)
                && field(home,"base_row")<field(other,"base_row")+field(other,"instruction_count")
                && field(other,"base_row")<field(home,"base_row")+field(home,"instruction_count");
          };
          for(const auto &entry:externalVectorHomes)
            if(entry.first.first>=ni && entry.first!=Key{ni,0} && intersects(entry.second))reusable=false;
          for(const auto &entry:live)
            if(intersects(entry.second) && entry.first!=matrixKey &&
                !(entry.first.first==-2 && entry.second==home))reusable=false;
          // Reusing the old state extends its physical residency to the
          // updated state's last consumer. A head group may now be a graph
          // output and must survive later FFN pages/private workspaces.
          // The old matrix's lifetime alone cannot prove this reuse safe.
          for(I future=ni+1;future<=last.at(key) && future<I(planner.nodes.size());++future)
            for(auto workspace:planner.nodes[future].workspaces)
              if(intersects(workspace))reusable=false;
          for(const auto &busy:exclusiveReadQueues)
            if(busy.owner!=key && ni<=busy.end && last.at(key)>=busy.begin && overlap(home,busy.p))
              reusable=false;
          if(reusable) {
            node.outputSlots[oi].set(home);node.out[oi]=home;
            cache[key]=live[key]=home;
            continue;
          }
        }
        // Choose the consumer layout at the L2 producer. Four physical rows
        // hold one D32 tile; alternate their bank without duplicating K.
        if(auto norm=llvm::dyn_cast<fc::tensor::L2NormTaskOp>(node.outputSlots[oi].op);
            norm && norm.getInput().getType().getDimSize(1)==128 && norm->hasAttr("native_input_groups")) {
          bool used=false, onlyGram=true;
          for(auto &consumer:planner.nodes) for(I operand=0;operand<I(consumer.inputs.size());++operand) {
            if(!llvm::any_of(consumer.inputs[operand].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;})) continue;
            used=true;
            if(!consumer.module) { onlyGram=false; continue; }
            const auto &view=consumer.inputs[operand];
            onlyGram &= view.size()==node.outputs[oi].size();
            for(I j=0;onlyGram && j<view.size();++j)
              onlyGram &= view.refs[j].node==ni && view.refs[j].output==oi && view.refs[j].index==j;
            onlyGram &= operand<=1 && !consumer.inputSlots[operand].empty() && llvm::all_of(consumer.inputSlots[operand],[](const auto &slot){
              auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op); return op && (op.getKind()=="weighted_gram" || op.getKind()=="cross_gram" || op.getKind()=="head_last_row_scale_transpose");
            });
          }
          auto groups=norm->getAttrOfType<mlir::ArrayAttr>("native_input_groups");
          bool paired=groups && !groups.empty() && groups.size()%2==0 && integer(norm,"native_input_rows")==32;
          for(I g=0;paired && g<I(groups.size());++g) {
            auto descriptor=llvm::cast<mlir::DictionaryAttr>(groups[g]);
            auto source=descriptor.getAs<mlir::DictionaryAttr>("placement");
            paired=source && !descriptor.getAs<mlir::ArrayAttr>("chunks") &&
                (text(source,"hemisphere")=="east")== (g%2==0);
          }
          auto wide=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.sxm_wide");
          auto split=(*node.module)->getAttrOfType<mlir::BoolAttr>("ftlpu.l2_head_partition");
          if(used && onlyGram && paired && wide && wide.getValue() && split && split.getValue()
              && s.target.throughput().mxm_weight_activation_overlap_enabled)
            node.out[oi]=s.change(node.out[oi],J{{"bank_tile_rows",4}});
        }
        std::vector<mlir::DictionaryAttr> busy;
        for(const auto& slots:node.inputSlots)for(const auto& slot:slots)
          if(auto words=slot.op->getAttrOfType<mlir::ArrayAttr>("native_window_words"))
            for(auto word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if(!llvm::is_contained(busy,p))busy.push_back(p);
            }
        for(I operand=0;operand<I(node.in.size());++operand) {
          auto home=node.in[operand];
          const bool legal=llvm::all_of(slices(home),[&](I id) {
            return id>=0 && id<s.target.memory().slices_per_hemisphere;
          });
          if(legal)busy.push_back(home);
          else if(node.stagedInputs[operand]) {
            // A direct native reader can retain its standalone prototype
            // while consuming actual producer word descriptors. Reserve the
            // physical producer queues, never nonexistent prototype slices.
            for(const auto& ref:node.inputs[operand].refs)
              if(auto p=cache.find({ref.node,ref.output});p!=cache.end() &&
                  !llvm::is_contained(busy,p->second))busy.push_back(p->second);
          } else throw GraphSramAllocationFailure("unassigned native operand: "+node.name);
        }
        const bool compactChain=node.function->hasAttr("ftlpu.vector_register_temporaries") &&
            llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op);
        llvm::SmallVector<mlir::Operation*> outputChain;
        if(compactChain) {
          outputChain.push_back(node.outputSlots[oi].op);
          for(size_t step=0;step<outputChain.size();++step)
            for(auto operand:outputChain[step]->getOperands())
              if(auto *producer=operand.getDefiningOp();producer &&
                  producer->hasAttr("ftlpu.vector_register_result") &&
                  !llvm::is_contained(outputChain,producer))outputChain.push_back(producer);
          // Separate ALU chains drain before the next chain starts. Keep
          // the queue exclusions of this chain's ingress; live[] continues
          // to protect the SRAM bytes of every other input and output.
          busy.clear();
          for(I input=0;input<I(node.in.size());++input)
            if(llvm::any_of(node.inputSlots[input],[&](const auto& slot) {
                return llvm::is_contained(outputChain,slot.op);
              }))busy.push_back(node.in[input]);
        }
        reserveMatrixPeers(key,busy);
        for(auto input:node.in)
          if(auto segments=input.getAs<mlir::ArrayAttr>("flash_source_segments"))
            for(auto segment:segments)busy.push_back(llvm::cast<mlir::DictionaryAttr>(segment));
        for(auto input:node.in)
          if(auto segments=input.getAs<mlir::ArrayAttr>("projection_source_segments"))
            for(auto segment:segments)busy.push_back(llvm::cast<mlir::DictionaryAttr>(segment));
        if (node.projectionPageFamily>=0 && text(node.out[oi],"kind")=="fp32_hemisphere_pair_planar")
          reservePairedSumPeers(key,consumers,busy);
        reserveProjectionConvQueues(ni,busy);
        if(node.projectionSolvePeer>=0) {
          auto peerQueues=projectionSolveQueues(node.projectionSolvePeer);
          busy.insert(busy.end(),peerQueues.begin(),peerQueues.end());
        }
        // Native head scaling reads V from per-word producer descriptors,
        // not from its standalone input prototype. Its pipelined writes must
        // not share those actual MEM ICU queues, even at disjoint addresses.
        if (auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
          if (auto words=op->getAttrOfType<mlir::ArrayAttr>("solve.value_words"))
            for (auto word:words) {
              auto p=llvm::cast<mlir::DictionaryAttr>(word).getAs<mlir::DictionaryAttr>("placement");
              if (std::find(busy.begin(),busy.end(),p)==busy.end()) busy.push_back(p);
            }
        // Returned intermediates can still feed a later ALU in this region.
        // Moving their homes must preserve separate read/write ICU queues,
        // not merely disjoint SRAM rows (e.g. softmax denominator and result).
        if (llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
          for (I other=0; other<I(node.out.size()); ++other)
            if (other!=oi && (!compactChain || llvm::any_of(outputChain,[&](auto *op) {
                  return llvm::any_of(op->getOperands(),[&](auto value) {
                    return value.getDefiningOp()==node.outputSlots[other].op;
                  });
                }))) busy.push_back(node.out[other]);
        if(node.function->hasAttr("ftlpu.native_silu_multiply"))
          for(const auto &operand:node.inputs)for(const auto &ref:operand.refs) {
            auto home=cache.find({ref.node,ref.output});
            if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())busy.push_back(home->second);
          }
        if (llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op)) {
          // Packed scale/beta ingress finishes before contraction starts;
          // all following phases consume the private broadcast tables.
          // Their source queues can therefore accept results at disjoint
          // rows. allocate() still protects live source SRAM addresses.
          busy.clear();
          const I heads=node.inputs[2].shape[0];
          for(I operand=0;operand<I(node.in.size());++operand) {
            // KS is written only during contraction, before any query read.
            // For a one-head tile the correction broadcast also finishes
            // before readout starts. Different addresses on the query queue
            // are therefore legal for these two phase-local results.
            const bool queryAfterResult=operand==5 && (oi==1 || (oi==2 && heads==1));
            if(operand!=1 && operand!=4 && !queryAfterResult)busy.push_back(node.in[operand]);
          }
          if(oi>=3) {
            // Updated-state writes and readout both start after all original
            // matrix and V reads drain. Only K and Q remain public readers.
            busy={node.in[2]};
            if(node.in.size()>5)busy.push_back(node.in[5]);
          }
        }
        for(auto workspace:node.workspaces) {
          auto contraction=llvm::dyn_cast<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op);
          // Correction expansion starts after the contraction drain. KS is
          // never read from MEM by that phase; its optional public snapshot
          // still has live storage, but need not reserve an idle ICU queue.
          if(contraction && oi==1 &&
              (workspace==contraction->getAttr("correction_table") ||
               workspace==contraction->getAttr("correction_table_alt")))continue;
          // Scale and beta tables are read only by the earlier contraction.
          // Their SRAM is still reserved, but their queues are idle during
          // rank-one update/readout; correction tables remain concurrent.
          if(contraction && oi>=3 &&
              (workspace==contraction->getAttr("scale_table") ||
               workspace==contraction->getAttr("coefficient_table")))continue;
          busy.push_back(workspace);
        }
        // Direct planar RMSNorm reads later feature words while the SXM taps
        // earlier words into its replay buffer. Reserve distinct MEM ICU
        // queues at the producer, even when the SRAM rows do not overlap.
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          if(!consumer.module || consumer.inputs.empty() ||
             !consumer.function->hasAttr("ftlpu.norm_retained_matrix_input") ||
             !llvm::any_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
          consumer.function.walk([&](fc::tensor::RmsNormTaskOp norm) {
            if(norm.getInput().getType().getDimSize(0)!=32)return;
            auto scratch=norm.getScratchAllocations();
            if(!scratch.empty())busy.push_back(llvm::cast<mlir::DictionaryAttr>(scratch[0]).getAs<mlir::DictionaryAttr>("placement"));
          });
        }
        // Shared-D products and native SiLU chains read multiple producer
        // homes concurrently. Reserve independent operand queues at their
        // producers, without staging them.
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          // Synthetic view/materialization nodes have no native function.
          if(!consumer.module) continue;
          bool hasScale=false,hasMatmul=false;
          consumer.function.walk([&](fc::kernel::VectorAluOp op) {
            hasScale |= op.getKind()=="head_last_row_scale_transpose";
            hasMatmul |= op.getKind()=="head_matmul";
          });
          const auto packedUpdate=consumer.function->getAttrOfType<mlir::BoolAttr>("ftlpu.vector_packed_update");
          const bool distinctOperands=consumer.function->hasAttr("ftlpu.vector_scalar_layout") ||
              consumer.function->hasAttr("ftlpu.vector_independent_ports") ||
              (packedUpdate && packedUpdate.getValue());
          if(!(hasScale && hasMatmul) && !consumer.function->hasAttr("ftlpu.native_silu_multiply") && !distinctOperands)continue;
          for(I i=0;i<I(consumer.inputs.size());++i) {
            auto &operand=consumer.inputs[i];
            // Segments of one SiLU operand are read consecutively, so they
            // may share a queue at distinct addresses. Only the other operand
            // is simultaneous; spreading every segment over new queues can
            // also push the norm's return path onto its feedback SR fabric.
            if((consumer.function->hasAttr("ftlpu.native_silu_multiply") || distinctOperands) &&
                llvm::any_of(operand.refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
            // The FU reads an explicitly gathered operand from its staging
            // queue. Its scattered source rows have already been consumed.
            if(explicitGathers.count({user,i})) {
              busy.push_back(consumer.in[i]);
              continue;
            }
            for(const auto &ref:operand.refs) {
              auto home=cache.find({ref.node,ref.output});
              if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())busy.push_back(home->second);
            }
          }
        }
        // ScaledMatvec overlaps successive heads: a previous head's delta
        // broadcast can still read while KS/readout writes the next result.
        // Separate result queues, even when their SRAM row ranges differ.
        if (llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op))
          for (I prior=0; prior<oi; ++prior)
            if (oi<3 || prior!=1)
              busy.push_back(node.out[prior]);
        // A streamed Gram epilogue reads its coefficient while the final K
        // activation domain is still live. Plan the producer's final home
        // on independent ICU queues; different SRAM rows are insufficient.
        // This keeps the fused SXM output native instead of copying it at A.
        // Pipelined head_scale likewise broadcasts beta while native V reads
        // are active; choose beta's producer home off the V ICU queues.
        for (I user:consumers) {
          auto &consumer=planner.nodes[user];
          if (consumer.inputs.size()<2 || consumer.inputSlots.size()<2 ||
              consumer.inputSlots[1].empty()) continue;
          if (!llvm::all_of(consumer.inputSlots[1],[](const auto &slot) {
                auto op=llvm::dyn_cast<fc::kernel::VectorAluOp>(slot.op);
                return op && (op.getKind()=="head_last_row_scale_transpose" || op.getKind()=="head_scale" || (op.getKind()=="unit_lower_solve" || op.getKind()=="unit_lower_solve_blocked") || (op.getKind()=="weighted_gram" && op.getRhs().getType().getElementType().isBF16()));
              })) continue;
          if (!llvm::any_of(consumer.inputs[1].refs,[&](const Ref &ref) {
                return ref.node==ni && ref.output==oi;
              })) continue;
          for (const auto &ref : consumer.inputs[0].refs) {
            auto home=cache.find({ref.node,ref.output});
            if (home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end())
              busy.push_back(home->second);
          }
        }
        for(I user:consumers) {
          auto &consumer=planner.nodes[user];
          if(consumer.inputs.size()!=3 || consumer.inputSlots.size()!=3 || consumer.inputSlots[0].empty()) continue;
          auto contraction=llvm::dyn_cast<fc::kernel::VectorAluOp>(consumer.inputSlots[0][0].op);
          if(!contraction || contraction.getKind()!="cross_gram") continue;
          if(!llvm::any_of(consumer.inputs[2].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;})) continue;
          for(I operand=0;operand<2;++operand) for(const auto &ref:consumer.inputs[operand].refs) {
            auto home=cache.find({ref.node,ref.output});
            if(home!=cache.end() && std::find(busy.begin(),busy.end(),home->second)==busy.end()) busy.push_back(home->second);
          }
        }
        if(oi==4 && llvm::isa<fc::kernel::ScaledMatvecOp>(node.outputSlots[oi].op))
          // Readout returns while the next updated-state tile still drains.
          // Different rows cannot make two commands share this MEM ICU.
          busy.push_back(node.out[3]);
        if (node.ffn) {
          // The FFN result is written by Down after Gate/Up have retired.
          // Protect Down's live operand queues, rather than every queue that
          // was used earlier anywhere inside the composite operator.
          busy.clear();
          auto down=llvm::cast<fc::tensor::MatmulTaskOp>(node.outputSlots[oi].op);
          for (auto array : {down.getLhsAllocations(),down.getRhsAllocations()})
            for (auto a : array) {
              auto p=llvm::cast<mlir::DictionaryAttr>(a).getAs<mlir::DictionaryAttr>("placement");
              busy.push_back(p);
              // Logical weight stream slices can differ from their physical
              // C2C page homes. Down reads partial sums while reading weights,
              // so exclude every physical page queue, not only logical IDs.
              if(auto storage=p.getAs<mlir::ArrayAttr>("page_storage_slices"))
                if(auto banks=p.getAs<mlir::ArrayAttr>("page_banks")) {
                  std::set<I> used;
                  for(auto b:banks)used.insert(llvm::cast<mlir::IntegerAttr>(b).getInt());
                  V ids;for(auto id:storage)ids.push_back(llvm::cast<mlir::IntegerAttr>(id).getInt());
                  for(I bank:used)busy.push_back(s.change(p,J{{"slices",s.array(ids)},{"bank",bank}}));
                }
            }
        }
        if (auto output = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
            output && output.getKind() == "output") {
          // A composite attention result is produced only after Q/K/RoPE,
          // softmax and PV have retired. Respect the native late-stage plan
          // instead of treating every scratch queue as live at O projection.
          busy.clear();
          for (auto entry : output.getMemoryPlan())
            if (entry.getName().strref() != "result")
              if (auto p = llvm::dyn_cast<mlir::DictionaryAttr>(entry.getValue())) busy.push_back(p);
          node.function.walk([&](fc::tensor::SigmoidMultiplyTaskOp gate) {
            busy.push_back(gate.getMemoryPlan().getAs<mlir::DictionaryAttr>("gated_context"));
          });
        }
        // A narrow projection used exclusively by token-partitioned vector
        // consumers can scatter its first output word directly at the MXM
        // stream egress. Padded feature words must have no live consumers.
        if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
            projection && projection.getKind() == "linear" && node.projectionSolvePeer<0
            && s.target.memory().hemispheres == 2
            && s.target.throughput().mxm_rows == s.target.memory().bytes_per_word
            && node.outputs[oi].shape == V{s.target.throughput().mxm_rows,
                                          2 * s.target.memory().bytes_per_word}) {
          const I word = s.target.memory().bytes_per_word;
          auto policy = fc::target::mxm_execution_policy_from_operation(projection.getOperation());
          if (mlir::failed(policy)) throw std::runtime_error("invalid projection execution policy");
          const auto inputType = llvm::cast<mlir::RankedTensorType>(projection.getInput().getType());
          const auto weightType = llvm::cast<mlir::RankedTensorType>(projection.getWeight().getType());
          auto strategy = fc::target::plan_mxm_execution_strategy(
              {node.outputs[oi].shape[0], node.outputs[oi].shape[1], inputType.getShape()[1],
               inputType.getElementType().isBF16(), weightType.getElementType().isInteger(8),
               true, true}, s.target, *policy);
          bool eligible = mlir::succeeded(strategy) && strategy->uses_local_dequant(), used = false;
          for (auto &consumer : planner.nodes)
            for (auto &input : consumer.inputs)
              for (auto ref : input.refs) if (ref.node == ni && ref.output == oi) {
                used = true;
                eligible &= consumer.function && (consumer.function->hasAttr("ftlpu.vector_token_partition")
                    || consumer.function->hasAttr("ftlpu.vector_bf16_token_halves"))
                    && ref.index % (2 * word) < word;
              }
          for (auto &output : finals)
            for (auto ref : output.refs)
              if (ref.node == ni && ref.output == oi) eligible = false;
          if (used && eligible)
            node.out[oi] = s.change(node.out[oi], J{{"kind", "token_partition_planar"},
                {"instruction_count", s.target.throughput().mxm_rows}});
        }
        // A direct graph output keeps its public single-bank layout. Internal
        // page sums can explicitly request striped writes in their saved Plan;
        // the bias reader also supports two local MXM writers. Tight-fit plans
        // retain compact results when other live values need the second bank.
        // Only the terminal, unconsumed BF16 result may use diagnostic
        // row pieces. The allocator reserves both banks before choosing rows.
        bool pairedDrain=false;
        if (oi==0 && (finals.size()==1 || (planner.columnQK && planner.splitMxmResults &&
            (last.at(key)<I(planner.nodes.size()) || planner.exposeValueProjection))) && node.outputs[oi].dtype=="bf16" &&
            (node.residentWaveHead>=0 || ((planner.packActivationScales || planner.splitMxmResults) && residentPageRoute(node)) ||
             (ni+1==I(planner.nodes.size()) && finals.front().shape==node.outputs[oi].shape)) &&
            text(node.out[oi],"kind")=="fp16_hemisphere_pair_planar") {
          auto task=llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
          pairedDrain=task && task.getConfig().contains("paired_planar_drain");
        }
        if (pairedDrain || stripedPageSumSources.count(key) ||
            (last.at(key)<I(planner.nodes.size()) && canStripeProjectionResult(node,oi,consumers)))
          node.out[oi]=s.change(node.out[oi],J{{"bank_tile_rows",node.outputs[oi].shape[0]}});
        if(node.localNormalizationRows)preferPassiveNormOutput(ni,oi,consumers);
        const bool partition = node.function->hasAttr("ftlpu.vector_token_partition");
        // Mirrored RMSNorm needs both column halves. Place the producer
        // farther from the VXM boundary than that consumer's input so one
        // inward read can tap the local home and continue to the other side.
        // allocate() still proves lifetime/capacity and excludes active queues.
        if(text(node.out[oi],"kind")=="fp16_hemisphere_pair_planar") {
          I inputGroup=-1;
          for(const auto &consumer:planner.nodes) {
            if(consumer.inputs.empty() || consumer.inputSlots.empty() || consumer.inputSlots[0].size()!=1)continue;
            auto norm=llvm::dyn_cast<fc::tensor::RmsNormTaskOp>(consumer.inputSlots[0][0].op);
            if(!norm)continue;
            auto planar=norm.getConfig().getAs<mlir::BoolAttr>("planar_streaming");
            if(!planar || !planar.getValue())continue;
            if(llvm::none_of(consumer.inputs[0].refs,[&](const Ref &ref){return ref.node==ni && ref.output==oi;}))continue;
            for(I slice:slices(consumer.in[0]))inputGroup=std::max(inputGroup,slice/s.group);
          }
          if(inputGroup>=0) {
            const auto storage=s.target.activation_storage_slices();
            for(size_t pair=0;pair+1<storage.size();pair+=2)
              if(storage[pair]/s.group>inputGroup && storage[pair+1]==storage[pair]+1) {
                node.out[oi]=s.change(node.out[oi],J{{"slices",s.array({storage[pair],storage[pair+1]})}});
                break;
              }
          }
        }
        const Key partitionKey{node.parallel, oi};
        if(scoreStripe.count(key))
          for(auto prior:pairedWindows.at(tileReaders.at(key).front().first).scores)
            if(prior.first<ni)busy.push_back(cache.at(prior));
        if(windowOwner.count(ni)) {
          const auto &window=pairedWindows.at(windowOwner.at(ni));
          if(ni==window.scale)for(auto src:window.scores)busy.push_back(cache.at(src));
          else {
            // Peak and its tap are held for the entire exponential command.
            // Neither may share an ICU with any stripe of the score input.
            I parent=ni==window.maximum || ni==window.peak || ni==window.shifted?window.scale:window.shifted;
            for(auto h:windowHomes.at(parent))busy.push_back(h);
            if(ni==window.shifted)for(auto h:windowHomes.at(window.peak))busy.push_back(h);
          }
        }
        // Each simultaneous channel group has its own set of MEM read queues.
        if(auto it=packedChainUsers.find(key);it!=packedChainUsers.end()) {
          auto &spec=packedChains.at(it->second);
          for(auto [peer,lane]:spec.columns)
            if(peer.first<ni && (key==spec.scalar || lane!=spec.columns.at(key)))
              busy.push_back(cache.at(peer));
        }
        if(packedChains.count(ni)) {
          busy.insert(busy.end(),node.workspaces.begin(),node.workspaces.end());
          const I words=node.outputs[oi].size()/(64*packedChains.at(ni).count);
          node.out[oi]=s.change(node.out[oi],J{{"instruction_count",words}});
        }
        excludeProjectionBands(ni,busy);
        if(node.projectionPageSum)excludeProjectionBands(ni+1,busy);
        // Retained slices are read by this task together with its logical
        // input. A lifetime check excludes overlapping addresses only. The
        // result also needs a different single-port queue, even at other rows.
        if (node.function->hasAttr("ftlpu.previous_row_chain_input")) {
          auto &producer=planner.nodes.at(ni-1);
          const I stride=producer.inputs.size()+1;
          auto homes=producer.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          if (!homes || homes.empty() || homes.size()%stride)
            throw GraphSramAllocationFailure("return to planning: missing retained row ports at "+node.name);
          for (I port=stride-1;port<I(homes.size());port+=stride)
            busy.push_back(llvm::cast<mlir::DictionaryAttr>(homes[port]));
        }
        if(auto it=delayedHalves.find(ni);it!=delayedHalves.end())
          busy.push_back(cache.at({it->second,-502}));
        if(auto it=delayedRows.find(ni);it!=delayedRows.end()) {
          for(I port:{-501,-503,-505})busy.push_back(cache.at({it->second.first,port}));
        }
        // A direct FP32 word view keeps the producer's queues. Reserve the
        // consumer's simultaneous ports (including already bound C2C inputs)
        // before choosing the result home, just as for a joined tensor.
        if ((node.outputs[oi].dtype=="f32" && competingReadPorts.count(key)) ||
            (planner.columnQK && planner.splitMxmResults && competingReadPorts.count(key)))
          busy=sharedReadExclusions(key,std::move(busy));
        if(!partition && planner.directColumnRows && node.projectionPageSum)
          sizeRetainedPageSum(key,consumers,node.out[oi]);
        mlir::DictionaryAttr dest;
        if (!partition && oi==0 && node.projectionPageFamily>=0 && consumers.size()==2 &&
            planProjectionBands(key,consumers,busy,dest)) {
          // The primary and all three auxiliary queues are bound together.
        } else if (partition && partitionOutputHomes.count(partitionKey)) {
          dest = s.change(partitionOutputHomes.at(partitionKey), J{{"hemisphere", "east"},
              {"instruction_count", field(node.out[oi], "instruction_count")}});
          cache[key] = live[key] = dest;
        } else if (partition) {
          auto prototype = s.change(node.out[oi], J{{"hemisphere", "both"}});
          if (ni + 1 < I(planner.nodes.size()) && planner.nodes[ni+1].parallel == node.parallel) {
            auto &peer = planner.nodes[ni+1];
            busy.insert(busy.end(), peer.in.begin(), peer.in.end());
            busy.insert(busy.end(), peer.workspaces.begin(), peer.workspaces.end());
            last[key] = std::max(last[key], last[{ni+1,oi}]);
          }
          auto home = allocate(key, node.outputs[oi], "both", 1, prototype, busy);
          partitionOutputHomes[partitionKey] = home;
          dest = s.change(home, J{{"hemisphere", "west"}});
          cache[key] = dest; // live retains both halves until their final consumer
        } else if (auto projection = llvm::dyn_cast<fc::tensor::ProjectionTaskOp>(node.outputSlots[oi].op);
                   projection && projection.getKind() == "output"
                   && [&] {
                     const auto p = node.out[oi];
                     const I begin = field(p, "base_row"), end = begin + field(p, "instruction_count");
                     // The native attention allocator has already checked O
                     // against its live context. Earlier Q/K/RoPE scratch is
                     // retired here; only retained values and later kernels
                     // can invalidate this late result placement.
                     for (const auto &entry : live)
                       if (overlap(p, entry.second)
                           && begin < field(entry.second,"base_row") + field(entry.second,"instruction_count")
                           && field(entry.second,"base_row") < end) return false;
                     for (auto h : {"east", "west"})
                       if (text(p,"hemisphere") == h || text(p,"hemisphere") == "both")
                         for (I slice : slices(p))
                           for (auto r : nativeTimed[{h,slice}])
                             if (r.node > ni && r.node <= last[key]
                                 && begin < r.end && r.begin < end) return false;
                     return true;
                   }()) {
          dest = node.out[oi];
          cache[key] = live[key] = dest;
        } else
        if (node.recurrent && oi == 1) {
          dest = recurrentStates.at(ni);
          cache[key] = dest;
        } else
          try {
            dest = allocate(key, node.outputs[oi], node.recurrent ? text(node.out[oi],"hemisphere") : "west",
                            !scalar(node.out[oi]), node.out[oi], busy);
          } catch (const std::runtime_error &) {
            if (!llvm::isa<fc::kernel::VectorAluOp>(node.outputSlots[oi].op))
              throw;
            // A VXM result can drain to either hemisphere. Spread long-lived
            // reduction outputs instead of introducing an archive transfer.
            auto alternate = s.change(
                node.out[oi],
                J{{"hemisphere", text(node.out[oi], "hemisphere") == "west"
                                     ? "east"
                                     : "west"}});
            dest = allocate(key, node.outputs[oi], "west", !scalar(alternate),
                            alternate, busy);
          }
        if (auto *owner = node.outputSlots[oi].op;
            owner->hasAttr("native_input_groups")) {
          const I tokens = integer(owner, "native_input_rows");
          dest = s.change(dest, J{{"storage_shape", s.array(
              {tokens, node.outputs[oi].size() / tokens})}});
          cache[key] = live[key] = dest;
        }
        if(auto user=packedChainUsers.find(key);user!=packedChainUsers.end() &&
            packedChains.at(user->second).scalar==key) {
          // All coefficient copies tap one outward result at different SR groups.
          auto &copies=scaleCoefficients[user->second];
          copies={dest};
          const I count=packedChains.at(user->second).count;
          for(I c=1;c<count;++c) {
            Key extra{ni,-100-c};
            last[extra]=user->second;
            busy.push_back(copies.back());
            copies.push_back(allocate(extra,node.outputs[oi],"both",0,dest,busy,copies));
          }
          llvm::sort(copies,[](auto a,auto b){return slices(a).front()<slices(b).front();});
          llvm::SmallVector<mlir::Attribute> taps;
          for(auto h:copies)taps.push_back(h);
          node.function->setAttr("native_scale_taps",s.b.getArrayAttr(taps));
        }
        if(auto it=packedChains.find(ni);it!=packedChains.end()) {
          auto &stripes=scaleStripes[ni];
          stripes={dest};
          const I count=it->second.count;
          for(I c=1;c<count;++c) {
            Key extra{ni,-200-c};
            last[extra]=last.at(key);
            busy.push_back(stripes.back());
            auto home=allocate(extra,node.outputs[oi],"both",1,dest,busy);
            // Each stripe has its own output binding. The C2C loader
            // validates and reads the pieces per bank in logical order.
            stripes.push_back(home);
          }
          llvm::SmallVector<mlir::Attribute> outputs;
          for(auto h:stripes)outputs.push_back(h);
          node.function->setAttr("native_scale_outputs",s.b.getArrayAttr(outputs));
        }
        if(windowOwner.count(ni)) {
          const auto &window=pairedWindows.at(windowOwner.at(ni));
          if(ni==window.scale || ni==window.shifted || ni==window.cast || ni==window.peak) {
            auto &homes=windowHomes[ni];
            homes={dest};
            const bool peak=ni==window.peak;
            auto pattern=peak?dest:s.change(dest,J{{"instruction_count",s.target.memory().bytes_per_word}});
            const I count=peak?2:I(window.scores.size());
            for(I c=1;c<count;++c) {
              const Key extra{ni,-300-c};
              last[extra]=last.at(key);
              busy.push_back(homes.back());
              homes.push_back(allocate(extra,node.outputs[oi],"both",1,pattern,busy,
                                       peak?homes:std::vector<mlir::DictionaryAttr>{}));
            }
            llvm::SmallVector<mlir::Attribute> ports;
            for(auto h:homes)ports.push_back(h);
            if(peak) {
              if(slices(homes.back()).front()<slices(dest).front())std::swap(ports[0],ports[1]);
              node.function->setAttr("native_scale_taps",s.b.getArrayAttr(ports));
            } else node.function->setAttr("window_writes",s.b.getArrayAttr(ports));
            if(ni==window.cast) {
              mlir::NamedAttrList attrs(dest);
              attrs.set("window_tiles",s.b.getArrayAttr(ports));
              cache[key]=attrs.getDictionary(&s.context);
            }
          }
        }
        node.outputSlots[oi].set(dest);
        node.out[oi] = dest;
      }
      if(node.function)if(auto planes=node.function->getAttrOfType<mlir::DenseI64ArrayAttr>(
          "ftlpu.row_chain_planes")) {
        std::vector<mlir::DictionaryAttr> ports=node.in;
        ports.insert(ports.end(),node.out.begin(),node.out.end());
        const auto width=ports.size();
        if(!width || planes.size()%width)throw GraphSramAllocationFailure(
            "incomplete paired row port binding at "+node.name);
        llvm::SmallVector<mlir::Attribute> scratch;
        // A shared scratch has the same lifetime and queue exclusions
        // as a private one. Its writer still assembles all logical rows.
        const bool keep=node.function->hasAttr("ftlpu.keep_row_chain_output") ||
            node.function->hasAttr("ftlpu.share_row_chain_output");
        const bool subdivide=node.function->hasAttr("ftlpu.subdivide_row_chains");
        const bool streamPairs=node.function->hasAttr("ftlpu.stream_quarter_pairs");
        const auto prev=node.function->getAttrOfType<mlir::IntegerAttr>("ftlpu.previous_row_chain_input");
        std::map<I,mlir::DictionaryAttr> retained;
        const I later=rowMode!=DelayedRowMode::None && width==2 && planes.size()==6 ?
            (keep ? secondRowReader(ni) : localPairReader(ni)) : -1;
        const I nextHalf=rowMode==DelayedRowMode::WholeAndSplit &&
            !keep && width==3 && planes.size()==3 ?
            halfReader(ni) : -1;
        const I word=s.target.memory().bytes_per_word;
        const bool terminal=tryTerminalBands &&
            !keep && later<0 && width==2 && planes.size()==6 && pairedSumRounds.count(ni) &&
            word>0 && word%4==0 && node.outputs.front().shape==V{pageSumRows(),2*word} &&
            !node.deviceTaskDrain && !node.materializedView && node.parallel<0 &&
            node.activationWindow<0 && !node.function->hasAttr("ftlpu.imem_drain_after") &&
            node.pairedColumnReader>=0 && node.pairedColumnReader<=1 &&
            finals.size()==1 && externalOutputs.count(0) && !planner.persistentAttentionOutputs.count(0) &&
            !consumersByValue.count({ni,0}) && !retainedOutputHomes.count({ni,0}) &&
            last.count({ni,0}) && last.at({ni,0})==I(planner.nodes.size()) &&
            planes[0]==4 && planes[1]==2 && planes[2]==4 && planes[3]==2 &&
            planes[4]==4 && planes[5]==2;
        if(terminal)terminalBands.insert(ni);
        if(nextHalf>=0) {
          reservedDelayedRows=true;
          delayedHalves.emplace(nextHalf,ni);
          boundHalfReaders.push_back(ni);
          boundHalfReaders.push_back(nextHalf);
        }
        if(later>=0) {
          reservedDelayedRows=true;
          delayedRows.emplace(later,Key{ni,keep?1:0});
        }
        if(auto it=delayedRows.find(ni);it!=delayedRows.end()) {
          const auto [from,arg]=it->second;
          auto &src=planner.nodes.at(from);
          const auto main=src.out.at(0);
          const auto inputHome=node.in.at(arg);
          const I rows=node.inputs.at(arg).shape.at(0);
          auto exact=[&](Node &reader,I port) {
            auto in=reader.in.at(port);
            auto &slots=reader.inputSlots.at(port);
            return !slots.empty() && (in==main ||
                in==withPlanarRead(main,ReadPlan{rows,2,0,rows,1,0,rows})) &&
                llvm::all_of(slots,[&](const auto &slot){return slot.op && slot.get()==in;});
          };
          bool direct=cache.at({from,0})==main && width==3 && !prev &&
              text(main,"hemisphere")=="both" && text(main,"kind")==(arg?"fp32_quad_planar":"fp16_pair_planar") &&
              !retainedOutputHomes.count({from,0}) &&
              !main.get("storage_shape") && !main.get("storage_offset") &&
              !main.get("native_read_home") && !main.get("planar_read") &&
              !field(main,"bank_tile_rows") && field(main,"instruction_count")==rows*2 &&
              (!arg || exact(planner.nodes.at(from+1),0)) && exact(node,arg) &&
              !overlap(inputHome,node.in.at(1-arg)) && !overlap(inputHome,node.out.at(0));
          for(I h=0;h<3;++h) {
            const auto entry=cache.at({from,-501-2*h});
            if(field(entry,"instruction_count")!=rows/4 ||
               llvm::any_of(ports,[&](auto other){return overlap(entry,other);}))direct=false;
          }
          if(direct) {
            for(I h=0;h<3;++h) {
              auto entry=cache.at({from,-501-2*h});
              ports.push_back(entry);
              retained[3*h+arg]=entry;
            }
            src.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
            node.function->setAttr(arg?"ftlpu.retained_row_rhs":"ftlpu.retained_row_lhs",s.b.getUnitAttr());
          }
        }
        if(prev) {
          auto &src=planner.nodes.at(ni-1);
          const I sourceWidth=src.inputs.size()+1;
          auto old=src.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          auto port=node.in.at(prev.getInt());
          const auto first=src.out.at(0);
          if(node.inputs.size()==2) {
            const auto rhs=node.inputs[1].refs.front();
            const bool local=node.projectionPageSum && localSumRhs.count(ni);
            if(node.projectionPageSum && (!local || localSumRhs.at(ni).source!=Key{rhs.node,rhs.output}))
              throw GraphSramAllocationFailure("return to planning: missing native page sum pair at "+node.name);
            if(prev.getInt()!=0 || port!=first || text(port,"hemisphere")!="both" ||
               text(node.in.at(1),"hemisphere")!="both" ||
               text(port,"kind")!="fp32_quad_planar" ||
               text(node.in.at(1),"kind")!=(local?"fp32_hemisphere_pair_planar":"fp32_quad_planar") ||
               node.in.at(1)!=(local?localRowSumView(ni,1):planner.nodes.at(rhs.node).out.at(rhs.output)) ||
               node.in.at(1).get("native_read_home") || port.get("planar_read") ||
               (!local && node.in.at(1).get("planar_read")) || overlap(port,node.in.at(1)))
              throw GraphSramAllocationFailure("return to planning: binary split-row operands need distinct direct ports at "+node.name);
          }
          const I inputRows=node.inputs.at(prev.getInt()).shape.at(0);
          if(!old || (!subdivide && !streamPairs && old.size()/sourceWidth!=planes.size()/width) ||
             ((subdivide || streamPairs) && (sourceWidth!=2 || width!=2 || prev.getInt()!=0 ||
               (subdivide && (old.size()!=2 || planes.size()!=6)) ||
               (streamPairs && (old.size()!=6 || planes.size()!=2 || inputRows%4 || subdivide)) ||
               first.get("planar_read") ||
               (port!=first && port!=withPlanarRead(first,ReadPlan{inputRows,2,0,inputRows,1,0,inputRows})) ||
               text(port,"kind")!="fp32_quad_planar" || text(port,"hemisphere")!="both")) ||
             field(port,"base_row")!=field(first,"base_row") || field(port,"bank")!=field(first,"bank") ||
             slices(port)!=slices(first) || port.get("native_read_home"))
            throw GraphSramAllocationFailure("return to planning: split-row input is not a direct read at "+node.name);
          for(I h=0;h<I(old.size()/sourceWidth);++h) {
            auto home=llvm::cast<mlir::DictionaryAttr>(old[(h+1)*sourceWidth-1]);
            if(llvm::any_of(ports,[&](auto other){return overlap(home,other);}))
              throw GraphSramAllocationFailure("return to planning: retained row ports conflict at "+node.name);
            // Head 2 owns the producer's second half. The other
            // two auxiliary inputs are allocated below.
            if(streamPairs) {
              if(h==1)retained[0]=home;
              else node.workspaces.push_back(home);
            } else retained[(subdivide ? 1 : h)*width+prev.getInt()]=home;
            ports.push_back(home);
          }
          if(streamPairs)
            node.function->setAttr("ftlpu.row_chain_continuations",s.b.getArrayAttr({old[1],old[5]}));
        }
        if(projectedLeft.count(ni) || projectedRight.count(ni)) {
          const bool firstAdd=!localSumRhs.count(ni);
          if(width!=3 || planes.size()!=9 || !projectedRight.count(ni) ||
             bool(projectedLeft.count(ni))!=firstAdd ||
             (firstAdd ? (bool(prev) || !retained.empty() || node.pairedPageSum)
                       : (!prev || prev.getInt()!=0 || retained.size()!=3)))
            throw GraphSramAllocationFailure("incomplete split projection consumer at "+node.name);
          for(I arg=firstAdd?0:1;arg<2;++arg) {
            auto &homes=(arg?projectedRight:projectedLeft).at(ni);
            if(homes.size()!=3 || node.in.at(arg)!=localRowSumView(ni,arg))
              throw GraphSramAllocationFailure("invalid split projection view at "+node.name);
            for(I k=0;k<3;++k) {
              auto p=homes[k];
              if(llvm::any_of(ports,[&](auto other){return overlap(p,other);}) ||
                 !retained.emplace(k*3+arg,p).second)
                throw GraphSramAllocationFailure("split projection queue conflict at "+node.name);
              ports.push_back(p);
            }
          }
          if(firstAdd)node.function->setAttr("ftlpu.projected_row_lhs",s.b.getUnitAttr());
          node.function->setAttr("ftlpu.projected_row_rhs",s.b.getUnitAttr());
        }
        bool splitRhs=false;
        if(auto it=delayedHalves.find(ni);it!=delayedHalves.end()) {
          const I from=it->second, rows=node.inputs[1].shape[0];
          auto &src=planner.nodes[from];
          auto main=src.out.at(0), high=cache.at({from,-502});
          auto old=src.function->getAttrOfType<mlir::ArrayAttr>("ftlpu.row_chain_scratch");
          auto full=[&](mlir::DictionaryAttr home,I size) {
            return home && text(home,"hemisphere")=="both" &&
                text(home,"kind")=="fp32_quad_planar" &&
                field(home,"instruction_count")==size && field(home,"address_stride",1)==1 &&
                !home.get("storage_shape") && !home.get("storage_offset") &&
                !home.get("planar_read") && !home.get("native_read_home") &&
                !field(home,"bank_tile_rows");
          };
          auto &slots=node.inputSlots.at(1);
          if(prev && !subdivide && !streamPairs && old && old.size()==3 && old[2]==high &&
             main==cache.at({from,0}) && main==node.in.at(1) &&
             full(main,rows*2) && full(high,rows/2) && !slots.empty() &&
             llvm::all_of(slots,[&](const auto &slot){return slot.op && slot.get()==main;}) &&
             !llvm::any_of(ports,[&](auto h){return overlap(h,high);})) {
            splitRhs=true;
            ports.push_back(high);
            retained[4]=high; // input 1 of head 2
            src.function->setAttr("ftlpu.keep_row_chain_output",s.b.getUnitAttr());
            node.function->setAttr("ftlpu.split_half_rhs",s.b.getUnitAttr());
          }
        }
        for (I i=0;i<planes.size();++i) {
          if(auto it=retained.find(i);it!=retained.end()) {
            scratch.push_back(it->second);
            node.workspaces.push_back(it->second);
            continue;
          }
          const Key key{ni,-500-i};
          const bool carried=(keep || later>=0) && (i+1)%width==0;
          // Egress reads each auxiliary output only after the final drain.
          // Do not manufacture an adjacent consumer or reserve its queues.
          last[key]=terminal && (i+1)%width==0 ? last.at({ni,0}) : ni+carried;
          // This auxiliary output bypasses the normal operand reference
          // table. Its next frame reads the same queue as well as the rows.
          if(carried && keep)consumersByValue[key]={ni+1};
          if(carried && later>=0) {
            last[key]=later;
            consumersByValue[key].push_back(later);
          }
          if(nextHalf>=0 && i==2) {
            last[key]=nextHalf;
            consumersByValue[key]={nextHalf};
          }
          Tensor tile;
          tile.shape={node.outputs[0].shape[0]/(1+I(planes.size()/width)),node.outputs[0].shape[1]/2};
          tile.dtype=planes[i]==4?"f32":"bf16";
          std::vector<mlir::DictionaryAttr> peer{ports.at(i%width)};
          if(subdivide && i==2*width)peer[0]=retained.at(width);
          if(splitRhs && i==7)peer[0]=retained.at(4);
          auto excluded=ports;
          if(carried && node.projectionPageSum)excludeProjectionBands(ni+1,excluded);
          if(carried && delayedHalves.count(ni+1))
            excluded.push_back(cache.at({delayedHalves.at(ni+1),-502}));
          if(carried && planner.nodes.at(ni+1).inputs.size()==2) {
            const auto rhs=planner.nodes.at(ni+1).inputs[1].refs.front();
            const Key srcKey{rhs.node,rhs.output};
            auto entry=cache.find(srcKey);
            if(entry==cache.end() || !entry->second ||
               entry->second!=planner.nodes.at(rhs.node).out.at(rhs.output))
              throw GraphSramAllocationFailure("return to planning: split-row right input lacks a stable home at "+node.name);
            excluded.push_back(entry->second);
          }
          auto home=allocate(key,tile,"both",1,{},excluded,peer);
          ports.push_back(home);
          scratch.push_back(home);
          node.workspaces.push_back(home);
        }
        node.function->setAttr("ftlpu.row_chain_scratch",s.b.getArrayAttr(scratch));
        if (node.preferSplitPeerRhs) tryPeerReceivers(ni,ports);
        // Only the unary prefix has the verified two-byte input pairs
        // available on both hemispheres. This is a private Tensor binding.
        if(splitPrefixSlot(node) && node.inputs.size()==1)
          node.function->setAttr("ftlpu.reuse_row_chain_ports",s.b.getUnitAttr());
      }
      if (node.function && (node.function->hasAttr("ftlpu.sigmoid_heads") ||
                            node.function->hasAttr("ftlpu.product_heads"))) {
        const bool product=node.function->hasAttr("ftlpu.product_heads");
        const bool wideGate=node.function->hasAttr("ftlpu.gate_mul_heads");
        std::vector<mlir::DictionaryAttr> ports=node.in;
        ports.insert(ports.end(),node.out.begin(),node.out.end());
        llvm::SmallVector<mlir::Attribute> scratch;
        for (I i=0;i<(wideGate?4:3);++i) {
          const Key key{ni,-100-i};
          last[key]=ni;
          Tensor tile;
          tile.shape={node.outputs[0].shape[0]/(wideGate && !i?2:4),node.outputs[0].shape[1]};
          tile.dtype=(product?i==0:i!=0)?"f32":"bf16";
          // Passive SR paths require different register groups for each
          // corresponding plane. Keep all simultaneously used ports disjoint.
          std::vector<mlir::DictionaryAttr> peer;
          if (product && i<2) peer.push_back(node.in.at(i));
          else if (product || i==3) peer.push_back(node.out.at(0));
          auto home=allocate(key,tile,"both",1,{},ports,peer);
          ports.push_back(home);
          scratch.push_back(home);
          node.workspaces.push_back(home);
        }
        node.function->setAttr(product?"ftlpu.product_scratch":"ftlpu.sigmoid_scratch",
                               s.b.getArrayAttr(scratch));
      }
      if(columnGateFrames==2 && node.function && node.function->hasAttr("ftlpu.column_swiglu") &&
         !node.function->hasAttr("ftlpu.gate_return")) {
        // Direct sigmoid carries only one FP32 word across the boundary.
        const I words=node.function->hasAttr("ftlpu.simple_swiglu")?1:2;
        // Use the opposite hemisphere for the seed so both products in
        // one window can reuse the same three groups of input streams.
        const bool westGate=text(node.in.at(0),"hemisphere")=="west";
        auto ports=node.in;
        ports.insert(ports.end(),node.out.begin(),node.out.end());
        llvm::SmallVector<mlir::Attribute> scratch;
        for(I j=0;j<words;++j) {
          const Key key{ni,-810-j};
          last[key]=ni;
          Tensor tile;
          tile.shape=node.outputs.at(0).shape;
          tile.dtype="f32";
          auto home=allocate(key,tile,j && westGate?"east":"west",1,{},ports);
          ports.push_back(home);
          node.workspaces.push_back(home);
          scratch.push_back(home);
        }
        node.function->setAttr("ftlpu.column_gate_scratch",s.b.getArrayAttr(scratch));
      }
      if (node.projectionPageSum) planNativePageSumReads(node);
      else planLocalPlanarReads(ni);
    }
    // All assignments are now fixed. Only now may native emitters generate
    // MEM/MXM/VXM/SXM domains, deriving route timing from the chosen slices.
    planResidentWeightStripes();
    for (auto &node : planner.nodes) {
      if (!node.module) continue;
      // Public roles and all port geometry are part of the placed Tensor.
      node.function.walk([](fc::kernel::ScaledMatvecOp op) {
        op->removeAttr("ftlpu.graph_role_prototypes");
      });
      const I nodeIndex=&node-planner.nodes.data();
      const auto firstUse=consumersByValue.lower_bound({nodeIndex,0});
      const bool terminal=firstUse==consumersByValue.end() || firstUse->first.first!=nodeIndex;
      if(terminal) {
        node.function->setAttr("ftlpu.vector_native_partition_outputs",s.b.getUnitAttr());
        node.function->setAttr("ftlpu.l2_native_partition_output",s.b.getUnitAttr());
      }
      node.function.walk([&](fc::tensor::ProjectionTaskOp op) {
        const auto config = op.getConfig();
        const auto scales = config.getAs<mlir::DenseF32ArrayAttr>("rhs_block_scales");
        node.nativeProjectionReport.push_back(J{{"kind", op.getKind().str()},
            {"m", field(config, "m")}, {"n", field(config, "n")}, {"k", field(config, "k")},
            {"weight_dtype", llvm::isa<mlir::Float8E4M3FNType>(op.getWeight().getType().getElementType()) ? "f8E4M3FN" : "i8"},
            {"rhs_scale_block_count", scales ? I(scales.size()) : 0}});
      });
    }
  }
