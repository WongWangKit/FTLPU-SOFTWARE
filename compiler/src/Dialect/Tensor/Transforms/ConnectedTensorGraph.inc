// Tensor owns storage, subviews, scratch and transport staging allocations.
// Included in Linker to share the accepted placement proof.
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

  mlir::OwningOpRef<mlir::ModuleOp> boundTensorGraph(mlir::DictionaryAttr zero,
      std::map<I,Static> &returned,std::set<I> &deferred,llvm::json::Array &report) {
    mlir::OpBuilder b(&s.context);
    auto loc=b.getUnknownLoc();
    mlir::OwningOpRef<mlir::ModuleOp> result=mlir::ModuleOp::create(loc);
    (*result)->setAttr("ftlpu.target",s.target.to_attribute(&s.context));
    llvm::SmallVector<mlir::Type> outputs;
    for (I index:externalOutputs) outputs.push_back(type(&s.context,finals.at(index)));
    auto fn=mlir::func::FuncOp::create(loc,"resident_tiles",b.getFunctionType({},outputs));
    if(!boundHalfReaders.empty())
      fn->setAttr("ftlpu.bound_half_readers",b.getDenseI64ArrayAttr(boundHalfReaders));
    fn->setAttr("ftlpu.bound_peer_relays",peerRelayBindings);
    fn->setAttr("ftlpu.bound_output_allocations",b.getArrayAttr(outputBindings));
    savePhysicalInputs(fn,zero,returned,deferred,report);
    result->push_back(fn);
    b.setInsertionPointToEnd(fn.addEntryBlock());
    std::map<Key,mlir::Value> produced;
    auto sourceView=[&](const Tensor &v,llvm::SmallVectorImpl<mlir::Value> &sources) {
      mlir::NamedAttrList view;
      view.set("type",mlir::TypeAttr::get(type(&s.context,v)));
      if (v.external()) {
        view.set("external_index",b.getI64IntegerAttr(v.constant));
        view.set("source_offset_elements",b.getI64IntegerAttr(v.sourceOffset));
        if (!v.sourceView.empty()) view.set("source_view",b.getStringAttr(v.sourceView));
      } else {
        llvm::SmallVector<mlir::Attribute> ranges;
        for (const auto &[owner,runs]:elementRuns(v)) {
          auto value=produced.at(owner);
          auto found=llvm::find(sources,value);
          auto idx=std::distance(sources.begin(),found);
          if (found==sources.end()) sources.push_back(value);
          ranges.push_back(b.getDictionaryAttr({b.getNamedAttr("operand",b.getI64IntegerAttr(idx)),
              b.getNamedAttr("element_runs",b.getDenseI64ArrayAttr(runs))}));
        }
        view.set("regions",b.getArrayAttr(ranges));
      }
      return view;
    };
    for (I index=0;index<I(planner.nodes.size());++index) {
      auto &n=planner.nodes[index];
      llvm::SmallVector<mlir::Value> sources;
      llvm::SmallVector<mlir::Attribute> ins,outs,temps;
      llvm::SmallVector<mlir::Type> resultTypes;
      for (I i=0;i<I(n.inputs.size());++i) {
        auto port=sourceView(n.inputs[i],sources);
        if (i<I(n.in.size()) && n.in[i]) port.set("placement",n.in[i]);
        if (i<I(n.stagedInputs.size())) port.set("input_already_resident",b.getBoolAttr(n.stagedInputs[i]));
        ins.push_back(port.getDictionary(&s.context));
      }
      for (I o=0;o<I(n.outputs.size());++o) {
        if (retainsMxmAccumulator({index,o})) {
          const I rows=n.outputs[o].shape[0];
          const auto &mxm=s.target.throughput();
          outs.push_back(b.getDictionaryAttr({
              b.getNamedAttr("kind",b.getStringAttr("mxm_accumulator")),
              b.getNamedAttr("hemisphere",b.getStringAttr("both")),
              b.getNamedAttr("accumulator_row",b.getI64IntegerAttr(mxm.mxm_accumulator_blocks*mxm.mxm_rows-rows)),
              b.getNamedAttr("rows",b.getI64IntegerAttr(rows))}));
          resultTypes.push_back(type(&s.context,n.outputs[o]));
          continue;
        }
        auto home=cache.find({index,o});
        if (home==cache.end()) throw std::runtime_error("no bound Tensor result at "+n.name+" output "+std::to_string(o));
        outs.push_back(home->second);
        resultTypes.push_back(type(&s.context,n.outputs[o]));
      }
      for (auto work:n.workspaces) temps.push_back(work);
      auto implementation=n.module?"native_region":n.videoGather?"video_gather":n.gatheredFifo?"fifo_gather":
          n.planarRotaryDim?"planar_rotary":n.projectionBias?"projection_bias":n.pairedPageSum?"projection_partial_sum":
          n.planarBf16Product?"bf16_product":n.planarNormEpsilon>0?"rms_norm":"resident_view";
      mlir::OperationState tile(loc,fc::tensor::BoundTileOp::getOperationName());
      PF fields(s.context);
      regionFields(fields,false,n);
      fields.fields.set("port_sizes",fields.pack(V{I(n.in.size()),I(n.stagedInputs.size())}));
      tile.addAttribute("physical",fields.dict());
      if(n.materializedView)tile.addAttribute("materialization",sourceView(*n.materializedView,sources).getDictionary(&s.context));
      tile.addOperands(sources); tile.addTypes(resultTypes);
      tile.addAttribute("tile_name",b.getStringAttr(n.name)); tile.addAttribute("implementation",b.getStringAttr(implementation));
      tile.addAttribute("input_ports",b.getArrayAttr(ins)); tile.addAttribute("output_ports",b.getArrayAttr(outs));
      tile.addAttribute("scratch",b.getArrayAttr(temps)); tile.addRegion();
      auto *op=b.create(tile);
      auto &body=op->getRegion(0).emplaceBlock();
      if (n.module) body.push_back(placedTile(n).release().getOperation());
      for (auto [i,value]:llvm::enumerate(op->getResults())) produced[{index,I(i)}]=value;
    }
    llvm::SmallVector<mlir::Value> returns;
    for (I index=0;index<I(finals.size());++index) {
      llvm::SmallVector<mlir::Value> sources;
      auto view=sourceView(finals.at(index),sources).getDictionary(&s.context);
      mlir::OperationState state(loc,fc::tensor::BoundResultViewOp::getOperationName());
      state.addOperands(sources); state.addTypes(type(&s.context,finals.at(index)));
      state.addAttribute("view",view); state.addAttribute("index",b.getI64IntegerAttr(index));
      if(!externalOutputs.count(index)){
        state.addAttribute("resident_only",b.getUnitAttr());
        state.addAttribute("export_shape",b.getDenseI64ArrayAttr(finals.at(index).shape));
        state.addAttribute("export_placement",b.getDictionaryAttr({}));
        state.addAttribute("requires_gather",b.getBoolAttr(false));
        b.create(state);
        continue;
      }
      const auto &home=outputHomes.at(index);
      state.addAttribute("export_placement",home.placement);
      state.addAttribute("export_shape",b.getDenseI64ArrayAttr(home.shape));
      state.addAttribute("requires_gather",b.getBoolAttr(home.gather));
      returns.push_back(b.create(state)->getResult(0));
    }
    b.create<mlir::func::ReturnOp>(loc,returns);
    auto lowered=fn.walk([](mlir::Operation *op){
      auto name=op->getName().getStringRef();
      return name.starts_with("ftlpu.stream.") || name.starts_with("ftlpu.schedule.") ||
          name.starts_with("ftlpu.command.") ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
    });
    if (lowered.wasInterrupted()) throw std::runtime_error("scheduled operation at the Plan -> Tensor boundary");
    if (mlir::failed(mlir::verify(*result))) throw std::runtime_error("invalid physical Tensor graph");
    return result;
  }
