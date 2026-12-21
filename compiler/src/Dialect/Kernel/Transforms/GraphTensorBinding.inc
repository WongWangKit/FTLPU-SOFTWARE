  mlir::OwningOpRef<mlir::ModuleOp> boundTensorGraph() {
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
    memoryPlan.publish(b,fn);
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
    for (I index:externalOutputs) {
      llvm::SmallVector<mlir::Value> sources;
      auto view=sourceView(finals.at(index),sources).getDictionary(&s.context);
      mlir::OperationState state(loc,fc::tensor::BoundResultViewOp::getOperationName());
      state.addOperands(sources); state.addTypes(type(&s.context,finals.at(index)));
      state.addAttribute("view",view); state.addAttribute("index",b.getI64IntegerAttr(index));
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

  void bindPhysicalTensor(mlir::func::FuncOp supplied) {
    // The native emitters also reserve private scratch and queue lifetimes.
    // Reconstruct that resource proof and require it to match the serialized
    // tile before using its concrete bindings. A conflict returns upstream.
    auto allocation=boundTensorGraph();
    auto expected=*allocation->getOps<mlir::func::FuncOp>().begin();
    auto control=supplied.getOps<fc::tensor::BoundTileOp>();
    auto proof=expected.getOps<fc::tensor::BoundTileOp>();
    if (std::distance(control.begin(),control.end())!=I(planner.nodes.size()))
      throw std::runtime_error("incomplete physical Tensor tile list");
    auto verifyOp=[](mlir::Operation *a,mlir::Operation *b) {
      // Function-local names can differ after a round trip. Compare operand
      // identities separately and print isolated implementation bodies only.
      if (a->getAttrDictionary()!=b->getAttrDictionary() || a->getResultTypes()!=b->getResultTypes() ||
          a->getNumOperands()!=b->getNumOperands()) return false;
      for (auto [x,y]:llvm::zip(a->getOperands(),b->getOperands())) {
        auto sx=llvm::dyn_cast<mlir::OpResult>(x),sy=llvm::dyn_cast<mlir::OpResult>(y);
        if (!sx || !sy || sx.getResultNumber()!=sy.getResultNumber() ||
            sx.getOwner()->getAttr("tile_name")!=sy.getOwner()->getAttr("tile_name")) return false;
      }
      return true;
    };
    I n=0;
    for (auto [chosen,checked]:llvm::zip(control,proof)) {
      if (!verifyOp(chosen,checked)) throw std::runtime_error("physical Tensor port or dependency mismatch at "+checked.getTileName().str());
      auto &node=planner.nodes[n];
      if (node.module) {
        auto native=chosen.getBody().front().getOps<mlir::ModuleOp>();
        if (!llvm::hasSingleElement(native)) throw std::runtime_error("missing placed native task at "+node.name);
        std::string lhs,rhs;
        llvm::raw_string_ostream left(lhs),right(rhs);
        (*native.begin()).print(left,mlir::OpPrintingFlags().useLocalScope());
        placedTile(node)->print(right,mlir::OpPrintingFlags().useLocalScope());
        if (lhs!=rhs) throw std::runtime_error("physical Tensor native implementation mismatch at "+node.name);
        // Start the native emitters at the serialized Tensor operations. Keep
        // slot references valid for diagnostics on the selected tile.
        mlir::OwningOpRef<mlir::ModuleOp> replacement=(*native.begin()).clone();
        llvm::SmallVector<mlir::Operation *> oldOps,newOps;
        node.module->walk([&](mlir::Operation *op){oldOps.push_back(op);});
        replacement->walk([&](mlir::Operation *op){newOps.push_back(op);});
        if (oldOps.size()!=newOps.size()) throw std::runtime_error("physical tile body has changed at "+node.name);
        llvm::DenseMap<mlir::Operation *,mlir::Operation *> mapped;
        for (auto [from,to]:llvm::zip(oldOps,newOps)) mapped[from]=to;
        auto rebind=[&](PlacementSlot &slot){
          if (!slot.op) return;
          auto found=mapped.find(slot.op);
          if (found==mapped.end()) throw std::runtime_error("unbound native port at "+node.name);
          slot.op=found->second;
        };
        for (auto &port:node.inputSlots) for (auto &slot:port) rebind(slot);
        for (auto &slot:node.outputSlots) rebind(slot);
        node.module=std::move(replacement);
        node.function=*node.module->getOps<mlir::func::FuncOp>().begin();
      } else if (!chosen.getBody().front().empty()) throw std::runtime_error("unexpected implementation at "+node.name);
      for (I i=0;i<I(node.in.size());++i) {
        auto attr=llvm::cast<mlir::DictionaryAttr>(chosen.getInputPorts()[i]).getAs<mlir::DictionaryAttr>("placement");
        if (attr) node.in[i]=attr;
      }
      for (I o=0;o<I(node.outputs.size());++o) {
        if (retainsMxmAccumulator({n,o})) continue;
        auto home=llvm::cast<mlir::DictionaryAttr>(chosen.getOutputPorts()[o]);
        cache[{n,o}]=home;
      }
      ++n;
    }
    auto results=supplied.getOps<fc::tensor::BoundResultViewOp>();
    auto actual=expected.getOps<fc::tensor::BoundResultViewOp>();
    if (std::distance(results.begin(),results.end())!=I(externalOutputs.size()))
      throw std::runtime_error("incomplete physical Tensor outputs");
    auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(supplied.front().getTerminator());
    if (!ret || ret.getNumOperands()!=externalOutputs.size())
      throw std::runtime_error("invalid public result count in physical Tensor");
    unsigned resultNumber=0;
    for (auto [chosen,checked]:llvm::zip(results,actual)) {
      if (!verifyOp(chosen,checked) || ret.getOperand(resultNumber++)!=chosen.getValue())
        throw std::runtime_error("physical Tensor output disagrees with its bound tiles");
      auto &home=outputHomes.at(chosen.getIndex());
      home.placement=chosen->getAttrOfType<mlir::DictionaryAttr>("export_placement");
      home.gather=chosen->getAttrOfType<mlir::BoolAttr>("requires_gather").getValue();
      auto shape=chosen->getAttrOfType<mlir::DenseI64ArrayAttr>("export_shape").asArrayRef();
      home.shape.assign(shape.begin(),shape.end());
    }
  }

  struct OutputHome {
    mlir::DictionaryAttr placement;
    V shape;
    bool gather=false;
  };
  std::vector<OutputHome> outputHomes;

  // A single terminal view can use the two physical owners directly. Mark
  // only producers covered by a complete, validated output-piece walk.
  std::set<I> localPageExports;

  // Return the actual planar home and relative row of a retained output.
  // Each auxiliary band holds one word per side at the same row address.
  std::pair<mlir::DictionaryAttr,I> terminalBand(I ni,I row) {
    const I height=planner.nodes.at(ni).outputs.front().shape[0]/4;
    const I head=row/height;
    const Key key{ni,head ? -500-(2*head-1) : 0};
    auto main=cache.at({ni,0});
    auto home=cache.at(key);
    if(head<0 || head>=4 || last.at(key)!=I(planner.nodes.size()) ||
       text(home,"hemisphere")!="both" || text(home,"kind")!="fp16_pair_planar" ||
       field(home,"bank")!=field(main,"bank") || slices(home).size()!=2 ||
       field(home,"address_stride")!=1 || field(home,"bank_tile_rows") ||
       field(home,"instruction_count")!=(head?height:8*height) ||
       home.get("partition_row_sides") || home.get("storage_shape") || home.get("storage_offset") ||
       home.get("planar_read") || home.get("native_read_home"))
      throw GraphSramAllocationFailure("incompatible terminal row band");
    return {home,row%height};
  }
