#include "ConnectedGraphTypes.hpp"

using namespace ftlpu::connected;

static mlir::OwningOpRef<mlir::ModuleOp> importLogicalKernelModule(const fs::path &input,
    const fs::path &directory,mlir::MLIRContext &context) {
  auto parsed = llvm::json::parse(read(input));
  if (!parsed || !parsed->getAsObject()) throw std::runtime_error("invalid graph JSON");
  auto &graph = *parsed->getAsObject();
  if (graph.getString("format") != "ftlpu.logical-kernel-graph.v1")
    throw std::runtime_error("unsupported logical graph format");
  mlir::OpBuilder b(&context);
  auto loc = b.getUnknownLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> argTypes;
  llvm::SmallVector<mlir::Attribute> files;
  if(auto overlap=graph.getBoolean("projection_consumer_overlap"))
    (*module)->setAttr("ftlpu.projection_consumer_overlap",b.getBoolAttr(*overlap));
  auto tensorType = [&](const J &j) {
    Tensor t;
    t.shape = ints(*j.getArray("shape"));
    t.dtype = j.getString("dtype")->str();
    return type(&context, t);
  };
  for (auto &item : *graph.getArray("constants")) {
    auto &j = *item.getAsObject();
    argTypes.push_back(tensorType(j));
    files.push_back(b.getStringAttr(j.getString("file")->str()));
  }
  auto function = mlir::func::FuncOp::create(loc, "decoder_layer", b.getFunctionType(argTypes, {}));
  module->push_back(function);
  function->setAttr("ftlpu.logical_inputs", b.getArrayAttr(files));
  function->setAttr("ftlpu.artifact_directory", b.getStringAttr(fs::absolute(directory).string()));
  auto *block = function.addEntryBlock();
  b.setInsertionPointToStart(block);
  std::vector<llvm::SmallVector<mlir::Value>> nodeOutputs;
  auto edge = [&](const J &j) -> mlir::Value {
    auto resultType = tensorType(j);
    if (auto c = j.getInteger("constant")) {
      auto value = function.getArgument(*c);
      if (value.getType() != resultType) throw std::runtime_error("constant type mismatch");
      return value;
    }
    if (auto n = j.getInteger("node")) {
      const auto &ports = nodeOutputs.at(*n);
      const auto port = j.getInteger("output").value_or(0);
      if (port < 0 || size_t(port) >= ports.size() || ports[port].getType() != resultType)
        throw std::runtime_error("direct graph edge type mismatch");
      return ports[port];
    }
    llvm::SmallVector<mlir::Value> inputs;
    V sources(resultType.getNumElements(), -1), indices(sources.size(), -1);
    for (auto &item : *j.getArray("segments")) {
      auto &segment = *item.getAsObject();
      auto value = nodeOutputs.at(*segment.getInteger("node"))[*segment.getInteger("output")];
      auto positions = ints(*segment.getArray("positions"));
      auto elements = ints(*segment.getArray("indices"));
      if (positions.size() != elements.size()) throw std::runtime_error("invalid view segment");
      for (size_t i = 0; i < positions.size(); ++i) {
        if (sources.at(positions[i]) != -1) throw std::runtime_error("duplicate view position");
        sources[positions[i]] = inputs.size(); indices[positions[i]] = elements[i];
      }
      inputs.push_back(value);
    }
    if (inputs.size() == 1 && inputs.front().getType() == resultType && indices == range(indices.size()))
      return inputs.front();
    mlir::OperationState state(loc, fc::kernel::IndexedViewOp::getOperationName());
    state.addOperands(inputs); state.addTypes(resultType);
    state.addAttribute("sources", b.getDenseI64ArrayAttr(sources));
    state.addAttribute("indices", b.getDenseI64ArrayAttr(indices));
    return b.create(state)->getResult(0);
  };
  I ordinal = 0;
  for (auto &item : *graph.getArray("nodes")) {
    auto &j = *item.getAsObject();
    auto region = mlir::parseSourceString<mlir::ModuleOp>(j.getString("kernel")->str(), &context);
    if (!region) throw std::runtime_error("invalid logical region");
    auto source = *region->getOps<mlir::func::FuncOp>().begin();
    mlir::IRMapping mapping;
    I ai = 0;
    for (auto &input : *j.getArray("inputs")) mapping.map(source.getArgument(ai++), edge(*input.getAsObject()));
    for (auto &op : source.front()) {
      if (llvm::isa<mlir::func::ReturnOp>(op)) continue;
      auto *copy = b.clone(op, mapping);
      copy->setAttr("ftlpu.logical_region", b.getI64IntegerAttr(ordinal));
      copy->setAttr("ftlpu.logical_name", b.getStringAttr(j.getString("name")->str()));
    }
    llvm::SmallVector<mlir::Value> results;
    for (auto value : source.front().getTerminator()->getOperands()) results.push_back(mapping.lookup(value));
    nodeOutputs.push_back(std::move(results)); ++ordinal;
  }
  llvm::SmallVector<mlir::Value> outputs;
  llvm::SmallVector<mlir::Type> outputTypes;
  for (auto &item : *graph.getArray("outputs")) {
    auto value = edge(*item.getAsObject()); outputs.push_back(value); outputTypes.push_back(value.getType());
  }
  b.create<mlir::func::ReturnOp>(loc, outputs);
  function.setType(b.getFunctionType(argTypes, outputTypes));
  if (mlir::failed(mlir::verify(*module))) throw std::runtime_error("invalid imported whole Kernel function");
  return module;
}

void ftlpu::compiler::import_logical_kernel_graph(const fs::path &input,const fs::path &output) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect,fc::kernel::KernelDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  auto module=importLogicalKernelModule(input,fs::absolute(output).parent_path(),context);
  std::error_code ec; llvm::raw_fd_ostream stream(output.string(), ec);
  if (ec) throw std::runtime_error(ec.message());
  module->print(stream); stream << '\n';
}
#include "WindowCachePrefixAbi.inc"

static mlir::OwningOpRef<mlir::ModuleOp> runConnectedGraphStage(
    mlir::ModuleOp module, const fs::path &directory, const fs::path &planOnlyOutput,
    mlir::ModuleOp suppliedPlan, bool allowReplanning,bool tensorOnly,mlir::func::FuncOp boundTensor,
    std::unique_ptr<fc::PreparedSchedule> *prepared=nullptr) {
  const bool planRequested=!suppliedPlan;
  if (suppliedPlan && mlir::failed(fc::plan::verifyResolvedHandoffs(suppliedPlan)))
    throw std::runtime_error("connected lowering requires resolved symbolic handoffs");
  GraphPolicy policy;
  auto function=graphEntry(module);
  auto target=fc::target::LPUTargetModel::from_operation(function);
  if(mlir::failed(target))throw std::runtime_error("invalid target");
  fc::prepare_window_cache_abi(module,function,target->throughput().mxm_rows,
                           planRequested ? fs::path{} : directory);
  // Keep at least one full-K projection item in each page. Explicit user
  // page sizes remain fixed; automatic sizing is a bounded graph restart.
  I minimumWeightPageRows=target->throughput().tile_rows;
  bool canResizeWeightPages=!module->hasAttr("ftlpu.weight_page_rows");
  function.walk([&](fc::kernel::BlockFp8ProjectionOp){canResizeWeightPages=false;});
  function.walk([&](fc::kernel::MatmulOp op) {
    if(!op.getRhs().getType().getElementType().isInteger(8))return;
    const I tile=target->throughput().mxm_rows;
    const I stripes=target->attention_output_weight_slices().size();
    if(!stripes || tile%stripes)
      throw std::runtime_error("projection weight stripe count must divide the MXM width");
    minimumWeightPageRows=std::max(minimumWeightPageRows,
        ((I(op.getK())+tile-1)/tile)*(tile/stripes));
  });
  if (planRequested) function.walk([&](fc::kernel::DenseAttentionOp core) {
    policy.tightFitMemory |= fc::plan::denseAttentionPrefersTightFit(core.getQuery().getType(),*target);
  });
  if(suppliedPlan)policy.restore(suppliedPlan);
  const RetryLimits limits{target->throughput().tile_rows,minimumWeightPageRows,canResizeWeightPages};
  for (;;) {
    PlacementFeedback feedback;
    const auto replan=[&](const auto &error, const auto &...detail) {
      if (boundTensor || (suppliedPlan && !allowReplanning))
        throw std::runtime_error(std::string("Plan -> Tensor requires replanning: ")+error.what());
      if (!policy.retry(error,detail...)) throw;
      suppliedPlan={};
    };
    try {
      auto runStage=[&](const fs::path &outputPlan,mlir::ModuleOp selected) {
        // Rebuild from the same Plan on each attempt so a split-half
        // capacity miss does not discard independent whole-row reuse.
        PlacementChoices choices;
        GraphStage stage{module,directory,outputPlan,selected,tensorOnly,boundTensor,prepared};
        for(;;) {
          try {
            return lowerConnectedGraph(stage,policy,choices,feedback);
          } catch(const ProjectionBandRetry &error) {
            if(boundTensor || !choices.downgrade(error))throw;
          } catch(const TerminalBandRetry &error) {
            if(boundTensor || !choices.downgrade(error))throw;
          } catch(const DelayedRowPlacementRetry &error) {
            if(boundTensor || !choices.downgrade(error))throw;
          }
        }
      };
      if (planRequested) return runStage(planOnlyOutput,{});
      // Placement may return to planning after a resource conflict. Freeze and
      // verify the replacement Plan before starting another allocation attempt.
      mlir::OwningOpRef<mlir::ModuleOp> replacement;
      if (!suppliedPlan) {
        replacement=runStage(directory/"plan.mlir",{});
        if (!replacement || mlir::failed(fc::plan::verifySymbolicPlan(*replacement)))
          throw std::runtime_error("invalid replacement Plan after allocation feedback");
      }
      auto accepted=suppliedPlan ? suppliedPlan : *replacement;
      // Keep every referenced native region alive until scheduling. The
      // accepted Plan moves with the Tensor even after a placement retry.
      mlir::OwningOpRef<mlir::ModuleOp> retained;
      if (prepared) retained=accepted.clone();
      auto result=runStage({},prepared ? *retained : accepted);
      if (tensorOnly) result->push_back(prepared ? retained.release() : accepted.clone());
      return result;
    } catch(const IndependentTailRetry &error) {
      replan(error);
    } catch(const NormalizationHandoffRetry &error) {
      replan(error);
    } catch(const GraphLocalRowSumRetry &error) {
      replan(error);
    } catch(const GraphPairedSumRetry &error) {
      replan(error);
    } catch(const GraphOutputPlacementRetry &error) {
      replan(error);
    } catch(const GraphSramAllocationFailure &error) {
      replan(error,feedback,limits);
    }
  }
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::plan_connected_kernel(
    mlir::ModuleOp kernel, const fs::path &planOutput) {
  return runConnectedGraphStage(kernel,planOutput.parent_path(),planOutput,{},false,false,{});
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::allocate_connected_plan(
    mlir::ModuleOp kernel, mlir::ModuleOp plan, const fs::path &directory,
    bool returnToPlannerOnConflict) {
  if (!plan) throw std::runtime_error("Tensor allocation requires a selected Plan");
  return runConnectedGraphStage(kernel,directory,{},plan,returnToPlannerOnConflict,true,{});
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::prepare_connected_plan(
    mlir::ModuleOp kernel, mlir::ModuleOp plan, const fs::path &directory,
    bool allowReplanning, std::unique_ptr<PreparedSchedule> &prepared) {
  if (!plan || prepared) throw std::runtime_error("invalid connected Tensor preparation");
  return runConnectedGraphStage(kernel,directory,{},plan,allowReplanning,true,{},&prepared);
}

mlir::OwningOpRef<mlir::ModuleOp> ftlpu::compiler::schedule_bound_tensor(
    mlir::func::FuncOp tensor, mlir::ModuleOp sourceKernel, mlir::ModuleOp selectedPlan,
    const fs::path &directory) {
  if (!tensor || !tensor->hasAttr("ftlpu.bound_tensor_graph") || !sourceKernel || !selectedPlan)
    throw std::runtime_error("connected scheduling requires a bound Tensor and its source identity");
  return runConnectedGraphStage(sourceKernel,directory,{},selectedPlan,false,false,tensor);
}

static void runImportedGraph(const fs::path &input,const fs::path &output,const fs::path &config,
                             const fs::path &directory,bool planOnly,const fs::path &savedPlan) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect,fc::kernel::KernelDialect,fc::plan::PlanDialect,
                  fc::tensor::TensorDialect,fc::stream::StreamDialect,fc::schedule::ScheduleDialect>();
  mlir::MLIRContext context(registry);
  context.disableMultithreading();
  context.loadAllAvailableDialects();
  auto module=importLogicalKernelModule(input,directory,context);
  fc::target::LPUTargetModel target;
  if (!config.empty()) {
    std::string error;
    auto loaded=fc::target::LPUTargetModel::from_json(read(config),error);
    if (mlir::failed(loaded)) throw std::runtime_error(error);
    target=*loaded;
  }
  (*module)->setAttr("ftlpu.target",target.to_attribute(&context));
  mlir::PassManager pm(&context);
  if (savedPlan.empty())
    pm.addNestedPass<mlir::func::FuncOp>(fc::create_kernel_to_plan_pass(planOnly ? output.string() : ""));
  if (!planOnly) {
    auto stages=fc::create_connected_tensor_passes(savedPlan.string(),-1,{});
    pm.addNestedPass<mlir::func::FuncOp>(std::move(stages.allocate));
    pm.addNestedPass<mlir::func::FuncOp>(std::move(stages.schedule));
  }
  if (mlir::failed(pm.run(*module))) throw std::runtime_error("imported Kernel graph failed Plan lowering");
  if (planOnly) return;
  std::error_code ec; llvm::raw_fd_ostream stream(output.string(),ec);
  if (ec) throw std::runtime_error(ec.message());
  module->print(stream); stream.close();
  if (stream.has_error()) throw std::runtime_error("failed to write Schedule");
}

void ftlpu::compiler::plan_logical_kernel_graph(const fs::path &input,const fs::path &output,const fs::path &config) {
  runImportedGraph(input,output,config,fs::absolute(output).parent_path(),true,{});
}
void ftlpu::compiler::compile_logical_kernel_graph(const fs::path &input,const fs::path &output,
    const fs::path &config,const fs::path &directory,const fs::path &savedPlan) {
  runImportedGraph(input,output,config,directory,false,savedPlan);
}
