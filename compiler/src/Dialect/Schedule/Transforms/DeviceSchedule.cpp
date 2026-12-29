#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/Transforms/physical_graph.hpp"
#include "mlir/IR/IRMapping.h"
#include "ftlpu/compiler/Analysis/csa2_graph.hpp"
// BinaryProgram crosses this tool/library ABI boundary by value.
#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/fixed_task_ports.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/graph_weight_paging.hpp"
#include "ftlpu/compiler/Target/icu_compression.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Native/native_matmul.hpp"
#include "ftlpu/vxm/program_limits.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Target/native_projection.hpp"
#include "ftlpu/software/runtime/nmx2_lookahead.hpp"
#endif
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/compiler/Transforms/triton_kernels.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/icu_program.hpp"
#include "ftlpu/software/runtime/model_package.hpp"
#if FTLPU_HAS_CSA2_RADIX
#include "ftlpu/compiler/Native/csa2_program.hpp"
#endif
#include "ftlpu/software/runtime/issue_inspector.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_config.hpp"
#include "ftlpu/software/runtime/operator_map_json.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <stdexcept>
#include <string>
#include <vector>

#include "ftlpu/compiler/Dialect/Schedule/Transforms/device_task.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Transforms/device_schedule.hpp"
#include "ftlpu/compiler/Target/device_binary.hpp"
#include "mlir/IR/PatternMatch.h"

namespace ftlpu::compiler::device {
namespace rt = ftlpu::software::runtime;
namespace {
#if FTLPU_HAS_CSA2_RADIX
rt::csa2::ExecutionPlan radix(mlir::ModuleOp module, bool configured_target) {
  namespace csa2 = ftlpu::software::runtime::csa2;
  namespace emit = ftlpu::compiler::native::csa2;
  using namespace ftlpu::compiler::tensor;
  const auto functions = module.getOps<mlir::func::FuncOp>();
  if (!llvm::hasSingleElement(functions))
    throw std::runtime_error("CSA2 emission requires one bound Tensor function");
  auto fn = *functions.begin();
  TaskView score, top;
  for (auto op : fn.getOps<TaskView>()) {
    if (op.getImplementation() == "indexer" && !score && !top && op.getNumOperands() == 3)
      score = op;
    else if (op.getImplementation() == "radix" && !top && op.getNumOperands() == 1)
      top = op;
    else
      throw std::runtime_error("invalid CSA2 Stream graph");
    if (op.getNumResults() != 1 || op.getRoutes().size() != 1)
      throw std::runtime_error("invalid CSA2 ports");
  }
  auto root = score ? score : top;
  auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(fn.front().getTerminator());
  if (!root || !ret || ret.getNumOperands() != 1 ||
      ret.getOperand(0) != (top ? top : score).getResult(0) ||
      !llvm::equal(root.getOperands(), fn.getArguments()) ||
      (score && top && top.getOperand(0) != score.getResult(0)))
    throw std::runtime_error("invalid CSA2 argument order or selector edge");
  auto param = [](TaskView op, llvm::StringRef key) {
    auto v = op->getAttrOfType<mlir::DictionaryAttr>("config").getAs<mlir::IntegerAttr>(key);
    if (!v)
      throw std::runtime_error("missing CSA2 binding");
    return v.getInt();
  };
  mlir::Builder builder(module.getContext());
  if ((score && score.getRoutes()[0] != csa2Ports(builder, true)) ||
      (top && top.getRoutes()[0] != csa2Ports(builder, false)))
    throw std::runtime_error("CSA2 Tensor ports conflict with the executable ABI");
  if (!configured_target)
    throw std::runtime_error("CSA2 requires its configured LPU32 FIFO SXM target and placement");
  const auto scores = score ? mlir::cast<mlir::RankedTensorType>(score.getResult(0).getType())
                            : mlir::cast<mlir::RankedTensorType>(top.getOperand(0).getType());
  const auto count = scores.getDimSize(0);
  if (count < 512 || count > 16384 ||
      (top && mlir::cast<mlir::RankedTensorType>(top.getResult(0).getType()).getDimSize(0) != 512))
    throw std::runtime_error("CSA2 lowering requires 512..16384 candidates");
  csa2::ExecutionPlan plan{static_cast<csa2::U>(count)};
  if (score) {
    const auto query = mlir::cast<mlir::RankedTensorType>(score.getOperand(0).getType());
    const auto heads = query.getDimSize(0);
    const auto dimension = query.getDimSize(1);
    if (heads > 32 || dimension > 128)
      throw std::runtime_error("CSA2 Indexer exceeds the Direct16 head or dimension limit");
    const auto buffers =
        score->getAttrOfType<mlir::DictionaryAttr>("config").getAs<mlir::IntegerAttr>(
            "ftlpu.weight_buffers");
    if (!buffers || buffers.getInt() < 1 || buffers.getInt() > 2)
      throw std::runtime_error("CSA2 requires a bound MXM weight buffer count");
    plan.indexer = emit::lower_indexer(
        {plan.candidates, static_cast<csa2::U>(heads), static_cast<csa2::U>(dimension)},
        param(score, "groups_per_page"), static_cast<csa2::U>(buffers.getInt()));
  }
  if (top)
    plan.top512 = emit::lower_top512(plan.candidates, param(top, "pack_limit"));
  return plan;
}
#endif

rt::BinaryProgram experts(mlir::ModuleOp module, rt::OperatorMap *map) {
  using MoeOp = TaskView;
  MoeOp moe;
  unsigned count = 0;
  module.walk([&](MoeOp op) {
    if (op.getImplementation() == "expert_dispatch") {
      moe = op;
      ++count;
    }
  });
  if (!count)
    throw std::runtime_error("missing expert dispatch");
  mlir::Builder builder(module.getContext());
  if (moe.getRoutes().size() != 1 ||
      moe.getRoutes()[0] != ftlpu::compiler::tensor::expertTilePorts(builder))
    throw std::runtime_error("physical ports do not match the device expert templates");

  auto function = moe->getParentOfType<mlir::func::FuncOp>();
  auto functions = module.getOps<mlir::func::FuncOp>();
  if (count != 1 || !function || function.isDeclaration() || !function.getBody().hasOneBlock() ||
      std::distance(functions.begin(), functions.end()) != 1)
    throw std::runtime_error("MoE lowering requires a standalone Kernel function");
  auto &block = function.getBody().front();
  auto result = llvm::dyn_cast<mlir::func::ReturnOp>(block.getTerminator());
  if (&block.front() != moe.getOperation() || !result ||
      moe->getNextNode() != result.getOperation() || result.getNumOperands() != 1 ||
      result.getOperand(0) != moe.getResult(0) || block.getNumArguments() != moe.getNumOperands())
    throw std::runtime_error("MoE function must return its single MoE result");
  for (unsigned i = 0; i < moe.getNumOperands(); ++i)
    if (moe.getOperand(i) != block.getArgument(i))
      throw std::runtime_error("MoE operands must follow the function ABI order");

  auto attrs = moe->getAttrOfType<mlir::DictionaryAttr>("config");
  auto config = ftlpu::compiler::plan::moeConfig(moe.getOperation(), attrs);
  const ftlpu::compiler::native::MoeTilePlan *selected = nullptr;
#if FTLPU_HAS_NMX2_PROJECTION
  const auto selection = ftlpu::compiler::plan::readMoeMatmuls(
      attrs.getAs<mlir::DictionaryAttr>("ftlpu.moe_matmuls"), config);
  selected = &selection;
#endif
#if FTLPU_HAS_NMX2_PROJECTION
  auto profile = ftlpu::compiler::target::LPUTargetModel::from_operation(module.getOperation());
  if (mlir::failed(profile))
    throw std::runtime_error("invalid MoE target");
  const auto active = profile->throughput().mxms_per_hemisphere;
  if (active < 1 || active > std::int64_t(ftlpu::hw::kMxmsPerHemisphere) ||
      profile->abi_fingerprint() != ftlpu::software::runtime::lpu_32stream_target_abi(active) ||
      profile->to_attribute(module.getContext()).get("icu_memory") !=
          target::LPUTargetModel{}.to_attribute(module.getContext()).get("icu_memory"))
    throw std::runtime_error("MoE tile requires the configured LPU32 target");
#endif
  auto tile = ftlpu::compiler::native::build_moe_tile_program(config, map, selected);
#if FTLPU_HAS_NMX2_PROJECTION
  tile.program.hardware.mxms_per_hemisphere = static_cast<std::uint32_t>(active);
  tile.program.target_name = profile->name();
  tile.program.target_abi = ftlpu::software::runtime::executable_target_abi(tile.program.hardware);
  for (auto &block : tile.program.native_blocks) {
    block.hardware = tile.program.hardware;
    block.target_name = tile.program.target_name;
    block.target_abi = tile.program.target_abi;
  }
#endif
  return std::move(tile.program);
}

rt::BinaryProgram page(mlir::ModuleOp module, TaskView packed,
                       const target::LPUTargetModel &profile, bool configured_target) {
  auto &context = *module.getContext();
  mlir::Builder builder(&context);
  if (packed.getRoutes().size() != 1 ||
      packed.getRoutes()[0] != ftlpu::compiler::tensor::packedPagePorts(builder))
    throw std::runtime_error("physical ports do not match the packed FP4 page ABI");
  auto fn = packed->getParentOfType<mlir::func::FuncOp>();
  const auto functions = module.getOps<mlir::func::FuncOp>();
  auto ret = llvm::dyn_cast<mlir::func::ReturnOp>(fn.front().getTerminator());
  if (std::distance(functions.begin(), functions.end()) != 1 || !fn.getBody().hasOneBlock() ||
      fn.front().getOperations().size() != 2 || fn.getNumArguments() != 3 || !ret ||
      ret.getNumOperands() != 1 || ret.getOperand(0) != packed.getResult(0) ||
      packed.getOperand(0) != fn.getArgument(0) || packed.getOperand(1) != fn.getArgument(1) ||
      packed.getOperand(2) != fn.getArgument(2))
    throw std::runtime_error(
        "packed FP4 currently requires a standalone projection page with ABI (x, w, scales)");
  if (!configured_target || profile.memory().bytes_per_word != 32 ||
      mlir::cast<mlir::RankedTensorType>(packed.getOperand(0).getType()).getDimSize(0) != 1 ||
      mlir::cast<mlir::RankedTensorType>(packed.getOperand(1).getType()).getDimSize(0) != 32)
    throw std::runtime_error("packed FP4 page requires the configured LPU32 WS target and M1/N32");
  throw std::runtime_error("packed FP4 projection requires native MXM quantization lowering");
}

// Fixed programs have a local time origin per launch. The runtime may
// select a template repeatedly (MoE, radix) or stream paged native blocks.
// Never concatenate their calendars or invent a static routing decision.
struct Calendar {
  mlir::Builder b;
  llvm::SmallVector<mlir::Attribute> launches;

  void append(const rt::BinaryProgram &p, llvm::StringRef role) {
    if (!p.native_blocks.empty()) {
      for (auto [i, block] : llvm::enumerate(p.native_blocks)) {
        append(block, role);
#if FTLPU_HAS_NMX2_PROJECTION
        if (i + 1 == p.native_blocks.size()) continue;
        auto fragments = rt::nmx2_lookahead(p.bindings, block, p.native_blocks[i+1]);
        if (fragments.empty()) continue;
        auto routes = rt::nmx2_prefetch_routes(block.hardware.c2c_streams_per_direction);
        llvm::SmallVector<mlir::Attribute> writes;
        llvm::SmallVector<int64_t> loads(routes.size(), 0);
        for (const auto &f : fragments) {
          auto lane = std::min_element(loads.begin(), loads.end());
          const auto sr = routes[std::distance(loads.begin(), lane)];
          *lane += f.rows;
          const auto field = [&](llvm::StringRef name, int64_t value) {
            return b.getNamedAttr(name, b.getI64IntegerAttr(value));
          };
          writes.push_back(b.getDictionaryAttr({
              field("binding", f.binding), field("page", f.page), field("rows", f.rows),
              field("west_sr", sr), field("slice", f.slice), field("bank", f.bank),
              field("consumer_launch", i+1)}));
        }
        mlir::NamedAttrList launch(mlir::cast<mlir::DictionaryAttr>(launches.back()));
        launch.set("dma_lookahead", b.getArrayAttr(writes));
        launches.back() = launch.getDictionary(b.getContext());
#endif
      }
      return;
    }
    llvm::SmallVector<mlir::Attribute> queues, compute, windows;
    for (const auto &q : p.queues) {
      if (q.commands.empty() && !q.packed_macro_imem)
        continue;
      llvm::SmallVector<int64_t> domains;
      for (auto &op : q.commands)
        if (rt::is_macro_schedule_command(op)) {
          auto d = rt::decode_macro_schedule_command(op);
          for (auto x :
               {d.start_cycle, d.inner_count, d.inner_interval, d.outer_count, d.outer_interval})
            domains.push_back(int64_t(x));
        }
      queues.push_back(
          b.getDictionaryAttr({b.getNamedAttr("kind", b.getI64IntegerAttr(int64_t(q.kind))),
                               b.getNamedAttr("unit", b.getI64IntegerAttr(q.index)),
                               b.getNamedAttr("commands", b.getI64IntegerAttr(q.commands.size())),
                               b.getNamedAttr("macro_domains", b.getDenseI64ArrayAttr(domains))}));
    }
    for (auto &image : p.native_compute_images)
      compute.push_back(b.getDictionaryAttr(
          {b.getNamedAttr(
               "engine",
               b.getStringAttr(image.kind == rt::NativeComputeImage::Kind::Mxm ? "NMX2" : "NVX1")),
           b.getNamedAttr("unit", b.getI64IntegerAttr(image.unit)),
           b.getNamedAttr("words", b.getI64IntegerAttr(image.words.size()))}));
    for (auto &t : p.timelines)
      windows.push_back(
          b.getDictionaryAttr({b.getNamedAttr("stage", b.getStringAttr(t.name)),
                               b.getNamedAttr("begin", b.getI64IntegerAttr(t.start_cycle)),
                               b.getNamedAttr("end", b.getI64IntegerAttr(t.end_cycle))}));
    launches.push_back(
        b.getDictionaryAttr({b.getNamedAttr("role", b.getStringAttr(role)),
                             b.getNamedAttr("last_cycle", b.getI64IntegerAttr(p.max_cycle)),
                             b.getNamedAttr("compute", b.getArrayAttr(compute)),
                             b.getNamedAttr("queues", b.getArrayAttr(queues)),
                             b.getNamedAttr("windows", b.getArrayAttr(windows))}));
  }
};
struct Invocation {
  rt::BinaryProgram program;
#if FTLPU_HAS_CSA2_RADIX
  std::optional<rt::csa2::ExecutionPlan> dynamic;
#endif
  mlir::ArrayAttr calendar;
};

Invocation instantiate(mlir::func::FuncOp f, rt::OperatorMap *map = nullptr) {
  auto module = f->getParentOfType<mlir::ModuleOp>();
  if (!llvm::hasSingleElement(module.getOps<mlir::func::FuncOp>()) || !f.getBody().hasOneBlock())
    throw std::invalid_argument("fixed ABI requires one device function");
  const bool encoded = f->hasAttr("ftlpu.device_commands");
  mlir::Builder b(f.getContext());
  int64_t ordinal = 0;
  for (auto &op : f.front().without_terminator()) {
    if ((encoded ? !llvm::isa<CommandTask>(op) : !llvm::isa<ScheduleTask>(op)) ||
        op.getAttr("ordinal") != b.getI64IntegerAttr(ordinal++))
      throw std::invalid_argument("unexpected device operation or task order");
  }
  auto root = llvm::dyn_cast<TaskView>(f.front().front());
  auto model = target::LPUTargetModel::from_operation(f);
  if (!root || mlir::failed(model))
    throw std::invalid_argument("missing device task or target");
  auto kind = root.getImplementation();
  bool configured =
      model->to_attribute(f.getContext()) == target::LPUTargetModel{}.to_attribute(f.getContext());
  Invocation result;
  Calendar times{b, {}};
  if (kind == "indexer" || kind == "radix") {
#if FTLPU_HAS_CSA2_RADIX
    result.dynamic = radix(module, configured);
    if (auto &indexer = result.dynamic->indexer)
      for (auto &tile : indexer->tiles) {
        times.append(tile.dot, "indexer.dot");
        times.append(tile.scores, "indexer.scores");
      }
    if (auto &selector = result.dynamic->top512)
      for (auto &round : selector->first_round)
        times.append(round, "radix.first_round");
#else
    throw std::invalid_argument("CSA2 Radix requires an LPU32 profile with sufficient memory");
#endif
  } else {
    if (kind == "expert_dispatch") {
#if !FTLPU_HAS_NMX2_PROJECTION
      if (!configured)
        throw std::invalid_argument("MoE tile requires the configured LPU32 target");
#endif
      result.program = experts(module, map);
    } else if (kind == "packed_page")
      result.program = page(module, root, *model, configured);
    else {
#if FTLPU_HAS_NMX2_PROJECTION
      auto program = target::instantiate_resident_tasks(module, map);
      if (!program)
        throw std::invalid_argument("unsupported resident task");
      result.program = std::move(*program);
#else
      throw std::invalid_argument("target lacks resident projection support");
#endif
    }
    times.append(result.program, kind);
  }
  if (times.launches.empty())
    throw std::invalid_argument("empty device calendar");
  result.calendar = b.getArrayAttr(times.launches);
  return result;
}

template <class Src, class Dst> void convert(mlir::func::FuncOp f) {
  mlir::IRRewriter r(f.getContext());
  int64_t ordinal = 0;
  for (auto op : llvm::make_early_inc_range(f.getOps<Src>())) {
    r.setInsertionPoint(op);
    mlir::OperationState state(op.getLoc(), Dst::getOperationName());
    state.addOperands(op->getOperands());
    state.addTypes(op->getResultTypes());
    state.addAttributes(op->getAttrs());
    state.attributes.set("ordinal", r.getI64IntegerAttr(ordinal++));
    r.replaceOp(op, r.create(state)->getResults());
  }
}
} // namespace

mlir::LogicalResult schedule(mlir::func::FuncOp f) {
  try {
    convert<stream::RegionOp, ScheduleTask>(f);
    f->removeAttr("ftlpu.stream_device");
    f->setAttr("ftlpu.device_schedule", mlir::UnitAttr::get(f.getContext()));
    f->setAttr("ftlpu.launch_calendar", instantiate(f).calendar);
    return mlir::success();
  } catch (const std::exception &e) {
    return f.emitError(e.what());
  }
}
mlir::LogicalResult verify(mlir::func::FuncOp f) {
  try {
    if (f->getAttr("ftlpu.launch_calendar") != instantiate(f).calendar)
      return f.emitError("device schedule does not match the fixed ABI calendar");
    return mlir::success();
  } catch (const std::exception &e) {
    return f.emitError(e.what());
  }
}
mlir::LogicalResult lower(mlir::func::FuncOp f) {
  if (mlir::failed(device::verify(f)))
    return mlir::failure();
  convert<ScheduleTask, CommandTask>(f);
  f->removeAttr("ftlpu.device_schedule");
  f->setAttr("ftlpu.device_commands", mlir::UnitAttr::get(f.getContext()));
  return mlir::success();
}

Encoded encode(mlir::ModuleOp module, rt::OperatorMap *map, const std::filesystem::path &path,
               Options args) {
  auto f = *module.getOps<mlir::func::FuncOp>().begin();
  auto first = llvm::dyn_cast<TaskView>(f.front().front());
  if (!first || !f->hasAttr("ftlpu.device_commands"))
    throw std::invalid_argument("missing device commands");
  auto kind = first.getImplementation();
  if ((kind == "indexer" || kind == "radix") &&
      (args.explicitBank || args.verifyIssues || args.commonBarrier || args.hasManifest))
    throw std::invalid_argument("CSA2 requires its configured LPU32 FIFO SXM target and placement");
  if (kind == "expert_dispatch" && (args.explicitBank || args.verifyIssues))
    throw std::invalid_argument(
        "MoE tile uses its own fixed packed-macro schedule and bank placement");
  if (kind == "packed_page" && (args.explicitBank || args.inputStationary))
    throw std::invalid_argument(
        "packed FP4 page requires the configured LPU32 WS target and M1/N32");
  auto invocation = instantiate(f, map);
  if (f->getAttr("ftlpu.launch_calendar") != invocation.calendar)
    throw std::invalid_argument("device command calendar has changed");
#if FTLPU_HAS_CSA2_RADIX
  if (invocation.dynamic) {
    rt::csa2::write_csa2_plan(*invocation.dynamic, path);
    return {{}, true};
  }
#endif
  return {std::move(invocation.program), false};
}
} // namespace ftlpu::compiler::device
