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
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "ftlpu/compiler/Target/packed_fp4_page.hpp"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Target/native_projection.hpp"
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
#include "mlir/Parser/Parser.h"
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

namespace {

#include "DeviceTaskPackage.inc"
#include "DeviceTaskImages.inc"

enum class InputStage {
    Kernel,
    Stream,
    Schedule,
    VerifiedSchedule,
    Command,
};

struct Args {
    bool emitDeviceTasks=false;
    std::filesystem::path deviceTaskInputs;
    std::string projection_paging;
    std::filesystem::path input;
    std::filesystem::path output;
    bool emit_operator_map{};
    std::filesystem::path logical_inputs;
    std::filesystem::path target_config;
    std::string sxm_architecture;
    InputStage input_stage{InputStage::Kernel};
    bool explicit_ffn_schedule{false};
    ftlpu::compiler::FfnScheduleStrategy ffn_schedule{
        ftlpu::compiler::FfnScheduleStrategy::Tail};
    ftlpu::compiler::AttentionScheduleStrategy attention_schedule{
        ftlpu::compiler::AttentionScheduleStrategy::Tail};
    bool projection_rope_overlap_enabled{false};
    bool projection_rope_overlap_specified{false};
    ftlpu::compiler::target::MxmExecutionPolicy mxm_execution_policy{
        ftlpu::compiler::target::MxmExecutionPolicy::Auto};
    std::int64_t weight_bank{-1};
    std::int64_t kv_cache_capacity{0};
    std::int64_t decode_past_len{0}, decode_current_len{0};
    bool pass_timing{false};
    ftlpu::compiler::target::IcuCompressionMode icu_compression{
        ftlpu::compiler::target::IcuCompressionMode::RawMacro};
    bool icu_compression_specified{false};
    bool verify_icu_issues{false};
    bool direct_ffn_up_3d{false};
    bool common_barrier{false};
    bool emit_plan{false};
    bool require_resolved_handoffs{false};
    std::filesystem::path input_plan;
    ftlpu::compiler::TritonKernelOptions triton;
};

InputStage parse_input_stage(const std::string& value)
{
    if (value == "kernel") return InputStage::Kernel;
    if (value == "stream") return InputStage::Stream;
    if (value == "schedule") return InputStage::Schedule;
    if (value == "verified-schedule") return InputStage::VerifiedSchedule;
    if (value == "command") return InputStage::Command;
    throw std::runtime_error("unknown input stage: " + value);
}

Args parse_args(int argc, char** argv)
{
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc)
                throw std::runtime_error("missing value for " + argument);
            return argv[i];
        };
        if (argument == "--input") args.input = next();
        else if (argument == "--output") args.output = next();
        else if (argument == "--input-plan") args.input_plan = next();
        else if (argument == "--require-resolved-handoffs") args.require_resolved_handoffs=true;
        else if (argument == "--emit-operator-map") args.emit_operator_map = true;
        else if (argument == "--emit-plan") args.emit_plan = true;
        else if (argument == "--emit-device-tasks") args.emitDeviceTasks = true;
        else if (argument == "--device-task-inputs") args.deviceTaskInputs=next();
        else if (argument == "--logical-inputs") args.logical_inputs = next();
        else if (argument == "--input-stage")
            args.input_stage = parse_input_stage(next());
        else if (argument == "--target-config") args.target_config = next();
        else if (argument == "--sxm-architecture") {
            args.sxm_architecture = next();
            if (args.sxm_architecture != "fifo" && args.sxm_architecture != "wide")
                throw std::runtime_error("SXM architecture must be fifo");
        }
        else if (argument == "--triton-kernels") args.triton.manifest = next();
        else if (argument == "--triton-tuning") args.triton.tuning_table = next();
        else if (argument == "--triton-attention-projections") {
            args.triton.attention_projections = next();
            if (!ftlpu::compiler::is_triton_attention_projection_set(args.triton.attention_projections))
                throw std::runtime_error("--triton-attention-projections expects q, k, v, qkv or qkvo");
        }
        else if (argument == "--triton-loop-order") {
            args.triton.loop_order = next();
            if (!ftlpu::compiler::is_triton_loop_order(args.triton.loop_order))
                throw std::runtime_error("--triton-loop-order expects a permutation of mnk");
        }
        else if (argument == "--triton-reuse-weights") args.triton.reuse_weights = true;
        else if (argument == "--triton-block-n") {
            const auto value = next();
            if (value != "64" && value != "128" && value != "256")
                throw std::runtime_error("--triton-block-n expects 64, 128 or 256");
            args.triton.block_n = std::stoll(value);
        }
        else if (argument == "--weight-bank")
            args.weight_bank = std::stoll(next());
        else if (argument == "--kv-cache-capacity")
            args.kv_cache_capacity = std::stoll(next());
        else if (argument == "--decode-past-len")
            args.decode_past_len = std::stoll(next());
        else if (argument == "--decode-current-len")
            args.decode_current_len = std::stoll(next());
        else if (argument == "--pass-timing")
            args.pass_timing = true;
        else if (argument == "--common-barrier")
            args.common_barrier = true;
        else if (argument == "--verify-icu-issues")
            args.verify_icu_issues = true;
        else if (argument == "--direct-ffn-up-3d")
            args.direct_ffn_up_3d = true;
        else if (argument == "--icu-macro-schedule") {
            args.icu_compression =
                ftlpu::compiler::target::IcuCompressionMode::RawMacro;
            args.icu_compression_specified = true;
        }
        else if (argument == "--icu-compression") {
            const std::string value = next();
            const auto parsed = ftlpu::compiler::target::
                parse_icu_compression_mode(value);
            if (!parsed)
                throw std::runtime_error(
                    "unknown ICU compression mode: " + value);
            args.icu_compression = *parsed;
            args.icu_compression_specified = true;
        }

        else if (argument == "--ffn-schedule") {
            args.explicit_ffn_schedule = true;
            const std::string value = next();
            if (value == "tail")
                args.ffn_schedule =
                    ftlpu::compiler::FfnScheduleStrategy::Tail;
            else if (value == "fused")
                args.ffn_schedule =
                    ftlpu::compiler::FfnScheduleStrategy::Fused;
            else
                throw std::runtime_error(
                    "unknown FFN schedule strategy: " + value);
        } else if (argument == "--attention-schedule") {
            const std::string value = next();
            if (value == "tail")
                args.attention_schedule =
                    ftlpu::compiler::AttentionScheduleStrategy::Tail;
            else if (value == "fused")
                args.attention_schedule =
                    ftlpu::compiler::AttentionScheduleStrategy::Fused;
            else
                throw std::runtime_error(
                    "unknown Attention schedule strategy: " + value);
        } else if (argument == "--projection-paging") {
            args.projection_paging = next();
            if (args.projection_paging != "capacity" && args.projection_paging != "bandwidth" &&
                args.projection_paging != "bandwidth-uniform" && args.projection_paging != "bandwidth-local")
                throw std::runtime_error("--projection-paging expects capacity, bandwidth-uniform, bandwidth-local or bandwidth");
        } else if (argument == "--projection-rope-overlap") {
            args.projection_rope_overlap_specified = true;
            const std::string value = next();
            if (value == "on")
                args.projection_rope_overlap_enabled = true;
            else if (value == "off")
                args.projection_rope_overlap_enabled = false;
            else
                throw std::runtime_error(
                    "unknown projection-RoPE overlap setting: " + value);
        } else if (argument == "--mxm-execution") {
            const std::string value = next();
            auto parsed = ftlpu::compiler::target::
                parse_mxm_execution_policy(value);
            if (mlir::failed(parsed))
                throw std::runtime_error(
                    "unknown MXM execution policy: " + value);
            args.mxm_execution_policy = *parsed;
        } else {
            throw std::runtime_error("unknown argument: " + argument);
        }
    }
    if (!args.deviceTaskInputs.empty() && !args.emitDeviceTasks)
        throw std::runtime_error("--device-task-inputs requires --emit-device-tasks");
    if (args.input.empty() || args.output.empty())
        throw std::runtime_error(
            "usage: ftlpu-compile --input in.mlir --output program.ftlpu "
            "[--input-stage kernel|stream|schedule|verified-schedule|command] "
            "[--logical-inputs logical-tensor-files.txt (kernel input)] "
            "[--emit-plan (write symbolic Plan IR before physical allocation)] "
            "[--emit-device-tasks (output a manifest of images at planned drains)] "
            "[--device-task-inputs inputs.txt (also build a model package with SRAM handoffs)] "
            "[--input-plan plan.mlir (bind an existing Plan to the Kernel input)] "
            "[--emit-operator-map] [--target-config target.json] [--weight-bank 0|1] "
            "[--sxm-architecture fifo] "
            "[--kv-cache-capacity tokens] "
            "[--decode-past-len tokens --decode-current-len 1] "
            "[--mxm-execution auto|ws|is] "
            "[--icu-compression raw-macro] "
            "[--common-barrier (raw-macro synchronization)] "

            "[--verify-icu-issues] "
            "[--direct-ffn-up-3d (standalone, SRAM-preloaded)] "
            "[--ffn-schedule tail|fused] "
            "[--attention-schedule tail|fused] "
            "[--projection-rope-overlap on|off] [--projection-paging capacity|bandwidth-uniform|bandwidth-local|bandwidth] "
            "[--triton-kernels manifest.json [--triton-block-n 64|128|256] "
            "[--triton-attention-projections q|k|v|qkv|qkvo] "
            "[--triton-loop-order mnk [--triton-reuse-weights]] [--triton-tuning table.json]]");
    const bool acceptsPlan=args.input_stage==InputStage::Kernel;
    if (!args.input_plan.empty() && (!acceptsPlan || args.emit_plan || args.direct_ffn_up_3d))
        throw std::runtime_error("--input-plan requires a Kernel input and executable output");
    if (args.require_resolved_handoffs && !acceptsPlan)
        throw std::runtime_error("--require-resolved-handoffs needs Kernel input");
    if (args.emit_plan && !acceptsPlan)
        throw std::runtime_error("--emit-plan requires a Kernel input");
    if (args.triton.reuse_weights && args.triton.loop_order.empty())
        throw std::runtime_error("--triton-reuse-weights requires --triton-loop-order");
    if (((args.triton.block_n || !args.triton.loop_order.empty() || !args.triton.tuning_table.empty())
            && args.triton.manifest.empty())
        || (!args.triton.manifest.empty() && (args.direct_ffn_up_3d
            || (args.input_stage != InputStage::Kernel))))
        throw std::runtime_error("Triton selection requires a manifest and a Kernel input");
    if (!args.triton.tuning_table.empty() && (args.triton.block_n || !args.triton.loop_order.empty()))
        throw std::runtime_error("--triton-tuning selects its own configuration; omit explicit tile and loop options");
    if (!args.triton.attention_projections.empty()
        && (!args.triton.block_n || !args.triton.loop_order.empty()))
        throw std::runtime_error("--triton-attention-projections requires --triton-block-n and a one-dimensional tile");
    args.triton.target_config = args.target_config.string();
    args.triton.weight_bank = args.weight_bank;
    args.triton.attention_schedule =
        args.attention_schedule == ftlpu::compiler::AttentionScheduleStrategy::Fused ? "fused" : "tail";
    return args;
}

ftlpu::compiler::target::LPUTargetModel load_target(
    const std::filesystem::path& path)
{
    ftlpu::compiler::target::LPUTargetModel target;
    if (path.empty()) return target;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error(
            "cannot read target configuration: " + path.string());
    std::ostringstream buffer;
    buffer << file.rdbuf();
    std::string error;
    auto parsed = ftlpu::compiler::target::LPUTargetModel::from_json(
        buffer.str(), error);
    if (mlir::failed(parsed))
        throw std::runtime_error("invalid target configuration: " + error);
    return *parsed;
}

llvm::json::Value read_triton_json(llvm::StringRef path, llvm::StringRef description)
{
    const auto file = llvm::MemoryBuffer::getFile(path);
    if (!file)
        throw std::runtime_error(("cannot read " + description + ": " + path).str());
    auto json = llvm::json::parse((*file)->getBuffer());
    if (!json)
        throw std::runtime_error(("invalid " + description + ": " +
                                  llvm::toString(json.takeError())).str());
    return std::move(*json);
}

void select_moe_profile(
    llvm::StringRef path, std::uint64_t target_abi,
    ftlpu::compiler::native::MoeTileConfig& config)
{
    const auto json = read_triton_json(path, "Triton tuning table");
    const auto* root = json.getAsObject();
    if (!root || root->getString("format") != "ftlpu.triton-tuning.v1" ||
        root->getInteger("schedule_revision") != 1)
        throw std::runtime_error("invalid Triton tuning table for dynamic MoE");
    const auto* profiles = root->getArray("moe_profiles");
    if (!profiles) {
        if (root->get("moe_profiles"))
            throw std::runtime_error("invalid Triton MoE profile list");
        llvm::errs() << "Triton MoE: no measured profiles, using native expert\n";
        return;
    }
    bool matched = false;
    for (const auto& entry : *profiles) {
        const auto* profile = entry.getAsObject();
        if (!profile)
            throw std::runtime_error("invalid Triton MoE profile");
        if (profile->getString("context") != "lpu32/nmx2/bf16/h32/f32/rows4/softmax/sigmoid")
            continue;
        const auto* shape = profile->getArray("shape");
        const auto baseline = profile->getInteger("baseline_cycles");
        const auto cycles = profile->getInteger("cycles");
        const auto direct = profile->getBoolean("gate_direct");
        const auto reuse = profile->getBoolean("reuse_gate_weight");
        const auto abi_text = profile->getString("target_abi");
        std::uint64_t measured_abi = 0;
        if (!shape || shape->size() != 3 || !baseline || !cycles ||
            *cycles <= 0 || *cycles >= *baseline || !direct || !reuse ||
            (!*direct && !*reuse) || !abi_text || abi_text->getAsInteger(0, measured_abi))
            throw std::runtime_error("invalid measured Triton MoE configuration");
        if (measured_abi != target_abi || (*shape)[0].getAsInteger() != config.tokens ||
            (*shape)[1].getAsInteger() != config.experts ||
            (*shape)[2].getAsInteger() != config.k)
            continue;
        if (matched)
            throw std::runtime_error("duplicate measured Triton MoE shape");
        matched = true;
        config.gate_direct = *direct;
        config.gate_weight_reuse = *reuse;
        llvm::errs() << "Triton MoE profile selected (" << *baseline << " -> "
                     << *cycles << " measured cycles)\n";
    }
    if (!matched)
        llvm::errs() << "Triton MoE: no matching measured shape, using native expert\n";
}

// CSA2 has a runtime-dependent Radix workset, so its executable contains
// static Indexer instruction images and a separate host-driven Radix plan.
bool lower_csa2(mlir::ModuleOp module, const Args& args,
               bool configured_target)
{
#if !FTLPU_HAS_CSA2_RADIX
    throw std::runtime_error("CSA2 Radix requires an LPU32 profile with sufficient memory");
#else
    namespace csa2 = ftlpu::software::runtime::csa2;
    namespace emit = ftlpu::compiler::native::csa2;
    using namespace ftlpu::compiler::tensor;
    const auto functions = module.getOps<mlir::func::FuncOp>();
    if (!llvm::hasSingleElement(functions))
        throw std::runtime_error("CSA2 emission requires one bound Tensor function");
    auto [score, top] = ftlpu::compiler::csa2Tasks<IndexerScoreTaskOp,Top512TaskOp>(*functions.begin());
    mlir::Builder builder(module.getContext());
    if ((score && score.getPhysicalPorts() != csa2Ports(builder, true)) ||
        (top && top.getPhysicalPorts() != csa2Ports(builder, false)))
        throw std::runtime_error("CSA2 Tensor ports conflict with the executable ABI");
    if (!configured_target ||
        args.weight_bank >= 0 || args.direct_ffn_up_3d ||
        args.verify_icu_issues || args.common_barrier ||
        !args.triton.manifest.empty())
        throw std::runtime_error("CSA2 requires its configured LPU32 FIFO SXM target and placement");
    if (mlir::failed(mlir::verify(module)))
        throw std::runtime_error("invalid CSA2 Tensor IR");
    const auto scores = score ? score.getScores().getType() : top.getScores().getType();
    const auto count = scores.getDimSize(0);
    if (count < 512 || count > 16384 || (top && top.getIndices().getType().getDimSize(0) != 512))
        throw std::runtime_error("CSA2 lowering requires 512..16384 candidates");
    csa2::ExecutionPlan plan{static_cast<csa2::U>(count)};
    if (score) {
        const auto query = score.getQuery().getType();
        const auto heads = query.getDimSize(0);
        const auto dimension = query.getDimSize(1);
        if (heads > 32 || dimension > 128)
            throw std::runtime_error("CSA2 Indexer exceeds the Direct16 head or dimension limit");
        const auto buffers = score->getAttrOfType<mlir::IntegerAttr>("ftlpu.weight_buffers");
        if (!buffers || buffers.getInt() < 1 || buffers.getInt() > 2)
            throw std::runtime_error("CSA2 requires a bound MXM weight buffer count");
        plan.indexer = emit::lower_indexer({plan.candidates,
            static_cast<csa2::U>(heads), static_cast<csa2::U>(dimension)}, score.getGroupsPerPage(),
            static_cast<csa2::U>(buffers.getInt()));
    }
    if (top) plan.top512 = emit::lower_top512(plan.candidates, top.getPackLimit());
    if (args.output.has_parent_path())
        std::filesystem::create_directories(args.output.parent_path());
    csa2::write_csa2_plan(plan, args.output);
    return true;
#endif
}

// MoE owns a dynamic device workset. Static Tensor/Stream scheduling cannot
// expand its expert tasks without evaluating the router at compile time.
// Native run descriptors have stable identities prior to serialization.
// Only emit mappings explicitly recorded by the owning lowering.
void write_operator_map(const Args &args, const ftlpu::software::runtime::OperatorMap &runs,
                        const ftlpu::software::runtime::BinaryProgram &program)
{
    if (!args.emit_operator_map) return;
    auto path = args.output;
    path += ".operators.json";
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    ftlpu::software::runtime::write_operator_json(
        out, runs, ftlpu::software::runtime::operator_program_id(args.output), &program);
    out << '\n';
    out.close();
    if (runs.runs.empty() && runs.bindings.empty())
        llvm::errs() << "warning: no native operator mapping available for this lowering\n";
}

// Select before Kernel -> Plan so direct compilation and saved plans
// use the same RCU dispatch width, MEM domains and NMX2 task repeats.
void select_moe_template(ftlpu::compiler::kernel::MoeOp moe, const Args& args,
                         std::uint64_t target_abi)
{
    auto config = ftlpu::compiler::plan::moeConfig(moe);
    const auto h = config.hidden_width, intermediate = config.expert_width;
    constexpr auto width = ftlpu::software::runtime::kMoeTileWidth;
    if ((h != width || intermediate != width) && (!args.triton.manifest.empty() || !args.triton.tuning_table.empty()))
        throw std::runtime_error("single-panel Triton schedules cannot target multi-panel experts");

    if (!args.triton.manifest.empty()) {
        const auto json = read_triton_json(args.triton.manifest, "Triton expert manifest");
        const auto* root = json.getAsObject();
        const auto* kernels = root ? root->getArray("kernels") : nullptr;
        const auto* expert = kernels && kernels->size() == 1 ? kernels->front().getAsObject() : nullptr;
        const auto* rows = expert ? expert->getArray("valid_rows") : nullptr;
        const auto* bindings = expert ? expert->getArray("bindings") : nullptr;
        if (!expert || root->getString("format") != "ftlpu.triton-kernels.v1"
            || expert->getString("kind") != "bf16_moe_gate_up_swiglu"
            || expert->getInteger("h") != width || expert->getInteger("f") != width
            || !rows || (rows->size() != 2 && rows->size() != 4)
            || !bindings || bindings->size() != 4 || (*bindings)[0].getAsString() != "activation"
            || (*bindings)[1].getAsString() != "gate_weight" || (*bindings)[2].getAsString() != "up_weight"
            || (*bindings)[3].getAsString() != "swiglu" || !expert->getBoolean("gate_direct")
            || !expert->getBoolean("reuse_gate_weight") || args.triton.block_n || !args.triton.loop_order.empty())
            throw std::runtime_error("expected one verified BF16 Gate/Up expert template with verified row masks");
        for (auto [i,row] : llvm::enumerate(*rows))
            if (row.getAsInteger() != static_cast<int64_t>(i+1))
                throw std::runtime_error("Triton expert requires consecutive masks from one row");
        if (const auto* flag = expert->get("retime_gate_reuse"); flag && !flag->getAsBoolean())
            throw std::runtime_error("expected boolean retime_gate_reuse");
        if (args.triton.tuning_table.empty()) {
            config.gate_direct = *expert->getBoolean("gate_direct");
            config.gate_weight_reuse = *expert->getBoolean("reuse_gate_weight");
            config.retime_gate_reuse = expert->getBoolean("retime_gate_reuse").value_or(false);
        } else {
            select_moe_profile(args.triton.tuning_table, target_abi, config);
        }
        if (config.gate_direct || config.retime_gate_reuse)
            throw std::runtime_error("NMX2 does not support legacy direct Gate or task retiming");
        if (config.gate_weight_reuse && (rows->size()!=4 || !*expert->getBoolean("reuse_gate_weight")))
            throw std::runtime_error("NMX2 expert reuse requires TTIR for Rows=1..4");
        const auto taskRows = config.gate_weight_reuse ? 4u : 2u;
        moe->setAttr("ftlpu.triton_expert_rows", mlir::Builder(moe.getContext()).getI64IntegerAttr(taskRows));
        llvm::errs() << "Triton BF16 expert NMX2 task_rows=" << taskRows
                     << " reuse_gate_weight=" << config.gate_weight_reuse << '\n';
    }
}

bool lower_moe(mlir::ModuleOp module, const Args& args)
{
    using MoeOp=ftlpu::compiler::tensor::MoeTileTaskOp;
    MoeOp moe;
    unsigned count = 0;
    module.walk([&](MoeOp op) { moe = op; ++count; });
    if (!count) return false;
    mlir::Builder builder(module.getContext());
    if (moe.getPhysicalPorts()!=ftlpu::compiler::tensor::expertTilePorts(builder))
        throw std::runtime_error("physical ports do not match the device expert templates");

    auto function = moe->getParentOfType<mlir::func::FuncOp>();
    auto functions = module.getOps<mlir::func::FuncOp>();
    if (args.input_stage != InputStage::Kernel || count != 1 ||
        !function || function.isDeclaration() || !function.getBody().hasOneBlock() ||
        std::distance(functions.begin(), functions.end()) != 1)
        throw std::runtime_error("MoE lowering requires a standalone Kernel function");
    auto& block = function.getBody().front();
    auto result = llvm::dyn_cast<mlir::func::ReturnOp>(block.getTerminator());
    if (&block.front() != moe.getOperation() || !result ||
        moe->getNextNode() != result.getOperation() ||
        result.getNumOperands() != 1 || result.getOperand(0) != moe.getResult() ||
        block.getNumArguments() != moe.getNumOperands())
        throw std::runtime_error("MoE function must return its single MoE result");
    for (unsigned i = 0; i < moe.getNumOperands(); ++i)
        if (moe.getOperand(i) != block.getArgument(i))
            throw std::runtime_error("MoE operands must follow the function ABI order");

    if (args.weight_bank >= 0 || args.verify_icu_issues || args.direct_ffn_up_3d)
        throw std::runtime_error("MoE tile uses its own fixed packed-macro schedule and bank placement");

    auto config = ftlpu::compiler::plan::moeConfig(moe);
    const ftlpu::compiler::native::MoeTilePlan *selected = nullptr;
#if FTLPU_HAS_NMX2_PROJECTION
    const auto selection = ftlpu::compiler::plan::readMoeMatmuls(
        moe->getAttrOfType<mlir::DictionaryAttr>("ftlpu.moe_matmuls"), config);
    selected = &selection;
#endif
#if FTLPU_HAS_NMX2_PROJECTION
    auto profile = ftlpu::compiler::target::LPUTargetModel::from_operation(module.getOperation());
    if (mlir::failed(profile)) throw std::runtime_error("invalid MoE target");
    const auto active = profile->throughput().mxms_per_hemisphere;
    if (active < 1 || active > std::int64_t(ftlpu::hw::kMxmsPerHemisphere) ||
        profile->abi_fingerprint() != ftlpu::software::runtime::lpu_32stream_target_abi(active) ||
        profile->to_attribute(module.getContext()).get("icu_memory") !=
            load_target({}).to_attribute(module.getContext()).get("icu_memory"))
        throw std::runtime_error("MoE tile requires the configured LPU32 target");
#endif
    ftlpu::software::runtime::OperatorMap runs;
    auto *map = args.emit_operator_map ? &runs : nullptr;
    auto tile = ftlpu::compiler::native::build_moe_tile_program(config, map, selected);
    if (args.output.has_parent_path())
        std::filesystem::create_directories(args.output.parent_path());
#if FTLPU_HAS_NMX2_PROJECTION
    tile.program.hardware.mxms_per_hemisphere = static_cast<std::uint32_t>(active);
    tile.program.target_name = profile->name();
    tile.program.target_abi = ftlpu::software::runtime::executable_target_abi(tile.program.hardware);
    for (auto& block : tile.program.native_blocks) {
        block.hardware = tile.program.hardware;
        block.target_name = tile.program.target_name;
        block.target_abi = tile.program.target_abi;
    }
#endif
    ftlpu::software::runtime::write_binary_program(tile.program, args.output);
    write_operator_map(args, runs, tile.program);
    return true;
}

// Give a plain Kernel SSA module the same logical binding contract as an
// imported graph. The connected planner owns physical binding order and files.
std::vector<std::filesystem::path> connected_outputs(const Args &args, const std::filesystem::path &directory)
{
    namespace fs = std::filesystem;
    // Keep source files intact when a compile is retried. The graph packer
    // publishes inputs.txt, input<N>.bin and its reports beside the binary.
    const auto graphArtifact = [](const fs::path& path) {
        auto name = path.filename().string();
#ifdef _WIN32
        name = llvm::StringRef(name).lower();
#endif
        return name == "inputs.txt" || name == "graph_plan.json" || name == "plan.mlir" ||
               name == "decoder_layer.schedule.mlir" || name == "lowering_path.json" ||
               (name.starts_with("input") && name.ends_with(".bin") && name.size() > 9 &&
                name.find_first_not_of("0123456789", 5) == name.size()-4);
    };
    if (graphArtifact(args.output) &&
        !(args.emit_plan && llvm::StringRef(args.output.filename().string()).equals_insensitive("plan.mlir")))
        throw std::runtime_error("executable name conflicts with graph artifact: " + args.output.string());
    // Include aliases of existing artifact files (including filesystem links).
    std::vector<fs::path> outputs;
    for (const auto &entry : fs::directory_iterator(directory))
        if (graphArtifact(entry.path()) && entry.is_regular_file() &&
            (args.input_plan.empty() || !llvm::StringRef(entry.path().filename().string()).equals_insensitive("plan.mlir")))
            outputs.push_back(entry.path());
    for (const auto& artifact : {args.output, fs::path(args.output).concat(".resource_plan.json")})
        if (fs::exists(artifact)) outputs.push_back(artifact);
    return outputs;
}

void protect_connected_input(const std::filesystem::path &source, const std::vector<std::filesystem::path> &outputs)
{
    for (const auto &output : outputs)
        if (std::filesystem::equivalent(source, output))
            throw std::runtime_error("graph input would be overwritten: " + source.string());
}

void bind_logical_inputs(mlir::ModuleOp module, const Args& args)
{
    if (args.input_stage != InputStage::Kernel)
        throw std::runtime_error("--logical-inputs requires --input-stage kernel");
    auto functions = module.getOps<mlir::func::FuncOp>();
    if (std::distance(functions.begin(), functions.end()) != 1)
        throw std::runtime_error("--logical-inputs requires one kernel function");
    auto function = *functions.begin();
    if (function->hasAttr("ftlpu.logical_inputs"))
        throw std::runtime_error("kernel already declares logical input files");
    if (!function.getBody().hasOneBlock())
        throw std::runtime_error("--logical-inputs requires one defined, single-block kernel function");
    for (auto &op : function.front())
        if (llvm::isa<ftlpu::compiler::kernel::PackedFp4ProjectionOp,
                      ftlpu::compiler::kernel::MoeOp>(op))
            throw std::runtime_error("standalone hardware pages use their native input ABI and cannot use --logical-inputs");

    namespace fs = std::filesystem;
    const auto manifest = fs::absolute(args.logical_inputs);
    const auto directory = fs::absolute(args.output).parent_path();
    std::ifstream listing(manifest);
    if (!listing)
        throw std::runtime_error("cannot open logical input list: " + manifest.string());
    fs::create_directories(directory);
    const auto outputs = connected_outputs(args, directory);
    const auto checkSource = [&](const fs::path &source) { protect_connected_input(source, outputs); };
    checkSource(args.input);
    checkSource(manifest);
    mlir::Builder builder(module.getContext());
    llvm::SmallVector<mlir::Attribute> files;
    std::string line;
    while (std::getline(listing, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto file = manifest.parent_path() / fs::path(line);
        if (!fs::is_regular_file(file))
            throw std::runtime_error("missing logical tensor file: " + file.string());
        checkSource(file);
        files.push_back(builder.getStringAttr(file.lexically_normal().string()));
    }
    if (listing.bad() || files.size() != function.getNumArguments())
        throw std::runtime_error("provide one logical tensor file per function argument, in argument order");
    function->setAttr("ftlpu.logical_inputs", builder.getArrayAttr(files));
    function->setAttr("ftlpu.artifact_directory", builder.getStringAttr(directory.string()));
}

} // namespace

int main(int argc, char** argv)
try {
    llvm::InitLLVM initLLVM(argc, argv);
    Args args = parse_args(argc, argv);
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect,
        ftlpu::compiler::kernel::KernelDialect,
        ftlpu::compiler::tensor::TensorDialect,
        ftlpu::compiler::stream::StreamDialect,
        ftlpu::compiler::schedule::ScheduleDialect,
        ftlpu::compiler::command::CommandDialect>();
    mlir::MLIRContext context(registry);
    context.disableMultithreading();
    context.loadAllAvailableDialects();
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(
        args.input.string(), &context);
    if (!module) return 1;
    if (!args.logical_inputs.empty()) bind_logical_inputs(*module, args);
    auto funcs = module->getOps<mlir::func::FuncOp>();
    const bool connectedKernel = args.input_stage == InputStage::Kernel && !args.emit_plan &&
        llvm::hasSingleElement(funcs) && (*funcs.begin())->hasAttr("ftlpu.logical_inputs");
    if (!args.input_plan.empty() || connectedKernel) {
        if (!llvm::hasSingleElement(funcs))
            throw std::runtime_error("--input-plan requires one Kernel function");
        const auto dir = std::filesystem::absolute(args.output).parent_path();
        std::filesystem::create_directories(dir);
        const auto outputs = connected_outputs(args, dir);
        protect_connected_input(args.input, outputs);
        if (!args.input_plan.empty()) protect_connected_input(args.input_plan, outputs);
        if (auto bindings=(*funcs.begin())->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs"))
        for (auto binding : bindings) {
            auto file = mlir::dyn_cast<mlir::StringAttr>(binding);
            if (!file) throw std::runtime_error("expected a logical input file name");
            protect_connected_input(file.getValue().str(), outputs);
        }
        (*funcs.begin())->setAttr("ftlpu.artifact_directory", mlir::StringAttr::get(&context,dir.string()));
    }
    if (!args.projection_paging.empty())
        (*module)->setAttr("ftlpu.projection_paging", mlir::StringAttr::get(&context,args.projection_paging));
    if (args.emit_plan) {
        auto functions = module->getOps<mlir::func::FuncOp>();
        if (!llvm::hasSingleElement(functions) || (*functions.begin()).isDeclaration())
            throw std::runtime_error("--emit-plan requires one defined Kernel function");
        if (std::filesystem::exists(args.output)) {
            auto protect = [&](const std::filesystem::path &source) {
                if (std::filesystem::equivalent(source, args.output))
                    throw std::runtime_error("Plan output would overwrite a graph input: " + source.string());
            };
            protect(args.input);
            auto bindings = (*functions.begin())->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs");
            if (bindings)
                for (auto item : bindings) {
                    auto file = mlir::dyn_cast<mlir::StringAttr>(item);
                    if (!file) throw std::runtime_error("expected logical input file names");
                    protect(file.getValue().str());
                }
        }
    }
    (*module)->setAttr("ftlpu.sxm_wide",
            mlir::BoolAttr::get(&context, true));
    const auto inheritedProjectionRopeOverlap =
        (*module)->getAttrOfType<mlir::BoolAttr>(
            "ftlpu.projection_rope_overlap");
    const bool projectionRopeOverlapEnabled =
        args.projection_rope_overlap_specified
            ? args.projection_rope_overlap_enabled
            : (inheritedProjectionRopeOverlap &&
               inheritedProjectionRopeOverlap.getValue());
    (*module)->setAttr("ftlpu.projection_rope_overlap",
        mlir::BoolAttr::get(&context, projectionRopeOverlapEnabled));

    const auto target = load_target(args.target_config);
    const bool hasCsa2 = module->walk([](mlir::Operation *op) {
        return llvm::isa<ftlpu::compiler::kernel::IndexerScoreOp,ftlpu::compiler::kernel::Top512IndicesOp>(op)
            ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
    }).wasInterrupted();
    if (args.direct_ffn_up_3d
        && args.input_stage != InputStage::Stream)
        throw std::runtime_error(
            "--direct-ffn-up-3d requires --input-stage stream");
    if (args.direct_ffn_up_3d && args.weight_bank >= 0)
        throw std::runtime_error(
            "--direct-ffn-up-3d takes banks from explicit route placement; do not pass --weight-bank");
    if (args.direct_ffn_up_3d) {
        std::size_t functionCount = 0;
        bool declaration = false;
        for (mlir::func::FuncOp function :
             module->getOps<mlir::func::FuncOp>()) {
            ++functionCount;
            declaration |= function.isDeclaration();
        }
        if (functionCount != 1 || declaration)
            throw std::runtime_error(
                "--direct-ffn-up-3d requires exactly one defined function");
    }
    if (!args.target_config.empty()
        || args.input_stage == InputStage::Stream)
        (*module)->setAttr("ftlpu.target", target.to_attribute(&context));
    if (args.weight_bank >= target.memory().banks_per_slice)
        throw std::runtime_error(
            "weight bank is outside the target memory");
    if (args.kv_cache_capacity < 0)
        throw std::runtime_error(
            "KV cache capacity must be non-negative");
    if (args.decode_past_len || args.decode_current_len) {
        if (args.decode_past_len<=0 || args.decode_current_len!=1 ||
            args.decode_past_len>=args.kv_cache_capacity)
            throw std::runtime_error("one-token Decode requires a live prefix and space in KV cache");
        mlir::Builder b(&context);
        (*module)->setAttr("ftlpu.decode_past_len",b.getI64IntegerAttr(args.decode_past_len));
        (*module)->setAttr("ftlpu.decode_current_len",b.getI64IntegerAttr(1));
    }
    if (args.kv_cache_capacity > 0)
        (*module)->setAttr("ftlpu.kv_cache_capacity",
            mlir::IntegerAttr::get(
                mlir::IntegerType::get(&context, 64),
                args.kv_cache_capacity));
    (*module)->setAttr("ftlpu.mxm_execution_policy",
        mlir::StringAttr::get(&context,
            ftlpu::compiler::target::mxm_execution_policy_name(
                args.mxm_execution_policy)));
    using PlanIo = ftlpu::compiler::PlanPassOptions::Io;
    ftlpu::compiler::PlanPassOptions planningOptions;
    if (args.explicit_ffn_schedule) planningOptions.ffn = args.ffn_schedule;
    (*module)->setAttr("ftlpu.ffn_schedule", mlir::StringAttr::get(&context,
        args.ffn_schedule == ftlpu::compiler::FfnScheduleStrategy::Fused ? "fused" : "tail"));
    const auto existingLowering =
        (*module)->getAttrOfType<mlir::StringAttr>("ftlpu.command_lowering");
    const bool directLowering = args.direct_ffn_up_3d
        || args.input_stage != InputStage::Command
        || (existingLowering && existingLowering.getValue() == "direct");
    auto requestedCompression = args.icu_compression;
    bool hasCompressionMode = args.icu_compression_specified;
    if (!args.icu_compression_specified)
        if (const auto attr = (*module)->getAttrOfType<mlir::StringAttr>("ftlpu.icu_compression")) {
            const auto parsed = ftlpu::compiler::target::parse_icu_compression_mode(attr.getValue().str());
            if (!parsed) throw std::runtime_error("invalid inherited ftlpu.icu_compression");
            requestedCompression = *parsed;
            hasCompressionMode = true;
        }
    const auto effectiveCompression = requestedCompression;
    (*module)->setAttr("ftlpu.icu_compression", mlir::StringAttr::get(&context,"raw-macro"));
    if (args.common_barrier) {
        if (effectiveCompression != ftlpu::compiler::target::IcuCompressionMode::RawMacro)
            throw std::runtime_error("--common-barrier requires --icu-compression raw-macro");
        (*module)->setAttr("ftlpu.common_barrier_protocol",
            mlir::BoolAttr::get(&context, true));
    }
    // Keep the old attribute during the command-IR compatibility window.
    (*module)->setAttr("ftlpu.icu_macro_schedule",
        mlir::BoolAttr::get(&context,
            effectiveCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro
                || effectiveCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro));
    (*module)->setAttr("ftlpu.command_lowering",
        mlir::StringAttr::get(&context,
            directLowering ? "direct" : "legacy"));
    if (args.direct_ffn_up_3d)
        (*module)->setAttr("ftlpu.external_sram_preload",
            mlir::BoolAttr::get(&context, true));

#if FTLPU_HAS_NMX2_PROJECTION
    // Only the public resident ABI has a single set of caller-owned planar ports.
    // The Plan pass selects its implementation after seeing the complete graph.
    // A manifest describes candidates, not a port contract. The Plan pass
    // inspects the selected Kernel attributes (or the unannotated fallback).
    if (!args.direct_ffn_up_3d && !args.emitDeviceTasks &&
        args.mxm_execution_policy != ftlpu::compiler::target::MxmExecutionPolicy::Is &&
        effectiveCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro)
        planningOptions.io = PlanIo::Resident;
    else
        planningOptions.io = PlanIo::Scheduled;
#endif
    bool expertManifest = false;
    if (!args.triton.manifest.empty()) {
        module->walk([&](ftlpu::compiler::kernel::MoeOp op) {
            select_moe_template(op, args, target.abi_fingerprint());
            expertManifest = true;
        });
    }
    if (args.emit_plan) {
        mlir::PassManager passes(&context);
        if (!expertManifest && !args.triton.manifest.empty())
            passes.addPass(ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_kernel_to_plan_pass(args.output.string(),planningOptions));
        return mlir::failed(passes.run(*module)) ? 1 : 0;
    }
    if (args.input_stage == InputStage::Kernel &&
        (hasCsa2 || module->walk([](mlir::Operation *op) {
            return llvm::isa<ftlpu::compiler::kernel::PackedFp4ProjectionOp,ftlpu::compiler::kernel::MoeOp>(op)
                ? mlir::WalkResult::interrupt() : mlir::WalkResult::advance();
        }).wasInterrupted())) {
        mlir::PassManager fixed(&context);
        if (args.input_plan.empty()) fixed.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_kernel_to_plan_pass({},planningOptions));
        fixed.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_plan_to_tensor_pass(args.input_plan.string(),args.weight_bank,planningOptions));
        if (mlir::failed(fixed.run(*module))) return 1;
        if (hasCsa2)
            return lower_csa2(*module, args, target.to_attribute(&context) == load_target({}).to_attribute(&context)) ? 0 : 1;
        using PackedFp4ProjectionOp=ftlpu::compiler::tensor::PackedFp4PageTaskOp;
        PackedFp4ProjectionOp packed;
        module->walk([&](PackedFp4ProjectionOp op) { packed=op; });
        if (packed) {
            mlir::Builder builder(&context);
            if (packed.getPhysicalPorts()!=ftlpu::compiler::tensor::packedPagePorts(builder))
                throw std::runtime_error("physical ports do not match the packed FP4 page ABI");
            auto fn=packed->getParentOfType<mlir::func::FuncOp>();
            const auto functions=module->getOps<mlir::func::FuncOp>();
            auto ret=llvm::dyn_cast<mlir::func::ReturnOp>(fn.front().getTerminator());
            if (std::distance(functions.begin(),functions.end())!=1 || !fn.getBody().hasOneBlock() ||
                fn.front().getOperations().size()!=2 || fn.getNumArguments()!=3 ||
                !ret || ret.getNumOperands()!=1 || ret.getOperand(0)!=packed.getResult() ||
                packed.getInput()!=fn.getArgument(0) || packed.getWeights()!=fn.getArgument(1) ||
                packed.getScales()!=fn.getArgument(2))
                throw std::runtime_error("packed FP4 currently requires a standalone projection page with ABI (x, w, scales)");
            if (target.to_attribute(&context)!=load_target({}).to_attribute(&context) ||
                target.memory().bytes_per_word!=32 || packed.getInput().getType().getDimSize(0)!=1 ||
                packed.getWeights().getType().getDimSize(0)!=32 ||
                args.weight_bank>=0 || args.direct_ffn_up_3d ||
                args.mxm_execution_policy==ftlpu::compiler::target::MxmExecutionPolicy::Is)
                throw std::runtime_error("packed FP4 page requires the configured LPU32 WS target and M1/N32");
            std::ostringstream body;
            ftlpu::compiler::target::emitPackedFp4Page(body,packed.getInput().getType().getDimSize(1)/32,
                true,true,packed.getResult().getType().getElementType().isBF16());
            auto lowered=mlir::parseSourceString<mlir::ModuleOp>(body.str(),&context);
            if (!lowered) throw std::runtime_error("invalid packed FP4 page Command IR");
            for (auto attr:(*module)->getAttrs())
                if (!(*lowered)->hasAttr(attr.getName()))
                    (*lowered)->setAttr(attr.getName(),attr.getValue());
            module=std::move(lowered);
            (*module)->setAttr("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
            (*module)->setAttr("ftlpu.command_lowering",mlir::StringAttr::get(&context,"direct"));
            (*module)->setAttr("ftlpu.icu_compression",mlir::StringAttr::get(&context,"raw-macro"));
            args.input_stage=InputStage::Command;
        }
#if !FTLPU_HAS_NMX2_PROJECTION
        if (!args.target_config.empty() &&
            target.to_attribute(&context) != load_target({}).to_attribute(&context)) {
            bool hasMoe = false;
            module->walk([&](ftlpu::compiler::tensor::MoeTileTaskOp) { hasMoe = true; });
            if (hasMoe)
                throw std::runtime_error("MoE tile requires the configured LPU32 target");
        }
#endif
        if (lower_moe(*module, args)) return 0;
    }
    const bool canRetrySerialWeights=args.input_plan.empty() && !args.direct_ffn_up_3d
        && (args.input_stage==InputStage::Kernel)
        && effectiveCompression==ftlpu::compiler::target::IcuCompressionMode::RawMacro;
    mlir::OwningOpRef<mlir::ModuleOp> sourceModule;
    if(canRetrySerialWeights)
        sourceModule=mlir::cast<mlir::ModuleOp>((*module)->clone());
    ftlpu::software::runtime::OperatorMap runs;
    const auto lowerProgram=[&](mlir::ModuleOp loweringModule) {
        runs.clear();
    mlir::PassManager passes(&context);
    // Verify the operator-owned closed-form Schedule IR once before direct
    // command lowering and verify the resulting Command IR once afterward.
    passes.enableVerifier(false);
    if (args.pass_timing) passes.enableTiming();
    if (args.direct_ffn_up_3d) {
        // This is an intentionally isolated production path for one Up
        // projection. It consumes shape/placement/timeline directly and must
        // never pass through fine Schedule IR or ScheduleCompression.
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::
                create_lower_standalone_ffn_up_to_3d_command_pass());
    } else if (args.input_stage == InputStage::Kernel) {
        if (!args.triton.manifest.empty())
            passes.addPass(
                ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
        if (args.input_plan.empty())
            passes.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_kernel_to_plan_pass({},planningOptions));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_plan_to_tensor_pass(args.input_plan.string(),args.weight_bank,planningOptions));
        if (mlir::failed(passes.run(loweringModule)))
            throw std::runtime_error("Kernel planning or Tensor allocation failed");
        passes.clear();
#if FTLPU_HAS_NMX2_PROJECTION
        if (auto program = ftlpu::compiler::target::emit_bound_matmuls(
                loweringModule,args.emit_operator_map ? &runs : nullptr)) {
            if (!args.output.parent_path().empty())
                std::filesystem::create_directories(args.output.parent_path());
            return std::move(*program);
        }
#endif
        // NMX2 accepts INT8 weights with BF16 activations. The historical
        // integer dot product has no equivalent integer accumulator path.
        loweringModule.walk([](ftlpu::compiler::tensor::MatmulOp op) {
            const auto type = mlir::cast<mlir::RankedTensorType>(op.getLhs().getType());
            if (type.getElementType().isInteger(8))
                throw std::invalid_argument(
                    "NMX2 does not support INT8 activations with INT32 accumulation");
        });
        passes.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_schedule_bound_tensor_pass());
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_tensor_to_stream_pass());
    }
    if (!args.direct_ffn_up_3d
        && (args.input_stage == InputStage::Kernel
            || args.input_stage == InputStage::Stream))
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_stream_to_schedule_pass(
                args.ffn_schedule, args.attention_schedule,
                args.pass_timing,
                projectionRopeOverlapEnabled));
    if (!args.direct_ffn_up_3d && args.weight_bank >= 0
        && args.input_stage != InputStage::Command)
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_assign_weight_bank_pass(
                args.weight_bank));
    // Direct lowering consumes the loop domains emitted by each operator.
    // Schedule compression is a legacy compatibility path for pre-existing
    // Command IR and must not participate in hardware command generation.
    if (!args.direct_ffn_up_3d
        && args.input_stage != InputStage::VerifiedSchedule
        && args.input_stage != InputStage::Command)
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_verify_schedule_pass());
    if (args.emitDeviceTasks) {
        if (args.direct_ffn_up_3d || args.input_stage==InputStage::Command)
            throw std::invalid_argument("device-task emission requires a physical Schedule");
        if (mlir::failed(passes.run(loweringModule)))
            throw std::runtime_error("device-task Schedule lowering failed");
        writeDeviceTaskImages(loweringModule,args.output,args.verify_icu_issues,args.deviceTaskInputs);
        return ftlpu::software::runtime::BinaryProgram{};
    }
    if (!args.direct_ffn_up_3d
        && args.input_stage != InputStage::Command)
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_schedule_to_command_pass());
    if (args.pass_timing) llvm::errs() << "compile: running lowering and verification passes\n";
    if (mlir::failed(passes.run(loweringModule)))
        throw std::runtime_error("compiler lowering or schedule verification failed");
    if (args.pass_timing) llvm::errs() << "compile: verifying Command IR\n";
    if (mlir::failed(mlir::verify(loweringModule)))
        throw std::runtime_error("compiler Command IR verification failed");

    std::error_code error;
    std::filesystem::create_directories(args.output.parent_path(), error);
    if (args.pass_timing) llvm::errs() << "compile: encoding ICU image\n";
    if (args.pass_timing) loweringModule->setAttr("ftlpu.report_encoding_progress", mlir::UnitAttr::get(&context));
    return ftlpu::compiler::target::translate_command_module(loweringModule);
    };
    ftlpu::software::runtime::BinaryProgram program;
    std::size_t retryBaselineMaxCycle=0;
    int64_t selectedCompactQueryGroups=-1;
    try {
        program=lowerProgram(*module);
        if (args.emitDeviceTasks) return 0;
    } catch(const ftlpu::compiler::target::IcuImemCapacityError& capacity) {
        const auto inherited=sourceModule
            ? (*sourceModule)->getAttrOfType<mlir::BoolAttr>("ftlpu.mxm_compact_serial_kv")
            : mlir::BoolAttr{};
        if(!canRetrySerialWeights || !capacity.serial_weight_retry_eligible
            || (inherited && inherited.getValue())) throw;
        std::cerr << "compiler resource retry: " << capacity.what()
            << "\nretrying original high-level graph with serial K/V weight buffers; "
               "physical hardware and dynamic C2C synchronization are unchanged\n";
        retryBaselineMaxCycle=capacity.max_cycle;
        const auto queryLimitAttr=(*module)->getAttrOfType<mlir::IntegerAttr>(
            "ftlpu.mxm_compact_serial_query_group_limit");
        const int64_t queryLimit=queryLimitAttr ? std::max<int64_t>(0,queryLimitAttr.getInt()) : 0;
        for(int64_t queryGroups=0;queryGroups<=queryLimit;++queryGroups) {
            // Every candidate starts from the imported high-level graph.
            // Never alter or compress a previously lowered issue stream.
            module=mlir::cast<mlir::ModuleOp>((*sourceModule)->clone());
            (*module)->setAttr("ftlpu.mxm_compact_serial_kv",mlir::BoolAttr::get(&context,true));
            (*module)->setAttr("ftlpu.mxm_compact_serial_query_groups",
                mlir::IntegerAttr::get(mlir::IntegerType::get(&context,64),queryGroups));
            try {
                program=lowerProgram(*module);
                selectedCompactQueryGroups=queryGroups;
                break;
            } catch(const ftlpu::compiler::target::IcuImemCapacityError& next) {
                if(!next.serial_weight_retry_eligible || queryGroups==queryLimit) throw;
                std::cerr << "compiler resource retry: serial_kv query_groups=" << queryGroups
                    << " still exceeds MXM iMEM: " << next.what()
                    << "\nretrying with " << queryGroups+1 << " complete compact Query groups\n";
            }
        }
        std::cerr << "compiler resource retry accepted: strategy=serial_kv"
            << " compact_query_groups=" << selectedCompactQueryGroups
            << " original_max_cycle=" << capacity.max_cycle
            << " max_cycle=" << program.max_cycle
            << " extra_compute_schedule_cycles="
            << (static_cast<std::int64_t>(program.max_cycle)
                -static_cast<std::int64_t>(capacity.max_cycle)) << '\n';
    }
    if (args.verify_icu_issues) {
        std::stringstream encoded(std::ios::in | std::ios::out | std::ios::binary);
        ftlpu::software::runtime::write_binary_program(program,encoded);
        encoded.seekg(0);
        const auto baseline = ftlpu::software::runtime::read_binary_program(encoded);
        const auto verify = [](const auto& original, const auto& decoded) {
            namespace rt = ftlpu::software::runtime;
            // State page-out waits for runtime events. Check its complete raw
            // image before inspecting the statically timed compute stream.
            const bool state = !original.native_compute_images.empty()
                            && !original.address_relocations.empty();
            if (state) {
                const auto sameQueue = [](const auto& a, const auto& b) {
                    return a.kind == b.kind && a.index == b.index &&
                        std::equal(a.commands.begin(), a.commands.end(), b.commands.begin(), b.commands.end(),
                            [](const auto& x, const auto& y) { return x.words == y.words; });
                };
                const auto sameAddress = [](const auto& a, const auto& b) {
                    return a.binding_index == b.binding_index && a.binding_access == b.binding_access &&
                        a.queue_kind == b.queue_kind && a.queue_index == b.queue_index &&
                        a.command_index == b.command_index && a.write_port == b.write_port &&
                        a.transport_queue == b.transport_queue;
                };
                if (!std::equal(original.queues.begin(), original.queues.end(),
                                decoded.queues.begin(), decoded.queues.end(), sameQueue) ||
                    !std::equal(original.address_relocations.begin(), original.address_relocations.end(),
                                decoded.address_relocations.begin(), decoded.address_relocations.end(), sameAddress))
                    throw std::runtime_error("native state readback changed during binary round trip");
            }
            const auto inspect = [](const auto& program, const auto& baseline) {
                if (program.weight_page_uses.size() != baseline.weight_page_uses.size())
                    throw std::runtime_error("weight page count changed during binary round trip");
                for (std::size_t i = 0; i < program.weight_page_uses.size(); ++i) {
                    const auto& a = program.weight_page_uses[i];
                    const auto& b = baseline.weight_page_uses[i];
                    if (a.binding_index != b.binding_index || a.page_index != b.page_index || a.bank != b.bank)
                        throw std::runtime_error("weight page changed during binary round trip");
                }
                if (!std::equal(program.native_compute_images.begin(), program.native_compute_images.end(),
                                baseline.native_compute_images.begin(), baseline.native_compute_images.end(),
                                [](const auto& a, const auto& b) {
                                    return a.kind == b.kind && a.unit == b.unit && a.words == b.words;
                                }))
                    throw std::runtime_error("native compute image changed during binary round trip");
                const auto comparison =
                    ftlpu::software::runtime::compare_logical_issues(
                        program, baseline);
                if (!comparison.equivalent) {
                    std::string detail = comparison.first_mismatch
                        ? comparison.first_mismatch->reason : "unknown mismatch";
                    if (comparison.first_mismatch)
                        detail += " at cycle="
                            + std::to_string(
                                comparison.first_mismatch->cycle);
                    throw std::runtime_error(
                        "ICU compression changed the logical issue stream: "
                        + detail);
                }
                return ftlpu::software::runtime::inspect_logical_issues(program).functional_issues;
            };
            if (state) return inspect(rt::without_compiled_mem_read_sync(original),
                                      rt::without_compiled_mem_read_sync(decoded));
            return inspect(original, decoded);
        };
        if (program.native_blocks.size() != baseline.native_blocks.size())
            throw std::runtime_error("native block count changed during binary round trip");
        std::uint64_t issues = program.native_blocks.empty() ? verify(program, baseline) : 0;
        for (std::size_t i = 0; i < program.native_blocks.size(); ++i)
            issues += verify(program.native_blocks[i], baseline.native_blocks[i]);
        std::cout << "verified ICU logical issue equivalence: functional_issues=" << issues
                  << " max_cycle=" << program.max_cycle << '\n';
    }
    if (args.pass_timing) llvm::errs() << "compile: writing ICU image\n";
    if (connectedKernel) {
        auto f=*module->getOps<mlir::func::FuncOp>().begin();
        if (f->hasAttr("ftlpu.bound_resident_matmuls") || f->hasAttr("ftlpu.bound_nmx2_attention")) {
            // The native ABI packs these original arguments in CModel runtime.
            // Forward their file list, never materialize a second weight layout.
            auto files=f->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs");
            if (!files || files.size()!=f.getNumArguments())
                throw std::runtime_error("resident MatMul needs one input per argument");
            std::string listing;
            for (auto [i,item]:llvm::enumerate(files)) {
                auto type=mlir::cast<mlir::RankedTensorType>(f.getArgument(i).getType());
                auto path=std::filesystem::absolute(mlir::cast<mlir::StringAttr>(item).getValue().str());
                if (std::filesystem::file_size(path)!=
                    std::uint64_t(type.getNumElements())*(type.getElementTypeBitWidth()/8))
                    throw std::runtime_error("logical input byte count mismatch: "+path.string());
                listing+=path.string()+"\n";
            }
            std::ofstream inputs(args.output.parent_path()/"inputs.txt");
            inputs << listing;
            inputs.close();
            if (!inputs) throw std::runtime_error("cannot write resident MatMul input list");
        }
    }
    ftlpu::software::runtime::write_binary_program(program, args.output);
    write_operator_map(args, runs, program);
    auto resourcePlanPath=args.output;
    resourcePlanPath += ".resource_plan.json";
    std::ofstream resourcePlan(resourcePlanPath);
    if(!resourcePlan) throw std::runtime_error("cannot write compiler resource plan");
    const auto pagedWeights = std::count_if(program.bindings.begin(), program.bindings.end(),
        [](const auto& binding) { return binding.paged_weight; });
    resourcePlan << "{\n  \"strategy\": \""
        << (llvm::hasSingleElement(module->getOps<mlir::func::FuncOp>()) &&
            (*module->getOps<mlir::func::FuncOp>().begin())->hasAttr("ftlpu.bound_nmx2_attention")
            ? "native_attention" : selectedCompactQueryGroups>=0 ? "serial_kv" :
            !program.native_blocks.empty() ? (pagedWeights == 1 ? "native_paged_projection" : "native_paged_ffn") :
            program.native_compute_images.empty() ? "default" : "native_compute")
        << "\",\n  \"native_blocks\": " << program.native_blocks.size()
        << ",\n  \"compact_query_groups\": " << std::max<int64_t>(0,selectedCompactQueryGroups)
        << ",\n  \"physical_weight_buffers\": " << target.throughput().mxm_weight_buffers
        << ",\n  \"original_max_cycle\": "
        << (selectedCompactQueryGroups>=0 ? retryBaselineMaxCycle : program.max_cycle)
        << ",\n  \"max_cycle\": " << program.max_cycle
        << ",\n  \"extra_compute_schedule_cycles\": "
        << (selectedCompactQueryGroups>=0
            ? static_cast<std::int64_t>(program.max_cycle)-static_cast<std::int64_t>(retryBaselineMaxCycle) : 0)
        << "\n}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ftlpu-compile failed: " << error.what() << '\n';
    return 1;
}
