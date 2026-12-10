// BinaryProgram crosses this tool/library ABI boundary by value.
#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/icu_compression.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "ftlpu/compiler/Target/packed_fp4_page.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/compiler/Transforms/triton_kernels.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#ifdef FTLPU_HAS_CSA2
#include "ftlpu/software/runtime/csa2_program.hpp"
#endif
#include "ftlpu/software/runtime/issue_inspector.hpp"
#include "ftlpu/software/runtime/moe_tile_program.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace ftlpu::compiler::image {
void compileBundle(mlir::ModuleOp, const target::LPUTargetModel&, const std::filesystem::path&);
}

namespace {

enum class InputStage {
    StableHlo,
    Kernel,
    Stream,
    Schedule,
    VerifiedSchedule,
    Command,
};

struct Args {
    std::filesystem::path input;
    std::filesystem::path output;
    std::filesystem::path target_config;
    std::string sxm_architecture;
    InputStage input_stage{InputStage::StableHlo};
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
    bool pass_timing{false};
    ftlpu::compiler::target::IcuCompressionMode icu_compression{
        ftlpu::compiler::target::IcuCompressionMode::RawMacro};
    bool icu_compression_specified{false};
    bool verify_icu_issues{false};
    bool direct_ffn_up_3d{false};
    bool common_barrier{false};
    bool mini_image_bundle{false};
    ftlpu::compiler::TritonKernelOptions triton;
};

InputStage parse_input_stage(const std::string& value)
{
    if (value == "stablehlo") return InputStage::StableHlo;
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
                throw std::runtime_error("--triton-attention-projections expects q, k, v or qkv");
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
        else if (argument == "--pass-timing")
            args.pass_timing = true;
        else if (argument == "--mini-image-bundle")
            args.mini_image_bundle = true;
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
    if (args.input.empty() || args.output.empty())
        throw std::runtime_error(
            "usage: ftlpu-compile --input in.mlir --output program.ftlpu "
            "[--input-stage stablehlo|kernel|stream|schedule|verified-schedule|command] "
            "[--mini-image-bundle (StableHLO image graph to a directory of tiled ICU programs)] "
            "[--target-config target.json] [--weight-bank 0|1] "
            "[--sxm-architecture fifo] "
            "[--kv-cache-capacity tokens] "
            "[--mxm-execution auto|ws|is] "
            "[--icu-compression raw-macro] "
            "[--common-barrier (raw-macro synchronization)] "

            "[--verify-icu-issues] "
            "[--direct-ffn-up-3d (standalone, SRAM-preloaded)] "
            "[--ffn-schedule tail|fused] "
            "[--attention-schedule tail|fused] "
            "[--projection-rope-overlap on|off] "
            "[--triton-kernels manifest.json [--triton-block-n 64|128|256] "
            "[--triton-attention-projections q|k|v|qkv] "
            "[--triton-loop-order mnk [--triton-reuse-weights]] [--triton-tuning table.json]]");
    if (args.triton.reuse_weights && args.triton.loop_order.empty())
        throw std::runtime_error("--triton-reuse-weights requires --triton-loop-order");
    if (((args.triton.block_n || !args.triton.loop_order.empty() || !args.triton.tuning_table.empty())
            && args.triton.manifest.empty())
        || (!args.triton.manifest.empty() && (args.direct_ffn_up_3d
            || (args.input_stage != InputStage::StableHlo && args.input_stage != InputStage::Kernel))))
        throw std::runtime_error("Triton selection requires a manifest and a StableHLO or Kernel input");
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
    ftlpu::software::runtime::MoeTileConfig& config)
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
        if (profile->getString("context") != "lpu32/macro/bf16/h32/f32/rows2/softmax/sigmoid")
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
    using namespace ftlpu::compiler::kernel;
    IndexerScoreOp score;
    Top512IndicesOp top;
    unsigned score_count = 0, top_count = 0;
    module.walk([&](IndexerScoreOp op) { score = op; ++score_count; });
    module.walk([&](Top512IndicesOp op) { top = op; ++top_count; });
    if (!score_count && !top_count) return false;
#ifndef FTLPU_HAS_CSA2
    throw std::runtime_error("CSA2 requires a dual-hemisphere LPU32 target");
#else
    namespace csa2 = ftlpu::software::runtime::csa2;
    if (score_count > 1 || top_count > 1 || !configured_target ||
        args.weight_bank >= 0 || args.direct_ffn_up_3d ||
        args.verify_icu_issues || args.common_barrier ||
        args.sxm_architecture == "wide" || !args.triton.manifest.empty())
        throw std::runtime_error("CSA2 requires its configured LPU32 local-SXM target and placement");
    if (mlir::failed(mlir::verify(module)))
        throw std::runtime_error("invalid CSA2 Kernel IR");
    auto root = score ? score.getOperation() : top.getOperation();
    auto function = root->getParentOfType<mlir::func::FuncOp>();
    auto functions = module.getOps<mlir::func::FuncOp>();
    if (!function || !function.getBody().hasOneBlock() ||
        std::distance(functions.begin(), functions.end()) != 1)
        throw std::runtime_error("CSA2 lowering expects one standalone function");
    auto& body = function.getBody().front();
    auto result = llvm::dyn_cast<mlir::func::ReturnOp>(body.getTerminator());
    const auto output = top ? mlir::Value(top.getIndices()) : mlir::Value(score.getScores());
    if (&body.front() != root || !result || result.getNumOperands() != 1 ||
        result.getOperand(0) != output ||
        (top ? top->getNextNode() : score->getNextNode()) != result.getOperation() ||
        (score && top && (score->getNextNode() != top.getOperation() ||
                         top.getScores() != score.getScores())))
        throw std::runtime_error("CSA2 expects a standalone kernel or the connected Indexer-to-Top512 result");
    const auto operands = root->getOperands();
    if (operands.size() != body.getNumArguments() ||
        !std::equal(operands.begin(), operands.end(), body.args_begin()))
        throw std::runtime_error("CSA2 input order is query, keys, head weights or standalone scores");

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
        plan.indexer = csa2::lower_indexer({plan.candidates,
            static_cast<csa2::U>(heads), static_cast<csa2::U>(dimension)});
    }
    if (top) plan.top512 = csa2::lower_top512(plan.candidates, 64);
    if (args.output.has_parent_path())
        std::filesystem::create_directories(args.output.parent_path());
    csa2::write_csa2_plan(plan, args.output);
    return true;
#endif
}

// MoE owns a dynamic device workset. Static Tensor/Stream scheduling cannot
// expand its expert tasks without evaluating the router at compile time.
bool lower_moe(mlir::ModuleOp module, const Args& args)
{
    using ftlpu::compiler::kernel::MoeOp;
    MoeOp moe;
    unsigned count = 0;
    module.walk([&](MoeOp op) { moe = op; ++count; });
    if (!count) return false;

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

    if (moe.getScoreFunction() != "softmax" || moe.getGroupReduce() != "none" ||
        moe.getChoiceBias() || !moe.getNormalize() ||
        moe.getRoutedScale().convertToDouble() != 1.0 ||
        moe.getSharedExpert() != "sigmoid")
        throw std::runtime_error("MoE backend currently supports normalized softmax with a sigmoid-gated shared expert");
    if (args.weight_bank >= 0 || args.verify_icu_issues || args.direct_ffn_up_3d)
        throw std::runtime_error("MoE tile uses its own fixed packed-macro schedule and bank placement");

    const auto hidden = moe.getHidden().getType();
    const auto experts = moe.getRouter().getType().getDimSize(0);
    const auto k = moe.getKAttr().getInt();
    const auto sharedDown = llvm::cast<mlir::RankedTensorType>(
        moe.getRoutingParameters()[1].getType());
    constexpr auto width = ftlpu::software::runtime::kMoeTileWidth;
    if (!hidden.getElementType().isBF16() || hidden.getDimSize(1) != width ||
        moe.getDown().getType().getDimSize(2) != width ||
        sharedDown.getDimSize(1) != width || hidden.getDimSize(0) > width ||
        experts >= ftlpu::ExpertWeightTableDescriptor::max_segments /
                       ftlpu::software::runtime::kMoeTileSegments)
        throw std::runtime_error("MoE tile requires BF16 H=F=32, T<=32, and at most eleven routed experts plus one shared expert");

    ftlpu::software::runtime::MoeTileConfig config{
        static_cast<unsigned>(hidden.getDimSize(0)), static_cast<unsigned>(experts),
        static_cast<unsigned>(k), true, true, true};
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
            || !rows || rows->size() != 2 || (*rows)[0].getAsInteger() != 1 || (*rows)[1].getAsInteger() != 2
            || !bindings || bindings->size() != 4 || (*bindings)[0].getAsString() != "activation"
            || (*bindings)[1].getAsString() != "gate_weight" || (*bindings)[2].getAsString() != "up_weight"
            || (*bindings)[3].getAsString() != "swiglu" || !expert->getBoolean("gate_direct")
            || !expert->getBoolean("reuse_gate_weight") || args.triton.block_n || !args.triton.loop_order.empty())
            throw std::runtime_error("expected one verified BF16 Gate/Up expert template with Rows=1/2");
        if (args.triton.tuning_table.empty()) {
            config.gate_direct = *expert->getBoolean("gate_direct");
            config.gate_weight_reuse = *expert->getBoolean("reuse_gate_weight");
            const auto retime = expert->getBoolean("retime_gate_reuse");
            if (!retime && expert->get("retime_gate_reuse"))
                throw std::runtime_error("expected boolean retime_gate_reuse");
            config.retime_gate_reuse = retime.value_or(false);
        }
    }
    auto tile = ftlpu::software::runtime::build_moe_tile_program(config);
    if (!args.triton.tuning_table.empty()) {
        select_moe_profile(args.triton.tuning_table, tile.program.target_abi, config);
        if (config.gate_direct || config.gate_weight_reuse)
            tile = ftlpu::software::runtime::build_moe_tile_program(config);
    }
    if (!args.triton.manifest.empty()) {
        llvm::errs() << "Triton BF16 expert Rows=1/2 gate_direct=" << config.gate_direct
                     << " reuse_gate_weight=" << config.gate_weight_reuse;
        if (config.retime_gate_reuse)
            llvm::errs() << " retime_gate_reuse=1";
        llvm::errs() << '\n';
    }
    if (args.output.has_parent_path())
        std::filesystem::create_directories(args.output.parent_path());
    ftlpu::software::runtime::write_binary_program(tile.program, args.output);
    return true;
}

} // namespace

int main(int argc, char** argv)
try {
    llvm::InitLLVM initLLVM(argc, argv);
    Args args = parse_args(argc, argv);
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect,
        mlir::stablehlo::StablehloDialect,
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
    if (args.mini_image_bundle) {
        if (args.input_stage != InputStage::StableHlo ||
            ftlpu::hw::kHemispheres != 1 || ftlpu::hw::kMxmRows != 8)
            throw std::runtime_error("MINI image bundles require StableHLO and the configured hardware target");
        ftlpu::compiler::image::compileBundle(*module, target, args.output);
        return 0;
    }
    if (args.input_stage == InputStage::StableHlo)
        for (auto function : module->getOps<mlir::func::FuncOp>())
            ftlpu::compiler::recognize_csa2_kernels(function);
    if ((args.input_stage == InputStage::StableHlo || args.input_stage == InputStage::Kernel) &&
        lower_csa2(*module, args, args.target_config.empty() ||
            target.to_attribute(&context) == load_target({}).to_attribute(&context)))
        return 0;
    if (args.input_stage == InputStage::Kernel) {
        using ftlpu::compiler::kernel::PackedFp4ProjectionOp;
        PackedFp4ProjectionOp packed;
        module->walk([&](PackedFp4ProjectionOp op) { packed=op; });
        if (packed) {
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
            module=std::move(lowered);
            (*module)->setAttr("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
            (*module)->setAttr("ftlpu.command_lowering",mlir::StringAttr::get(&context,"direct"));
            args.input_stage=InputStage::Command;
        }
        if (!args.target_config.empty() &&
            target.to_attribute(&context) != load_target({}).to_attribute(&context)) {
            bool hasMoe = false;
            module->walk([&](ftlpu::compiler::kernel::MoeOp) { hasMoe = true; });
            if (hasMoe)
                throw std::runtime_error("MoE tile requires the configured LPU32 target");
        }
        if (lower_moe(*module, args)) return 0;
    }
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
        || args.input_stage == InputStage::StableHlo
        || args.input_stage == InputStage::Stream)
        (*module)->setAttr("ftlpu.target", target.to_attribute(&context));
    if (args.weight_bank >= target.memory().banks_per_slice)
        throw std::runtime_error(
            "weight bank is outside the target memory");
    if (args.kv_cache_capacity < 0)
        throw std::runtime_error(
            "KV cache capacity must be non-negative");
    if (args.kv_cache_capacity > 0)
        (*module)->setAttr("ftlpu.kv_cache_capacity",
            mlir::IntegerAttr::get(
                mlir::IntegerType::get(&context, 64),
                args.kv_cache_capacity));
    (*module)->setAttr("ftlpu.mxm_execution_policy",
        mlir::StringAttr::get(&context,
            ftlpu::compiler::target::mxm_execution_policy_name(
                args.mxm_execution_policy)));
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

    const bool canRetrySerialWeights=!args.direct_ffn_up_3d
        && (args.input_stage==InputStage::StableHlo || args.input_stage==InputStage::Kernel)
        && effectiveCompression==ftlpu::compiler::target::IcuCompressionMode::RawMacro;
    mlir::OwningOpRef<mlir::ModuleOp> sourceModule;
    if(canRetrySerialWeights)
        sourceModule=mlir::cast<mlir::ModuleOp>((*module)->clone());
    const auto lowerProgram=[&](mlir::ModuleOp loweringModule) {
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
    } else if (args.input_stage == InputStage::StableHlo || args.input_stage == InputStage::Kernel) {
        if (args.input_stage == InputStage::StableHlo)
            passes.addNestedPass<mlir::func::FuncOp>(
                ftlpu::compiler::create_lower_stablehlo_to_kernel_pass());
        if (!args.triton.manifest.empty())
            passes.addPass(
                ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_connected_kernel_graph_pass());
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_kernel_to_tensor_pass(
                args.weight_bank));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_tensor_to_stream_pass());
    }
    if (!args.direct_ffn_up_3d
        && (args.input_stage == InputStage::StableHlo || args.input_stage == InputStage::Kernel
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
        std::cout << "verified ICU logical issue equivalence: functional_issues="
                  << ftlpu::software::runtime::inspect_logical_issues(
                         program).functional_issues
                  << " max_cycle=" << program.max_cycle << '\n';
    }
    if (args.pass_timing) llvm::errs() << "compile: writing ICU image\n";
    ftlpu::software::runtime::write_binary_program(program, args.output);
    auto resourcePlanPath=args.output;
    resourcePlanPath += ".resource_plan.json";
    std::ofstream resourcePlan(resourcePlanPath);
    if(!resourcePlan) throw std::runtime_error("cannot write compiler resource plan");
    resourcePlan << "{\n  \"strategy\": \""
        << (selectedCompactQueryGroups>=0 ? "serial_kv" : "default")
        << "\",\n  \"compact_query_groups\": " << std::max<int64_t>(0,selectedCompactQueryGroups)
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
