#include "ftlpu/compiler/Dialect/Stream/Transforms/physical_graph.hpp"
#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Dialect/Kernel/IR/kernel_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/kernel_regions.hpp"
#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"
#include "ftlpu/compiler/Dialect/Stream/IR/stream_dialect.hpp"
#include "ftlpu/compiler/Dialect/Tensor/IR/tensor_dialect.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Target/icu_compression.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#include "ftlpu/compiler/Transforms/logical_kernel_graph.hpp"
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/compiler/Transforms/triton_kernels.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/ToolOutputFile.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

struct Args {
    std::filesystem::path input;
    std::filesystem::path output;
    std::filesystem::path target_config;
    std::filesystem::path kernel_input;
    std::filesystem::path logical_input_list;
    bool require_resolved_handoffs=false;
    std::string sxm_architecture;
    std::string pipeline{"ftlpu-verify-kernel"};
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
    std::int64_t decode_past_len{0};
    std::int64_t decode_current_len{0};
    bool pass_timing{false};
    ftlpu::compiler::target::IcuCompressionMode icu_compression{
        ftlpu::compiler::target::IcuCompressionMode::RawMacro};
    bool icu_compression_specified{false};
    ftlpu::compiler::TritonKernelOptions triton;
};

Args parse_args(int argc, char** argv)
{
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + arg);
            return argv[i];
        };
        if (arg == "--input") args.input = next();
        else if (arg == "--kernel-input") args.kernel_input = next();
        else if (arg == "--logical-input-list") args.logical_input_list = next();
        else if (arg == "--require-resolved-handoffs") args.require_resolved_handoffs=true;
        else if (arg == "--output") args.output = next();
        else if (arg == "--target-config") args.target_config = next();
        else if (arg == "--sxm-architecture") {
            args.sxm_architecture = next();
            if (args.sxm_architecture != "fifo" && args.sxm_architecture != "wide")
                throw std::runtime_error("SXM architecture must be fifo");
        }
        else if (arg == "--triton-kernels") args.triton.manifest = next();
        else if (arg == "--triton-tuning") args.triton.tuning_table = next();
        else if (arg == "--triton-attention-projections") {
            args.triton.attention_projections = next();
            if (!ftlpu::compiler::is_triton_attention_projection_set(args.triton.attention_projections))
                throw std::runtime_error("--triton-attention-projections expects q, k, v, qkv or qkvo");
        }
        else if (arg == "--triton-loop-order") {
            args.triton.loop_order = next();
            if (!ftlpu::compiler::is_triton_loop_order(args.triton.loop_order))
                throw std::runtime_error("--triton-loop-order expects a permutation of mnk");
        }
        else if (arg == "--triton-reuse-weights") args.triton.reuse_weights = true;
        else if (arg == "--triton-block-n") {
            const auto value = next();
            if (value != "64" && value != "128" && value != "256")
                throw std::runtime_error("--triton-block-n expects 64, 128 or 256");
            args.triton.block_n = std::stoll(value);
        }
        else if (arg == "--pipeline") {
            args.pipeline = next();
            if (args.pipeline == "ftlpu-kernel-to-kernel")
                args.pipeline = "ftlpu-verify-kernel";
        }
        else if (arg == "--ffn-schedule") {
            args.explicit_ffn_schedule = true;
            const std::string strategy = next();
            if (strategy == "tail")
                args.ffn_schedule = ftlpu::compiler::FfnScheduleStrategy::Tail;
            else if (strategy == "fused")
                args.ffn_schedule = ftlpu::compiler::FfnScheduleStrategy::Fused;
            else
                throw std::runtime_error(
                    "unknown FFN schedule strategy: " + strategy);
        }
        else if (arg == "--attention-schedule") {
            const std::string strategy = next();
            if (strategy == "tail")
                args.attention_schedule =
                    ftlpu::compiler::AttentionScheduleStrategy::Tail;
            else if (strategy == "fused")
                args.attention_schedule =
                    ftlpu::compiler::AttentionScheduleStrategy::Fused;
            else
                throw std::runtime_error(
                    "unknown Attention schedule strategy: " + strategy);
        }
        else if (arg == "--projection-rope-overlap") {
            args.projection_rope_overlap_specified = true;
            const std::string value = next();
            if (value == "on")
                args.projection_rope_overlap_enabled = true;
            else if (value == "off")
                args.projection_rope_overlap_enabled = false;
            else
                throw std::runtime_error(
                    "unknown projection-RoPE overlap setting: " + value);
        }
        else if (arg == "--mxm-execution") {
            const std::string policy = next();
            auto parsed =
                ftlpu::compiler::target::parse_mxm_execution_policy(
                    policy);
            if (mlir::failed(parsed))
                throw std::runtime_error(
                    "unknown MXM execution policy: " + policy);
            args.mxm_execution_policy = *parsed;
        }
        else if (arg == "--weight-bank")
            args.weight_bank = std::stoll(next());
        else if (arg == "--kv-cache-capacity")
            args.kv_cache_capacity = std::stoll(next());
        else if (arg == "--decode-past-len")
            args.decode_past_len = std::stoll(next());
        else if (arg == "--decode-current-len")
            args.decode_current_len = std::stoll(next());
        else if (arg == "--pass-timing")
            args.pass_timing = true;
        else if (arg == "--icu-macro-schedule") {
            args.icu_compression =
                ftlpu::compiler::target::IcuCompressionMode::RawMacro;
            args.icu_compression_specified = true;
        }
        else if (arg == "--icu-compression") {
            const std::string value = next();
            const auto parsed = ftlpu::compiler::target::
                parse_icu_compression_mode(value);
            if (!parsed)
                throw std::runtime_error(
                    "unknown ICU compression mode: " + value);
            args.icu_compression = *parsed;
            args.icu_compression_specified = true;
        }

        else throw std::runtime_error("unknown argument: " + arg);
    }
    if (args.require_resolved_handoffs && args.pipeline!="ftlpu-verify-plan" &&
        args.pipeline!="ftlpu-plan-to-tensor" &&
        !args.pipeline.starts_with("ftlpu-kernel-to-"))
        throw std::runtime_error("--require-resolved-handoffs requires a Kernel-to-Plan, verify-Plan or Plan-to-Tensor pipeline");
    if (!args.kernel_input.empty() && args.pipeline != "ftlpu-verify-plan" && args.pipeline != "ftlpu-plan-to-tensor")
        throw std::runtime_error("--kernel-input requires --pipeline ftlpu-verify-plan or ftlpu-plan-to-tensor");
    if (args.input.empty() || args.output.empty()) {
        throw std::runtime_error("usage: ftlpu-opt --input in.mlir --output out.mlir "
                                 "[--pipeline ftlpu-verify-kernel|ftlpu-kernel-to-kernel|ftlpu-kernel-to-tensor|"
                                 "ftlpu-kernel-to-stream|ftlpu-kernel-to-schedule|"
                                 "ftlpu-stream-to-uncompressed-schedule|"
                                 "ftlpu-stream-to-compressed-schedule|"
                                 "ftlpu-stream-to-schedule|"
                                 "ftlpu-kernel-to-commands|ftlpu-schedule-to-commands|"
                                 "ftlpu-verified-schedule-to-commands|"
                                 "ftlpu-compress-schedule|ftlpu-verify-schedule|ftlpu-verify-plan|ftlpu-kernel-to-plan|ftlpu-plan-to-tensor|ftlpu-tensor-to-stream|ftlpu-verify-stream|ftlpu-tensor-to-schedule] "
                                 "[--kernel-input source.mlir] [--logical-input-list parameters.txt (Plan -> Tensor, one path per argument)] "
                                 "[--ffn-schedule tail|fused] "
                                 "[--attention-schedule tail|fused] "
                                 "[--projection-rope-overlap on|off] "
                                 "[--sxm-architecture fifo] "
                                 "[--mxm-execution auto|ws|is] "
                                 "[--icu-compression raw-macro] "

                                 "[--weight-bank 0|1] "
                                 "[--kv-cache-capacity tokens] "
                                 "[--target-config target.json] "
                                 "[--triton-kernels manifest.json [--triton-block-n 64|128|256] "
                                 "[--triton-attention-projections q|k|v|qkv] "
                                 "[--triton-loop-order mnk [--triton-reuse-weights]] [--triton-tuning table.json]]");
    }
    return args;
}

} // namespace

int main(int argc, char** argv)
try {
    llvm::InitLLVM initLLVM(argc, argv);
    auto args = parse_args(argc, argv);
    if (args.triton.reuse_weights && args.triton.loop_order.empty())
        throw std::runtime_error("--triton-reuse-weights requires --triton-loop-order");
    if (((args.triton.block_n || !args.triton.loop_order.empty() || !args.triton.tuning_table.empty())
            && args.triton.manifest.empty())
        || (!args.triton.manifest.empty() && !args.pipeline.starts_with("ftlpu-kernel-to-") && args.pipeline != "ftlpu-verify-kernel"))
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
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect,
        ftlpu::compiler::kernel::KernelDialect, ftlpu::compiler::plan::PlanDialect,
        ftlpu::compiler::tensor::TensorDialect>();
    registry.insert<ftlpu::compiler::stream::StreamDialect,
        ftlpu::compiler::schedule::ScheduleDialect,
        ftlpu::compiler::command::CommandDialect>();
    mlir::MLIRContext context(registry);
    context.disableMultithreading();
    context.getOrLoadDialect<ftlpu::compiler::kernel::KernelDialect>();
    context.getOrLoadDialect<ftlpu::compiler::plan::PlanDialect>();
    context.getOrLoadDialect<ftlpu::compiler::tensor::TensorDialect>();
    context.getOrLoadDialect<ftlpu::compiler::stream::StreamDialect>();
    context.getOrLoadDialect<ftlpu::compiler::schedule::ScheduleDialect>();
    context.getOrLoadDialect<ftlpu::compiler::command::CommandDialect>();

    const bool replayTensor=args.pipeline=="ftlpu-plan-to-tensor";
    if (replayTensor && args.kernel_input.empty())
        throw std::runtime_error("Plan replay requires --kernel-input FILE");
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(
        (replayTensor ? args.kernel_input : args.input).string(), &context);
    if (!module) return 1;
    if (!args.logical_input_list.empty()) {
        if (!replayTensor) throw std::runtime_error("--logical-input-list binds parameters during Plan -> Tensor");
        auto funcs=module->getOps<mlir::func::FuncOp>();
        if (!llvm::hasSingleElement(funcs)) throw std::runtime_error("logical input list requires one Kernel function");
        auto function=*funcs.begin();
        auto manifest=std::filesystem::absolute(args.logical_input_list);
        std::ifstream stream(manifest);
        if (!stream) throw std::runtime_error("cannot read logical input list: "+manifest.string());
        mlir::Builder builder(&context);
        llvm::SmallVector<mlir::Attribute> inputs;
        std::string line;
        while (std::getline(stream,line)) {
            if (!line.empty() && line.back()=='\r') line.pop_back();
            if (line.empty()) throw std::runtime_error("empty parameter path in logical input list");
            auto path=(manifest.parent_path()/std::filesystem::u8path(line)).lexically_normal();
            inputs.push_back(builder.getStringAttr(path.generic_string()));
        }
        if (stream.bad() || inputs.size()!=function.getNumArguments())
            throw std::runtime_error("logical input list must name one tensor per Kernel argument in argument order");
        function->setAttr("ftlpu.logical_inputs",builder.getArrayAttr(inputs));
        if (!function->hasAttr("ftlpu.artifact_directory"))
            function->setAttr("ftlpu.artifact_directory",builder.getStringAttr(
                std::filesystem::absolute(args.output).parent_path().generic_string()));
    }
    ftlpu::compiler::target::LPUTargetModel target;
    if (!args.target_config.empty()) {
        std::ifstream file(args.target_config, std::ios::binary);
        if (!file)
            throw std::runtime_error(
                "cannot read target configuration: "
                + args.target_config.string());
        std::ostringstream buffer;
        buffer << file.rdbuf();
        std::string target_error;
        auto parsed_target =
            ftlpu::compiler::target::LPUTargetModel::from_json(
                buffer.str(), target_error);
        if (mlir::failed(parsed_target))
            throw std::runtime_error(
                "invalid target configuration: " + target_error);
        target = *parsed_target;
    }
    if (args.pipeline == "ftlpu-verify-plan") {
        if (mlir::failed(ftlpu::compiler::plan::verifySymbolicPlan(*module)))
            throw std::runtime_error("expected a verified symbolic graph plan");
        if (mlir::failed(ftlpu::compiler::plan::verifyResolvedHandoffs(*module)))
            return 1;
        if (!args.kernel_input.empty()) {
            auto kernel = mlir::parseSourceFile<mlir::ModuleOp>(args.kernel_input.string(), &context);
            if (!kernel) return 1;
            if (!(*kernel)->hasAttr("ftlpu.sxm_wide"))
                (*kernel)->setAttr("ftlpu.sxm_wide",mlir::BoolAttr::get(&context,true));
            if (!args.target_config.empty())
                (*kernel)->setAttr("ftlpu.target",target.to_attribute(&context));
            if (mlir::failed(ftlpu::compiler::plan::verifyPlanSource(*module,*kernel))) return 1;
        }
        std::error_code error;
        llvm::raw_fd_ostream output(args.output.string(),error);
        if (error) throw std::runtime_error(error.message());
        module->print(output);
        output << "\n";
        return 0;
    }
    // Default the backend policy only when the input Kernel has not set it.
    if ((!replayTensor && !args.pipeline.starts_with("ftlpu-kernel-to-")) ||
        !(*module)->hasAttr("ftlpu.sxm_wide"))
        (*module)->setAttr("ftlpu.sxm_wide", mlir::BoolAttr::get(&context, true));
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
    if (args.weight_bank >= target.memory().banks_per_slice)
        throw std::runtime_error(
            "weight bank is outside the target memory");
    if (args.kv_cache_capacity < 0)
        throw std::runtime_error(
            "KV cache capacity must be non-negative");
    if (args.decode_past_len < 0 || args.decode_current_len < 0)
        throw std::runtime_error("decode lengths must be non-negative");
    if ((args.decode_past_len == 0) != (args.decode_current_len == 0))
        throw std::runtime_error(
            "decode past/current lengths must be specified together");
    if (args.decode_current_len > 0 && args.kv_cache_capacity == 0)
        throw std::runtime_error(
            "decode requires a non-zero KV cache capacity");
    if(args.target_config.empty() && (*module)->hasAttr("ftlpu.target")){
        auto inherited=ftlpu::compiler::target::LPUTargetModel::from_operation(*module);
        if(mlir::failed(inherited))throw std::runtime_error("invalid serialized target");
        target=*inherited;
    }
    (*module)->setAttr("ftlpu.target", target.to_attribute(&context));
    if (args.kv_cache_capacity > 0)
        (*module)->setAttr("ftlpu.kv_cache_capacity",
            mlir::IntegerAttr::get(
                mlir::IntegerType::get(&context, 64),
                args.kv_cache_capacity));
    if (args.decode_current_len > 0) {
        (*module)->setAttr("ftlpu.decode_past_len",
            mlir::IntegerAttr::get(
                mlir::IntegerType::get(&context, 64),
                args.decode_past_len));
        (*module)->setAttr("ftlpu.decode_current_len",
            mlir::IntegerAttr::get(
                mlir::IntegerType::get(&context, 64),
                args.decode_current_len));
    }
    (*module)->setAttr("ftlpu.mxm_execution_policy",
        mlir::StringAttr::get(&context,
            ftlpu::compiler::target::mxm_execution_policy_name(
                args.mxm_execution_policy)));
    using PlanIo = ftlpu::compiler::PlanPassOptions::Io;
    ftlpu::compiler::PlanPassOptions planningOptions;
    if (args.explicit_ffn_schedule) planningOptions.ffn = args.ffn_schedule;
    (*module)->setAttr("ftlpu.ffn_schedule", mlir::StringAttr::get(&context,
        args.ffn_schedule == ftlpu::compiler::FfnScheduleStrategy::Fused ? "fused" : "tail"));
    const bool producesCommands =
        args.pipeline == "ftlpu-kernel-to-commands"
        || args.pipeline == "ftlpu-schedule-to-commands"
        || args.pipeline == "ftlpu-verified-schedule-to-commands";
    const bool producesDirectSchedule =
        args.pipeline == "ftlpu-kernel-to-schedule"
        || args.pipeline == "ftlpu-stream-to-uncompressed-schedule"
        || args.pipeline == "ftlpu-stream-to-schedule";
    auto requestedCompression = args.icu_compression;
    bool hasCompressionMode = args.icu_compression_specified;
    if (!args.icu_compression_specified)
        if (const auto attr = (*module)->getAttrOfType<mlir::StringAttr>("ftlpu.icu_compression")) {
            const auto parsed = ftlpu::compiler::target::parse_icu_compression_mode(attr.getValue().str());
            if (!parsed) throw std::runtime_error("invalid inherited ftlpu.icu_compression");
            requestedCompression = *parsed;
            hasCompressionMode = true;
        }
    (*module)->setAttr("ftlpu.icu_compression",mlir::StringAttr::get(&context,"raw-macro"));
    if (producesCommands || producesDirectSchedule)
        (*module)->setAttr("ftlpu.command_lowering",
            mlir::StringAttr::get(&context, "direct"));
    // Keep the old attribute during the command-IR compatibility window.
    (*module)->setAttr("ftlpu.icu_macro_schedule",
        mlir::BoolAttr::get(&context,
            requestedCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro
                || (!producesCommands && !producesDirectSchedule
                    && requestedCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro)));

    // An explicit raw image request selects the same resident ABI as ftlpu-compile.
    // Inspecting the legacy Stream/Schedule levels keeps their own port contract.
    if (args.mxm_execution_policy==ftlpu::compiler::target::MxmExecutionPolicy::Is)
        planningOptions.io = PlanIo::Scheduled;
    else if (args.icu_compression_specified &&
             requestedCompression==ftlpu::compiler::target::IcuCompressionMode::RawMacro &&
             (args.pipeline=="ftlpu-kernel-to-plan" || args.pipeline=="ftlpu-kernel-to-tensor" || args.pipeline=="ftlpu-kernel-to-stream" ||
              args.pipeline=="ftlpu-kernel-to-schedule" || args.pipeline=="ftlpu-kernel-to-commands" || replayTensor))
        planningOptions.io = PlanIo::Resident;
    if (args.pipeline=="ftlpu-kernel-to-plan" || args.pipeline=="ftlpu-tensor-to-schedule" || args.pipeline=="ftlpu-tensor-to-stream" || args.pipeline=="ftlpu-verify-stream" || replayTensor) {
        auto funcs=module->getOps<mlir::func::FuncOp>();
        if (!llvm::hasSingleElement(funcs) || (*funcs.begin()).isDeclaration())
            throw std::runtime_error("standalone Plan stages require one defined Kernel function");
        if (std::filesystem::exists(args.output) && (std::filesystem::equivalent(args.input,args.output) ||
            (replayTensor && std::filesystem::equivalent(args.kernel_input,args.output))))
            throw std::runtime_error("stage output would overwrite an input");
        mlir::PassManager pm(&context);
        if (args.pipeline=="ftlpu-kernel-to-plan") {
            if (!args.triton.manifest.empty())
                pm.addPass(ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
            pm.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_kernel_to_plan_pass(args.output.string(),planningOptions));
            return mlir::failed(pm.run(*module)) ? 1 : 0;
        }
        if ((*funcs.begin())->hasAttr("ftlpu.logical_inputs") || (*funcs.begin())->hasAttr("ftlpu.bound_tensor_graph")) {
            auto directory=std::filesystem::absolute(args.output).parent_path();
            auto current=(*funcs.begin())->getAttrOfType<mlir::StringAttr>("ftlpu.artifact_directory");
            if (!current || std::filesystem::absolute(current.getValue().str()).lexically_normal()!=directory.lexically_normal())
                (*funcs.begin())->setAttr("ftlpu.artifact_directory",mlir::StringAttr::get(&context,directory.string()));
        }
        if (args.pipeline=="ftlpu-verify-stream") {
            if (mlir::failed(ftlpu::compiler::verifyStreamGraph(*funcs.begin()))) return 1;
        } else if (replayTensor) pm.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_plan_to_tensor_pass(args.input.string(),args.weight_bank,planningOptions));
        else {
            auto function=*funcs.begin();
            if (function->hasAttr("ftlpu.bound_tensor_graph") || function->hasAttr("ftlpu.bound_native_tensor")) {
                pm.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_lower_tensor_to_stream_pass());
                if (args.pipeline=="ftlpu-tensor-to-schedule")
                    pm.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_lower_stream_to_schedule_pass(
                    args.ffn_schedule,args.attention_schedule,args.pass_timing,projectionRopeOverlapEnabled));
            } else throw std::runtime_error("scheduling requires a bound Tensor from Plan -> Tensor");
        }
        if (mlir::failed(pm.run(*module))) return 1;
        std::error_code ec; llvm::raw_fd_ostream stream(args.output.string(),ec);
        if (ec) throw std::runtime_error(ec.message());
    for(auto f:module->getOps<mlir::func::FuncOp>())
        if(f->hasAttr("ftlpu.stream_graph"))f->removeAttr("ftlpu.artifact_directory");
        module->print(stream); stream.close();
        if (stream.has_error()) throw std::runtime_error("could not write Tensor IR");
        return 0;
    }
    for(auto f:module->getOps<mlir::func::FuncOp>())if(f->hasAttr("ftlpu.stream_graph")){
        auto dir=std::filesystem::absolute(args.output).parent_path();
        f->setAttr("ftlpu.artifact_directory",mlir::StringAttr::get(&context,dir.string()));
    }
    mlir::PassManager pass_manager(&context);
    const bool deferVerificationUntilCompressed =
        args.pipeline == "ftlpu-stream-to-compressed-schedule";
    if (deferVerificationUntilCompressed)
        pass_manager.enableVerifier(false);
    if (args.pass_timing) pass_manager.enableTiming();
    if (args.pipeline != "ftlpu-verify-kernel"
        && args.pipeline != "ftlpu-kernel-to-tensor"
        && args.pipeline != "ftlpu-kernel-to-stream"
        && args.pipeline != "ftlpu-kernel-to-schedule"
        && args.pipeline != "ftlpu-stream-to-uncompressed-schedule"
        && args.pipeline != "ftlpu-stream-to-compressed-schedule"
        && args.pipeline != "ftlpu-stream-to-schedule"
        && args.pipeline != "ftlpu-kernel-to-commands"
        && args.pipeline != "ftlpu-schedule-to-commands"
        && args.pipeline != "ftlpu-verified-schedule-to-commands"
        && args.pipeline != "ftlpu-compress-schedule"
        && args.pipeline != "ftlpu-verify-schedule") {
        throw std::runtime_error("unknown MLIR pipeline: " + args.pipeline);
    }
    if (!args.triton.manifest.empty())
        pass_manager.addPass(
            ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
    if (args.pipeline == "ftlpu-kernel-to-tensor" || args.pipeline == "ftlpu-kernel-to-stream"
        || args.pipeline == "ftlpu-kernel-to-schedule" || args.pipeline == "ftlpu-kernel-to-commands") {
        pass_manager.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_kernel_to_plan_pass({},planningOptions));
        pass_manager.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_plan_to_tensor_pass({},args.weight_bank,planningOptions));
    }
    if (args.pipeline == "ftlpu-kernel-to-stream" || args.pipeline == "ftlpu-kernel-to-schedule"
        || args.pipeline == "ftlpu-kernel-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_lower_tensor_to_stream_pass());
    if (args.pipeline == "ftlpu-kernel-to-schedule"
        || args.pipeline == "ftlpu-stream-to-uncompressed-schedule"
        || args.pipeline == "ftlpu-stream-to-compressed-schedule"
        || args.pipeline == "ftlpu-stream-to-schedule"
        || args.pipeline == "ftlpu-kernel-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_stream_to_schedule_pass(
                args.ffn_schedule, args.attention_schedule,
                args.pass_timing,
                projectionRopeOverlapEnabled));
    if (args.weight_bank >= 0
        && (args.pipeline == "ftlpu-kernel-to-schedule"
            || args.pipeline == "ftlpu-kernel-to-commands"
            || args.pipeline == "ftlpu-stream-to-uncompressed-schedule"
            || args.pipeline == "ftlpu-stream-to-compressed-schedule"
            || args.pipeline == "ftlpu-stream-to-schedule"
            || args.pipeline == "ftlpu-schedule-to-commands"
            || args.pipeline == "ftlpu-verified-schedule-to-commands"))
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_assign_weight_bank_pass(
                args.weight_bank));
    if (!producesCommands && !producesDirectSchedule
        && (args.pipeline == "ftlpu-stream-to-compressed-schedule"
            || args.pipeline == "ftlpu-compress-schedule"))
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_compress_schedule_pass());
    if (args.pipeline == "ftlpu-kernel-to-schedule"
        || args.pipeline == "ftlpu-kernel-to-commands"
        || args.pipeline == "ftlpu-schedule-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_verify_schedule_pass());
    if (args.pipeline == "ftlpu-verify-schedule")
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_verify_schedule_pass());
    if (args.pipeline == "ftlpu-kernel-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_lower_schedule_to_command_pass());
    if (args.pipeline == "ftlpu-schedule-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_lower_schedule_to_command_pass());
    if (args.pipeline == "ftlpu-verified-schedule-to-commands")
        pass_manager.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_schedule_to_command_pass());
    if (mlir::failed(pass_manager.run(*module))) return 1;
    if (deferVerificationUntilCompressed
        && mlir::failed(mlir::verify(*module)))
        return 1;

    std::error_code error;
    std::filesystem::create_directories(args.output.parent_path(), error);
    std::string output_error;
    auto output = mlir::openOutputFile(args.output.string(), &output_error);
    if (!output) throw std::runtime_error(output_error);
    for(auto f:module->getOps<mlir::func::FuncOp>())
        if(f->hasAttr("ftlpu.stream_graph"))f->removeAttr("ftlpu.artifact_directory");
    module->print(output->os());
    output->os() << '\n';
    output->keep();
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "ftlpu-opt failed: " << ex.what() << '\n';
    return 1;
}
