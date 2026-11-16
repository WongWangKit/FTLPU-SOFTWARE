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
#include "ftlpu/compiler/Transforms/passes.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/issue_inspector.hpp"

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

#include <filesystem>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sstream>
#include <stdexcept>
#include <string>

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
            if (args.sxm_architecture != "wide" && args.sxm_architecture != "local")
                throw std::runtime_error("SXM architecture must be wide or local");
        }
        else if (argument == "--weight-bank")
            args.weight_bank = std::stoll(next());
        else if (argument == "--kv-cache-capacity")
            args.kv_cache_capacity = std::stoll(next());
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
            "[--target-config target.json] [--weight-bank 0|1] "
            "[--sxm-architecture wide|local] "
            "[--kv-cache-capacity tokens] "
            "[--mxm-execution auto|ws|is] "
            "[--icu-compression raw-macro] "
            "[--common-barrier (raw-macro synchronization)] "

            "[--verify-icu-issues] "
            "[--direct-ffn-up-3d (standalone, SRAM-preloaded)] "
            "[--ffn-schedule tail|fused] "
            "[--attention-schedule tail|fused] "
            "[--projection-rope-overlap on|off]");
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

} // namespace

int main(int argc, char** argv)
try {
    llvm::InitLLVM initLLVM(argc, argv);
    const Args args = parse_args(argc, argv);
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
    if (!args.sxm_architecture.empty())
        (*module)->setAttr("ftlpu.sxm_wide",
            mlir::BoolAttr::get(&context, args.sxm_architecture == "wide"));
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
    if (!args.icu_compression_specified)
        if (const auto attr = (*module)->getAttrOfType<mlir::StringAttr>("ftlpu.icu_compression")) {
            const auto parsed = ftlpu::compiler::target::parse_icu_compression_mode(attr.getValue().str());
            if (!parsed) throw std::runtime_error("invalid inherited ftlpu.icu_compression");
            requestedCompression = *parsed;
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
