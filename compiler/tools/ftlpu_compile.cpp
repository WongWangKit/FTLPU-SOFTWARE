#include "ftlpu/compiler/Dialect/Plan/Analysis/panel_query_plan.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/projected_attention_program.hpp"
#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_tile_plan.hpp"
#include "ftlpu/mxm/program.hpp"
#include "ftlpu/compiler/Target/projection_ws_timing.hpp"
#include "ftlpu/compiler/Dialect/Schedule/Analysis/hold_page_traffic.hpp"
#include "ftlpu/software/runtime/row_stripe_io.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include "llvm/Support/FileSystem.h"
#include "RowStripeJson.hpp"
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
#include "ftlpu/compiler/Target/device_binary.hpp"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Target/native_projection.hpp"
#endif
#include "SchedulePipeline.hpp"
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
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include "ftlpu/compiler/Dialect/Plan/Analysis/row_image.hpp"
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
#include "LogicalRowInputs.inc"
#include "RowResults.inc"
#include <functional>
#include "AttentionTiles.inc"

enum class InputStage {
    Kernel,
    Stream,
    Schedule,
    Command,
};

struct Args {
    bool emitRowProgram=false;
    bool probeInputResidency=false; // Set only on a physical row trial.
    std::filesystem::path rowManifest, rowSession;
    int rowTrials=3;
    std::int64_t rowStorageBytes=0;
    int rowBandwidthMBps=0;
    bool rowAllowNetRegression=false;
    int rowIngressMBps=0, rowEgressMBps=0;
    bool emitDeviceTasks=false;
    bool emitAttentionTiles=false;
    row_files::Request row;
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
    bool common_barrier{false};
    bool emit_plan{false};
    bool require_resolved_handoffs{false};
    std::filesystem::path input_plan;
    std::filesystem::path resident_interface;
    bool split_affine_rows=false;
    ftlpu::compiler::TritonKernelOptions triton;
};

InputStage parse_input_stage(const std::string& value)
{
    if (value == "kernel") return InputStage::Kernel;
    if (value == "stream") return InputStage::Stream;
    if (value == "schedule") return InputStage::Schedule;
    if (value == "command") return InputStage::Command;
    throw std::runtime_error("unknown input stage: " + value);
}

Args parse_args(int argc, char** argv)
{
    Args args;
    bool rowOptions = false, explicitCount = false;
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
        else if (argument == "--resident-interface") args.resident_interface = next();
        else if (argument == "--split-affine-rows") args.split_affine_rows = true;
        else if (argument == "--require-resolved-handoffs") args.require_resolved_handoffs=true;
        else if (argument == "--emit-operator-map") args.emit_operator_map = true;
        else if (argument == "--emit-attention-tiles") args.emitAttentionTiles = true;
        else if (argument == "--input-row-program") {
            auto value=next();
            if(!args.rowManifest.empty() || value.empty())throw std::runtime_error("invalid --input-row-program");
            args.rowManifest=value;
        }
        else if (argument == "--row-session") {
            auto value=next();
            if(!args.rowSession.empty() || value.empty())throw std::runtime_error("invalid --row-session");
            args.rowSession=value;
        }
        else if (argument == "--row-output-starts") {
            auto value=next();
            if(args.row.selection() || value.empty() || value.back()==',')
                throw std::runtime_error("invalid --row-output-starts");
            llvm::StringRef rest(value);
            while(!rest.empty()) {
                auto [part,tail]=rest.split(',');
                std::int64_t row=0;
                if(part.empty() || part.find_first_not_of("0123456789")!=llvm::StringRef::npos ||
                   part.getAsInteger(10,row) || (args.row.selection() && row<=args.row.outputStarts.back()))
                    throw std::runtime_error("invalid --row-output-starts");
                args.row.outputStarts.push_back(row);
                rest=tail;
            }
        }
        else if (argument == "--assemble-rows") {
            if(args.row.assemble) throw std::runtime_error("duplicate --assemble-rows");
            args.row.assemble=true;
        }
        else if (argument == "--row-call") {
            std::int64_t index=0;
            auto value=next();
            if(args.row.call>=0 || value.empty() || value.find_first_not_of("0123456789")!=std::string::npos ||
               llvm::StringRef(value).getAsInteger(10,index) || index<0)
                throw std::runtime_error("invalid --row-call");
            args.row.call=index;
        }
        else if (argument == "--row-count") {
            auto value=next();
            if(explicitCount || value.empty() || value.find_first_not_of("0123456789")!=std::string::npos ||
               llvm::StringRef(value).getAsInteger(10,args.row.count) || args.row.count<1)
                throw std::runtime_error("invalid --row-count");
            explicitCount=true;
        }
        else if (argument == "--row-results") {
            auto value=next();
            if(!args.row.results.empty() || value.empty())
                throw std::runtime_error("invalid --row-results");
            args.row.results=value;
        }
        else if (argument == "--emit-plan") args.emit_plan = true;
        else if (argument == "--emit-row-program") args.emitRowProgram=true;
        else if (argument == "--row-allow-net-regression") {
            rowOptions = true;
            args.rowAllowNetRegression = true;
        }
        else if (argument == "--row-ingress-mbps" || argument == "--row-egress-mbps") {
            rowOptions = true;
            auto &rate = argument=="--row-ingress-mbps" ? args.rowIngressMBps : args.rowEgressMBps;
            auto value = next();
            if (llvm::StringRef(value).getAsInteger(10,rate) || rate<=0)
                throw std::runtime_error("expected positive end-to-end physical I/O MB/s");
        }
        else if (argument == "--row-bandwidth-mbps") {
            rowOptions = true;
            auto value=next();
            if (llvm::StringRef(value).getAsInteger(10,args.rowBandwidthMBps) || args.rowBandwidthMBps<=0)
                throw std::runtime_error("expected positive sustained DDR MB/s");
        }
        else if (argument == "--row-storage-bytes") {
            rowOptions=true;
            auto value=next();
            if (args.rowStorageBytes || llvm::StringRef(value).getAsInteger(10,args.rowStorageBytes) ||
                args.rowStorageBytes<=0)
                throw std::runtime_error("expected one positive row storage budget in bytes");
        }
        else if (argument == "--row-tile-trials") {
            rowOptions = true;
            auto value=next();
            if (llvm::StringRef(value).getAsInteger(10,args.rowTrials) ||
                args.rowTrials<1 || args.rowTrials>64)
                throw std::runtime_error("expected 1..64 row tile trials");
        }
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
            args.projection_paging = ftlpu::compiler::parseProjectionPaging(next());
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
            "[--input-stage kernel|stream|schedule|command] "
            "[--logical-inputs logical-tensor-files.txt (kernel input)] "
            "[--emit-attention-tiles [--row-call N --logical-inputs FILE [--row-results DIR]]] "
            "[--emit-plan (write symbolic Plan IR before physical allocation)] "
            "[--emit-device-tasks (output a manifest of images at planned drains)] "
            "[--emit-row-program [--row-tile-trials N] [--row-storage-bytes N] [--row-bandwidth-mbps MB/s] "
            "[--row-ingress-mbps MB/s] [--row-egress-mbps MB/s] [--row-allow-net-regression] "
            "(plan independent rows or a stateless projected attention region)] "
            "[--input-row-program FILE --row-session DIRLIST] [--input-row-program FILE --logical-inputs FILE [--row-call N [--row-count K] [--row-results DIR] | [--row-output-starts I,J] [--assemble-rows --row-results DIR]]] "
            "[--device-task-inputs inputs.txt (also build a model package with SRAM handoffs)] "
            "[--input-plan plan.mlir (bind an existing Plan to the Kernel input)] "
            "[--resident-interface edges.json (pin planar views with --input-plan)] "
            "[--split-affine-rows (allow quarter rows during --emit-plan)] "
            "[--split-affine-rows (plan independent quarter-row affine operands)] "
            "[--resident-interface edges.json (constrain physical planar inputs and outputs)] "
            "[--emit-operator-map] [--target-config target.json] [--weight-bank 0|1] "
            "[--sxm-architecture fifo] "
            "[--kv-cache-capacity tokens] "
            "[--decode-past-len tokens --decode-current-len 1] "
            "[--mxm-execution auto|ws|is] "
            "[--icu-compression raw-macro] "
            "[--common-barrier (raw-macro synchronization)] "

            "[--verify-icu-issues] "
            "[--ffn-schedule tail|fused] "
            "[--attention-schedule tail|fused] "
            "[--projection-rope-overlap on|off] [--projection-paging capacity|bandwidth-uniform|bandwidth-local|bandwidth] "
            "[--triton-kernels manifest.json [--triton-block-n 64|128|256] "
            "[--triton-attention-projections q|k|v|qkv|qkvo] "
            "[--triton-loop-order mnk [--triton-reuse-weights]] [--triton-tuning table.json]]");
    const bool acceptsPlan=args.input_stage==InputStage::Kernel;
    if ((!args.resident_interface.empty() && (args.input_plan.empty() || args.emit_plan)) ||
        (args.split_affine_rows && !args.emit_plan))
        throw std::runtime_error("resident interfaces require a supplied Plan; split affine rows is a Plan choice");
    if (!args.input_plan.empty() && (!acceptsPlan || args.emit_plan))
        throw std::runtime_error("--input-plan requires a Kernel input and executable output");
    if (args.require_resolved_handoffs && !acceptsPlan)
        throw std::runtime_error("--require-resolved-handoffs needs Kernel input");
    if (args.emit_plan && !acceptsPlan)
        throw std::runtime_error("--emit-plan requires a Kernel input");
    if (args.triton.reuse_weights && args.triton.loop_order.empty())
        throw std::runtime_error("--triton-reuse-weights requires --triton-loop-order");
    if (((args.triton.block_n || !args.triton.loop_order.empty() || !args.triton.tuning_table.empty())
            && args.triton.manifest.empty())
        || (!args.triton.manifest.empty() && args.input_stage != InputStage::Kernel))
        throw std::runtime_error("Triton selection requires a manifest and a Kernel input");
    if (!args.triton.tuning_table.empty() && (args.triton.block_n || !args.triton.loop_order.empty()))
        throw std::runtime_error("--triton-tuning selects its own configuration; omit explicit tile and loop options");
    if (!args.triton.attention_projections.empty()
        && (!args.triton.block_n || !args.triton.loop_order.empty()))
        throw std::runtime_error("--triton-attention-projections requires --triton-block-n and a one-dimensional tile");
    if (int(args.emitRowProgram)+int(args.emitAttentionTiles)+int(!args.rowManifest.empty())>1)
        throw std::runtime_error("choose one row output mode");
    if (explicitCount && (args.rowManifest.empty() || args.row.call<0 || args.row.assemble))
        throw std::runtime_error("--row-count needs --input-row-program and --row-call");
    if (args.row.selection() && (args.rowManifest.empty() || args.row.call>=0 ||
                                 (!args.row.assemble && !args.row.results.empty())))
        throw std::runtime_error("--row-output-starts requires a row program without --row-call");
    if (args.row.assemble && (args.rowManifest.empty() || args.row.results.empty() || args.row.call>=0))
        throw std::runtime_error("--assemble-rows needs a row manifest and results without --row-call");
    if (!args.rowSession.empty() && (args.rowManifest.empty() || args.row.call>=0 ||
        args.row.collect() || !args.logical_inputs.empty() || !args.row.results.empty()))
        throw std::runtime_error("--row-session requires bound calls of one --input-row-program");
    if (!args.rowManifest.empty() && args.logical_inputs.empty() && args.rowSession.empty())
        throw std::runtime_error("--input-row-program requires --logical-inputs");
    if (rowOptions && !args.emitRowProgram)
        throw std::runtime_error("row tile options require --emit-row-program");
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

static int compileOne(Args args, std::string *rejection = nullptr);
#include "ftlpu/compiler/Target/row_residency.hpp"
#include "RowTileProgram.inc"
#include "ProjectedRowProgram.inc"

int main(int argc, char** argv)
try {
    llvm::InitLLVM initLLVM(argc, argv);
    return compileOne(parse_args(argc,argv));
} catch (const std::exception &e) {
    llvm::errs() << e.what() << "\n";
    return 1;
}

static int compileOne(Args args, std::string *rejection)
try {
    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect,
        ftlpu::compiler::kernel::KernelDialect,
        ftlpu::compiler::plan::PlanDialect,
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
    if (args.row.call>=0 || !args.row.results.empty() || args.row.selection()) {
        if((!args.emitAttentionTiles && args.rowManifest.empty()) ||
           (!args.row.collect() && args.row.call<0) || args.logical_inputs.empty())
            throw std::runtime_error("row binding needs a row program, --row-call and --logical-inputs");
        args.row.manifest=args.logical_inputs;
        args.row.kernel=args.input;
        args.row.target=args.target_config;
    }
    if(args.emitAttentionTiles) {
        if(args.input_stage!=InputStage::Kernel || args.emit_plan || args.emitDeviceTasks ||
           !args.input_plan.empty() || (!args.logical_inputs.empty() && args.row.call<0) || args.emit_operator_map ||
           !args.projection_paging.empty() || args.target_config.empty() || args.verify_icu_issues ||
           args.kv_cache_capacity || args.decode_past_len || args.decode_current_len ||
           !args.triton.manifest.empty() || args.require_resolved_handoffs)
            throw std::runtime_error("logical attention tiles need a Kernel and target only");
        attention_tiles::partition(*module,load_target(args.target_config),args.output,args.row);
        return 0;
    }
    if(!args.rowManifest.empty() && (args.row.collect() || args.row.call>=0) &&
       !row_program::projected(*module)) {
        bind_logical_inputs(*module,args);
        return row_program::replayStripes(*module,args,load_target(args.target_config));
    }
    if(!args.rowManifest.empty() || (args.emitRowProgram && row_program::projected(*module)))
        return row_program::emitProjected(*module,args,load_target(args.target_config));
    if (!args.logical_inputs.empty()) bind_logical_inputs(*module, args);
    if (!args.resident_interface.empty())
        (*module)->setAttr("ftlpu.resident_interface",mlir::StringAttr::get(&context,
            std::filesystem::absolute(args.resident_interface).string()));
    if(args.split_affine_rows)
        (*module)->setAttr("ftlpu.split_affine_rows",mlir::UnitAttr::get(&context));
    if (args.emitRowProgram && args.rowStorageBytes)
        throw std::runtime_error("row storage applies only to projected row graphs");
    if (args.emitRowProgram) return emitRowProgram(*module,args,load_target(args.target_config));
    auto funcs = module->getOps<mlir::func::FuncOp>();
    const bool connectedKernel = args.input_stage == InputStage::Kernel && !args.emit_plan &&
        llvm::hasSingleElement(funcs) && (*funcs.begin())->hasAttr("ftlpu.logical_inputs");
    const bool connectedStream=args.input_stage==InputStage::Stream &&
        llvm::hasSingleElement(funcs) && (*funcs.begin())->hasAttr("ftlpu.stream_graph");
    if (!args.input_plan.empty() || connectedKernel || connectedStream) {
        if (!llvm::hasSingleElement(funcs))
            throw std::runtime_error("--input-plan requires one Kernel function");
        const auto dir = std::filesystem::absolute(args.output).parent_path();
        std::filesystem::create_directories(dir);
        const auto outputs = connected_outputs(args, dir);
        protect_connected_input(args.input, outputs);
        if (!args.input_plan.empty()) protect_connected_input(args.input_plan, outputs);
        if (!args.resident_interface.empty()) protect_connected_input(args.resident_interface, outputs);
        if (auto bindings=(*funcs.begin())->getAttrOfType<mlir::ArrayAttr>("ftlpu.logical_inputs"))
        for (auto binding : bindings) {
            auto file = mlir::dyn_cast<mlir::StringAttr>(binding);
            if (!file) throw std::runtime_error("expected a logical input file name");
            protect_connected_input(file.getValue().str(), outputs);
        }
        (*funcs.begin())->setAttr("ftlpu.artifact_directory", mlir::StringAttr::get(&context,dir.string()));
    }
    if (args.probeInputResidency)
        (*module)->setAttr("ftlpu.row_probe_residency", mlir::UnitAttr::get(&context));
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
    // Default the backend policy only when the input Kernel has not set it.
    if (args.input_stage != InputStage::Kernel ||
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

    auto target = load_target(args.target_config);
    if(args.target_config.empty() && args.input_stage!=InputStage::Kernel && (*module)->hasAttr("ftlpu.target")){
        auto inherited=ftlpu::compiler::target::LPUTargetModel::from_operation(*module);
        if(mlir::failed(inherited))throw std::runtime_error("invalid serialized target");
        target=*inherited;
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
    const bool directLowering = args.input_stage != InputStage::Command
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

#if FTLPU_HAS_NMX2_PROJECTION
    // Only the public resident ABI has a single set of caller-owned planar ports.
    // The Plan pass selects its implementation after seeing the complete graph.
    // A manifest describes candidates, not a port contract. The Plan pass
    // inspects the selected Kernel attributes (or the unannotated fallback).
    if (!args.emitDeviceTasks &&
        args.mxm_execution_policy != ftlpu::compiler::target::MxmExecutionPolicy::Is &&
        effectiveCompression == ftlpu::compiler::target::IcuCompressionMode::RawMacro)
        planningOptions.io = PlanIo::Resident;
    else
        planningOptions.io = PlanIo::Scheduled;
#endif
    if (args.emit_plan) {
        mlir::PassManager passes(&context);
        if (!args.triton.manifest.empty())
            passes.addPass(ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_kernel_to_plan_pass(args.output.string(),planningOptions));
        return mlir::failed(passes.run(*module)) ? 1 : 0;
    }
    const bool canRetrySerialWeights=args.input_plan.empty()
        && (args.input_stage==InputStage::Kernel)
        && effectiveCompression==ftlpu::compiler::target::IcuCompressionMode::RawMacro;
    mlir::OwningOpRef<mlir::ModuleOp> sourceModule;
    if(canRetrySerialWeights)
        sourceModule=mlir::cast<mlir::ModuleOp>((*module)->clone());
    ftlpu::software::runtime::OperatorMap runs;
    bool containerWritten=false;
    const auto lowerProgram=[&](mlir::ModuleOp loweringModule) {
        runs.clear();
    mlir::PassManager passes(&context);
    // Verify the operator-owned closed-form Schedule IR once before direct
    // command lowering and verify the resulting Command IR once afterward.
    passes.enableVerifier(false);
    if (args.pass_timing) passes.enableTiming();
    if (args.input_stage == InputStage::Kernel) {
        if (!args.triton.manifest.empty())
            passes.addPass(
                ftlpu::compiler::create_select_triton_kernels_pass(args.triton));
        if (args.input_plan.empty())
            passes.addNestedPass<mlir::func::FuncOp>(ftlpu::compiler::create_kernel_to_plan_pass({},planningOptions));
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_plan_to_tensor_pass(args.input_plan.string(),args.weight_bank,planningOptions));
        if (mlir::failed(passes.run(loweringModule)))
            throw std::runtime_error("Kernel planning or Tensor allocation failed");
        loweringModule->removeAttr("ftlpu.resident_interface");
        passes.clear();
        // NMX2 accepts INT8 weights with BF16 activations. The historical
        // integer dot product has no equivalent integer accumulator path.
        loweringModule.walk([](ftlpu::compiler::tensor::MatmulOp op) {
            const auto type = mlir::cast<mlir::RankedTensorType>(op.getLhs().getType());
            if (type.getElementType().isInteger(8))
                throw std::invalid_argument(
                    "NMX2 does not support INT8 activations with INT32 accumulation");
        });
        passes.addNestedPass<mlir::func::FuncOp>(
            ftlpu::compiler::create_lower_tensor_to_stream_pass());
        if(mlir::failed(passes.run(loweringModule)))
            throw std::runtime_error("physical Stream routing failed");
        passes.clear();
    }
    if (args.input_stage == InputStage::Kernel
        || args.input_stage == InputStage::Stream)
        ftlpu::compiler::scheduleStream(passes, args.ffn_schedule, args.attention_schedule,
                                        args.pass_timing, projectionRopeOverlapEnabled);
    if (args.input_stage != InputStage::Command)
        ftlpu::compiler::finishSchedule(passes, args.weight_bank, false, !args.emitDeviceTasks);
    if (args.emitDeviceTasks) {
        if (args.input_stage==InputStage::Command)
            throw std::invalid_argument("device-task emission requires a physical Schedule");
        if (mlir::failed(passes.run(loweringModule)))
            throw std::runtime_error("device-task Schedule lowering failed");
        writeDeviceTaskImages(loweringModule,args.output,args.verify_icu_issues,args.deviceTaskInputs);
        return ftlpu::software::runtime::BinaryProgram{};
    }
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
    for(auto f:loweringModule.getOps<mlir::func::FuncOp>())if(f->hasAttr("ftlpu.device_commands")){
        auto result=ftlpu::compiler::device::encode(loweringModule,args.emit_operator_map?&runs:nullptr,args.output,
            {args.weight_bank>=0,args.verify_icu_issues,args.common_barrier,!args.triton.manifest.empty(),
             args.mxm_execution_policy==ftlpu::compiler::target::MxmExecutionPolicy::Is});
        containerWritten=result.containerWritten;
        return std::move(result.program);
    }
    return ftlpu::compiler::target::translate_command_module(loweringModule);
    };
    ftlpu::software::runtime::BinaryProgram program;
    std::size_t retryBaselineMaxCycle=0;
    int64_t selectedCompactQueryGroups=-1;
    try {
        program=lowerProgram(*module);
        if (args.emitDeviceTasks || containerWritten) return 0;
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
    const bool residentAttention=llvm::hasSingleElement(module->getOps<mlir::func::FuncOp>()) &&
        (*module->getOps<mlir::func::FuncOp>().begin())->hasAttr("ftlpu.device_commands") &&
        (*module->getOps<mlir::func::FuncOp>().begin()).front().front().getAttr("implementation")==
            mlir::StringAttr::get(&context,"resident_attention");
    if (connectedKernel) {
        auto f=*module->getOps<mlir::func::FuncOp>().begin();
        if (f->hasAttr("ftlpu.bound_resident_matmuls") || residentAttention) {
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
            residentAttention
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
    if (rejection) *rejection = error.what();
    std::cerr << "ftlpu-compile failed: " << error.what() << '\n';
    return 1;
}
