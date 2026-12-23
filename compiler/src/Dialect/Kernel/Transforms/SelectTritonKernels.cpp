#include "ftlpu/compiler/Transforms/triton_kernels.hpp"

#include "ftlpu/compiler/Dialect/Kernel/Analysis/decoder_graph.hpp"
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "ftlpu/compiler/Target/mxm_execution_strategy.hpp"
#if FTLPU_HAS_NMX2_PROJECTION
#include "ftlpu/compiler/Target/native_projection.hpp"
#endif

#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Builders.h"

#include "ftlpu/compiler/Dialect/Plan/Analysis/moe_config.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>
#include <vector>

namespace ftlpu::compiler {
namespace {

// Bump when an implementation or its measurement context invalidates saved scores.
constexpr int64_t tuningScheduleRevision = 1;

struct Projection {
    int64_t m, n, k, blockN;
    float scale;
    std::optional<float> upScale;
    std::optional<int64_t> blockM;
    int64_t blockK;
};

struct Rope {
    int64_t heads;
    int64_t headGroup;
    bool pairPipeline;
    bool coefficientReuse;
    bool normalized = false;
};

struct TuningCandidate {
    int64_t blockM, blockN, blockK;
    std::string order;
    bool reuse;
    int64_t cycles, imageBytes, memReads, accumulatorRows;
    int64_t downBlockN = 0;
};

struct TuningProfile {
    std::string role;
    std::array<int64_t, 3> shape;
    int64_t outputN;
    std::string ffnSchedule;
    std::string attentionContext;
    int64_t baseline;
    std::vector<TuningCandidate> candidates;
    bool nmx2 = false;
};

struct RopeTuningProfile {
    std::array<int64_t, 5> shape;
    int64_t baseline;
    int64_t cycles;
};

struct TuningTable {
    uint64_t abi;
    std::string targetConfigDigest;
    std::vector<TuningProfile> profiles;
    std::vector<RopeTuningProfile> ropeProfiles;
};

struct AttentionProjectionSet {
    llvm::StringLiteral name;
    llvm::StringLiteral role;
    unsigned mask;
};

constexpr AttentionProjectionSet attentionProjectionSets[] = {
    {"q", "attention_q", 1}, {"k", "attention_k", 2},
    {"v", "attention_v", 4}, {"qkv", "attention_qkv", 7},
    {"qkvo", "attention_qkvo", 15},
};

std::optional<TuningTable> parseTuningTable(const llvm::json::Object& root)
{
    const auto abiText = root.getString("target_abi");
    const auto digest = root.getString("target_config_sha256");
    const auto* profiles = root.getArray("profiles");
    if (root.getString("format") != "ftlpu.triton-tuning.v1"
        || root.getInteger("schedule_revision") != tuningScheduleRevision || !abiText || !digest
        || digest->size() != 64 || !llvm::all_of(*digest, llvm::isHexDigit)
        || !profiles || profiles->empty()) return std::nullopt;
    TuningTable table{0, digest->lower(), {}, {}};
    if (abiText->getAsInteger(0, table.abi)) return std::nullopt;
    if (root.get("rope_profiles")) {
        const auto* rotary = root.getArray("rope_profiles");
        if (!rotary) return std::nullopt;
        for (const auto& item : *rotary) {
            const auto* profile = item.getAsObject();
            if (!profile) return std::nullopt;
            const auto* shape = profile->getArray("shape");
            const auto baseline = profile->getInteger("baseline_cycles");
            const auto cycles = profile->getInteger("cycles");
            if (!shape || shape->size() != 5 || !baseline || *baseline <= 0 || !cycles
                || *cycles <= 0 || *cycles >= *baseline
                || profile->getString("context") != "macro/fused/bank1/overlap/pair-staging")
                return std::nullopt;
            RopeTuningProfile entry{{}, *baseline, *cycles};
            for (size_t i = 0; i < entry.shape.size(); ++i) {
                const auto dimension = (*shape)[i].getAsInteger();
                if (!dimension || *dimension <= 0) return std::nullopt;
                entry.shape[i] = *dimension;
            }
            table.ropeProfiles.push_back(entry);
        }
    }
    for (const auto& entry : *profiles) {
        const auto* obj = entry.getAsObject();
        if (!obj) return std::nullopt;
        const auto role = obj->getString("role");
        const bool fused = role == "ffn_gate_up";
        const bool attention = llvm::any_of(attentionProjectionSets,
            [&](const auto& set) { return role == set.role; });
        const auto* shape = obj->getArray("shape_mnk");
        const auto baseline = obj->getInteger("baseline_cycles");
        const auto* candidates = obj->getArray("candidates");
        const auto outputN = obj->getInteger("output_n");
        const auto schedule = obj->getString("ffn_schedule");
        const auto attentionContext = obj->getString("attention_context");
        if ((!fused && !attention && role != "linear") || !shape || shape->size() != 3 || !baseline
            || *baseline <= 0 || !candidates || candidates->empty()
            || (attention && (!outputN || *outputN <= 0 || !attentionContext || attentionContext->empty()))
            || (fused && (!outputN || *outputN <= 0 || (schedule != "tail" && schedule != "fused"))))
            return std::nullopt;
        TuningProfile profile{role->str(), {}, outputN.value_or(0), schedule.value_or("").str(),
            attentionContext.value_or("").str(), *baseline, {}};
        if (obj->get("backend")) {
            if (*role != "linear" && !fused) return std::nullopt;
            if (obj->getString("backend") != "nmx2") return std::nullopt;
            profile.nmx2 = true;
        }
        for (size_t i = 0; i < profile.shape.size(); ++i) {
            const auto dimension = (*shape)[i].getAsInteger();
            if (!dimension || *dimension <= 0) return std::nullopt;
            profile.shape[i] = *dimension;
        }
        for (const auto& item : *candidates) {
            const auto* candidate = item.getAsObject();
            if (!candidate) return std::nullopt;
            const auto bm = candidate->getInteger("block_m");
            const auto bn = candidate->getInteger("block_n");
            const auto bk = candidate->getInteger("block_k");
            const auto order = candidate->getString("loop_order");
            const auto reuse = candidate->getBoolean("reuse_weights");
            const auto cycles = candidate->getInteger("cycles");
            const auto image = candidate->getInteger("image_bytes");
            const auto reads = candidate->getInteger("mem_reads");
            const auto rows = candidate->getInteger("accumulator_rows");
            if (!bn || (*bn != 64 && *bn != 128 && *bn != 256) || profile.shape[1] % *bn
                || !bk || !cycles || *cycles <= 0 || !image || *image <= 0
                || !reads || *reads < 0 || !rows || *rows < 0
                || (fused || attention || !bm ? (*bk != 32 || candidate->get("block_m")
                                || candidate->get("loop_order") || candidate->get("reuse_weights"))
                    : (!bm || (*bm != 32 && *bm != 64 && *bm != 128) || profile.shape[0] % *bm
                        || (*bk != 32 && *bk != 64 && *bk != 128) || !order
                        || !is_triton_loop_order(*order) || !reuse || (*reuse && order->back() != 'm')))
                || profile.shape[2] % *bk) return std::nullopt;
            const auto down = candidate->getInteger("down_block_n");
            if (candidate->get("down_block_n") && (!down || !fused || !profile.nmx2 ||
                (*down!=64 && *down!=128 && *down!=256) || profile.outputN % *down))
                return std::nullopt;
            profile.candidates.push_back({bm.value_or(0), *bn, *bk, order.value_or("").str(),
                reuse.value_or(false), *cycles, *image, *reads, *rows, down.value_or(0)});
        }
        if (llvm::any_of(table.profiles, [&](const TuningProfile& existing) {
            return existing.role == profile.role && existing.shape == profile.shape
                && existing.outputN == profile.outputN && existing.ffnSchedule == profile.ffnSchedule
                && existing.attentionContext == profile.attentionContext;
        })) return std::nullopt;
        table.profiles.push_back(std::move(profile));
    }
    return table;
}

auto measurementScore(const TuningCandidate& candidate)
{
    return std::tie(candidate.cycles, candidate.imageBytes, candidate.memReads,
        candidate.accumulatorRows, candidate.blockM, candidate.blockN, candidate.blockK,
        candidate.order, candidate.reuse);
}

// Smaller rank wins. On a cycle tie, prefer the smaller command image.
int measuredRank(const Projection &projection, llvm::StringRef role, uint64_t abi)
{
    constexpr uint64_t lpu32 = 0x6da0d63737d8ff23ULL;
    constexpr uint64_t defaultLayout = 0x13215b34687e20a8ULL;
    if (role == "linear") {
        const bool wide = projection.n == 256 && projection.k == 128
            && ((projection.m == 32 && (abi == lpu32 || abi == defaultLayout))
                || (projection.m == 1 && abi == lpu32));
        if (wide && projection.blockN == 256) return 1;
        if (wide && projection.blockN == 128) return 2;
        return abi == lpu32 && projection.m == 32 && projection.n == 128
            && projection.k == 64 && projection.blockN == 128 ? 1 : 0;
    }
    const bool measuredFfn = role == "ffn_gate_up" && abi == lpu32
        && ((projection.m == 32 && projection.n == 3584 && projection.k == 1024)
            || ((projection.m == 1 || projection.m == 32)
                && projection.n == 768 && projection.k == 2048));
    if (measuredFfn && projection.blockN == 256) return 1;
    if (measuredFfn && projection.m == 32 && projection.blockN == 128) return 2;
    return 0;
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
    const auto context = "lpu32/nmx2/bf16/h" + std::to_string(config.hidden_width)
        + "/f" + std::to_string(config.expert_width) + "/rows4/softmax/sigmoid";
    for (const auto& entry : *profiles) {
        const auto* profile = entry.getAsObject();
        if (!profile)
            throw std::runtime_error("invalid Triton MoE profile");
        if (profile->getString("context") != llvm::StringRef(context))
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

// Select before Kernel -> Plan so direct compilation and saved plans
// use the same RCU dispatch width, MEM domains and NMX2 task repeats.
void select_moe_template(ftlpu::compiler::kernel::MoeOp moe, const TritonKernelOptions& options,
                         std::uint64_t target_abi)
{
    auto config = ftlpu::compiler::plan::moeConfig(moe);
    const auto h = config.hidden_width, intermediate = config.expert_width;

    if (!options.manifest.empty()) {
        const auto json = read_triton_json(options.manifest, "Triton expert manifest");
        const auto* root = json.getAsObject();
        const auto* kernels = root ? root->getArray("kernels") : nullptr;
        const auto* expert = kernels && kernels->size() == 1 ? kernels->front().getAsObject() : nullptr;
        const auto* rows = expert ? expert->getArray("valid_rows") : nullptr;
        const auto* bindings = expert ? expert->getArray("bindings") : nullptr;
        if (!expert || root->getString("format") != "ftlpu.triton-kernels.v1"
            || expert->getString("kind") != "bf16_moe_gate_up_swiglu"
            || expert->getInteger("h") != h || expert->getInteger("f") != intermediate
            || !rows || (rows->size() != 2 && rows->size() != 4)
            || !bindings || bindings->size() != 4 || (*bindings)[0].getAsString() != "activation"
            || (*bindings)[1].getAsString() != "gate_weight" || (*bindings)[2].getAsString() != "up_weight"
            || (*bindings)[3].getAsString() != "swiglu" || !expert->getBoolean("gate_direct")
            || !expert->getBoolean("reuse_gate_weight") || options.block_n || !options.loop_order.empty())
            throw std::runtime_error("expected a BF16 Gate/Up expert matching H, F and verified row masks");
        for (auto [i,row] : llvm::enumerate(*rows))
            if (row.getAsInteger() != static_cast<int64_t>(i+1))
                throw std::runtime_error("Triton expert requires consecutive masks from one row");
        if (const auto* flag = expert->get("retime_gate_reuse"); flag && !flag->getAsBoolean())
            throw std::runtime_error("expected boolean retime_gate_reuse");
        if (options.tuning_table.empty()) {
            config.gate_direct = *expert->getBoolean("gate_direct");
            config.gate_weight_reuse = *expert->getBoolean("reuse_gate_weight");
            config.retime_gate_reuse = expert->getBoolean("retime_gate_reuse").value_or(false);
        } else {
            select_moe_profile(options.tuning_table, target_abi, config);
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

class SelectTritonKernels final : public mlir::PassWrapper<
    SelectTritonKernels, mlir::OperationPass<mlir::ModuleOp>> {
public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SelectTritonKernels)

    explicit SelectTritonKernels(TritonKernelOptions options)
        : options(std::move(options)) {}

    void runOnOperation() override
    {
        auto module = getOperation();
        kernel::MoeOp expert;
        module.walk([&](kernel::MoeOp op) { expert = op; });
        if (expert) {
            auto model = target::LPUTargetModel::from_operation(expert);
            if (mlir::failed(model)) return signalPassFailure();
            try {
                module.walk([&](kernel::MoeOp op) {
                    select_moe_template(op, options, model->abi_fingerprint());
                });
            } catch (const std::exception& e) {
                expert.emitError(e.what());
                return signalPassFailure();
            }
            return;
        }
        std::optional<TuningTable> table;
        bool measuredTarget = false;
        if (!options.tuning_table.empty()) {
            auto tuningFile = llvm::MemoryBuffer::getFile(options.tuning_table);
            if (!tuningFile) {
                module.emitError("cannot read Triton tuning table: ") << tuningFile.getError().message();
                return signalPassFailure();
            }
            auto json = llvm::json::parse((*tuningFile)->getBuffer());
            if (!json) {
                module.emitError("invalid Triton tuning table: ") << llvm::toString(json.takeError());
                return signalPassFailure();
            }
            if (const auto* obj = json->getAsObject()) table = parseTuningTable(*obj);
            if (!table) {
                module.emitError("invalid ftlpu.triton-tuning.v1 table");
                return signalPassFailure();
            }
            if (!options.target_config.empty()) {
                if (auto config = llvm::MemoryBuffer::getFile(options.target_config)) {
                    std::string normalized = (*config)->getBuffer().str();
                    normalized.erase(std::remove(normalized.begin(), normalized.end(), '\r'), normalized.end());
                    const auto digest = llvm::SHA256::hash(llvm::arrayRefFromStringRef(normalized));
                    measuredTarget = llvm::toHex(digest, true) == table->targetConfigDigest;
                }
            }
        }
        auto file = llvm::MemoryBuffer::getFile(options.manifest);
        if (!file) {
            module.emitError("cannot read Triton manifest: ") << file.getError().message();
            return signalPassFailure();
        }
        auto parsed = llvm::json::parse((*file)->getBuffer());
        if (!parsed) {
            module.emitError("invalid Triton manifest: ") << llvm::toString(parsed.takeError());
            return signalPassFailure();
        }
        auto *root = parsed->getAsObject();
        auto *entries = root ? root->getArray("kernels") : nullptr;
        if (!entries || entries->empty() || root->getString("format") != "ftlpu.triton-kernels.v1") {
            module.emitError("expected ftlpu.triton-kernels.v1 manifest");
            return signalPassFailure();
        }
        std::vector<Projection> projections;
        std::vector<Rope> rotary;
        for (const auto &entry : *entries) {
            const auto *obj = entry.getAsObject();
            const auto kind = obj ? obj->getString("kind") : std::nullopt;
            if (kind == "bf16_rope") {
                const auto heads = obj->getInteger("heads");
                const auto pairPipeline = obj->getBoolean("pair_pipeline");
                const auto coefficientReuse = obj->getBoolean("coefficient_reuse");
                const auto* bindings = obj->getArray("bindings");
                const bool normalized = obj->getString("precision") == "fp32_product";
                const auto expected = normalized
                    ? std::vector<llvm::StringRef>{"input", "cos", "sin", "output"}
                    : std::vector<llvm::StringRef>{"input", "bias", "cos", "sin", "output"};
                if (!heads || *heads <= 0 || *heads % 2 || obj->getInteger("head_group") != 2
                    || obj->getInteger("tokens") != 32 || obj->getInteger("head_dim") != 128
                    || obj->getInteger("position_offset") != 0
                    || (obj->get("pair_pipeline") && !pairPipeline)
                    || (obj->get("coefficient_reuse") && !coefficientReuse)
                    || obj->getString("pairing") != "split_half" || (!normalized && obj->getString("precision") != "bf16_product")
                    || (normalized && (pairPipeline.value_or(false) || coefficientReuse.value_or(false)))
                    || !bindings || bindings->size() != std::size(expected))
                    return malformed(module);
                for (std::size_t i = 0; i < std::size(expected); ++i)
                    if ((*bindings)[i].getAsString() != expected[i]) return malformed(module);
                if (llvm::any_of(rotary, [&](const Rope& item) { return item.heads == *heads; }))
                    return malformed(module);
                rotary.push_back({*heads, 2, pairPipeline.value_or(false),
                                  coefficientReuse.value_or(false), normalized});
                continue;
            }
            const bool fused = kind == "w8a16_gate_up_swiglu";
            if (!obj || (!fused && kind != "w8a16_linear")) return malformed(module);
            const auto m = obj->getInteger("m"), n = obj->getInteger("n");
            const auto k = obj->getInteger("k"), bn = obj->getInteger("block_n");
            const auto bk = obj->getInteger("block_k");
            const auto bm = obj->getInteger("block_m");
            const auto scale = obj->getNumber("scale");
            const auto upScale = obj->getNumber("up_scale");
            const auto *bindings = obj->getArray("bindings");
            const auto expected = fused
                ? std::vector<llvm::StringRef>{"activation", "gate_weight", "up_weight", "output"}
                : std::vector<llvm::StringRef>{"activation", "weight", "output"};
            if (!m || !n || !k || !bn || !bk || !scale || !bindings
                || (*bk != 32 && (!bm || (*bk != 64 && *bk != 128)))
                || *m <= 0 || *n <= 0 || *k <= 0 || *k % *bk
                || (*bn != 64 && *bn != 128 && *bn != 256) || *n % *bn
                || (obj->get("block_m") && !bm)
                || (bm && (fused || (*bm != 32 && *bm != 64 && *bm != 128) || *m % *bm))
                || !validScale(*scale) || (fused != upScale.has_value())
                || (upScale && !validScale(*upScale)) || bindings->size() != expected.size())
                return malformed(module);
            for (std::size_t i = 0; i < expected.size(); ++i)
                if ((*bindings)[i].getAsString() != expected[i]) return malformed(module);
            projections.push_back({*m, *n, *k, *bn, static_cast<float>(*scale),
                upScale ? std::optional<float>(static_cast<float>(*upScale)) : std::nullopt,
                bm, *bk});
        }
        bool anySelected = false;
        bool strictMismatch = false;
        bool ropeSelected = false;
        for (auto function : module.getOps<mlir::func::FuncOp>()) {
            if (function.isDeclaration()) continue;
            if (mlir::failed(selectInFunction(function, projections, rotary, table ? &*table : nullptr,
                    measuredTarget, anySelected, strictMismatch, ropeSelected)))
                return signalPassFailure();
        }
        if ((options.block_n || !options.loop_order.empty()) && (strictMismatch || !anySelected)) {
            module.emitError("explicit Triton selection needs a matching shape, scale, target, placement and accumulator capacity");
            return signalPassFailure();
        }
        if (!table && projections.empty() && !rotary.empty() && !ropeSelected) {
            module.emitError("Triton RoPE needs a matching full rotary BF16 Attention with matching precision and seq32 prefill");
            return signalPassFailure();
        }
    }

private:
    mlir::LogicalResult selectInFunction(mlir::func::FuncOp function,
        llvm::ArrayRef<Projection> projections, llvm::ArrayRef<Rope> rotary,
        const TuningTable* table, bool measuredTarget, bool &anySelected, bool &strictMismatch,
        bool &ropeSelected)
    {
        auto targetModel = target::LPUTargetModel::from_operation(function);
        if (mlir::failed(targetModel)) return mlir::failure();
        const auto &throughput = targetModel->throughput();
        const auto &memory = targetModel->memory();
        const auto module = function->getParentOfType<mlir::ModuleOp>();
        const auto ffnSchedule = module->getAttrOfType<mlir::StringAttr>("ftlpu.ffn_schedule");
        const auto compression = module->getAttrOfType<mlir::StringAttr>("ftlpu.icu_compression");
        const auto overlapRope = module->getAttrOfType<mlir::BoolAttr>("ftlpu.projection_rope_overlap");
        const bool macroEncoding = compression && (compression.getValue() == "macro"
            || compression.getValue() == "raw-macro");
        const bool measuredLayout = table && measuredTarget
            && table->abi == targetModel->abi_fingerprint()
            && !module->hasAttr("ftlpu.linear_weight_bank_reservation")
            && !module->hasAttr("ftlpu.vector_bf16_spill");
        const auto activationSlices = targetModel->attention_activation_slices();
        const auto weightSlices = targetModel->attention_output_weight_slices();
        const auto resultSlices = targetModel->attention_result_slices();
        const bool linearLayout = activationSlices.size() >= 2 && weightSlices.size() == 8
            && resultSlices.size() == 4;
        bool overlapLayout = false;
        if (linearLayout) {
            auto input = llvm::ArrayRef<int64_t>(activationSlices).take_front(2);
            auto output = llvm::ArrayRef<int64_t>(resultSlices).take_front(2);
            overlapLayout = llvm::none_of(weightSlices, [&](auto slice) {
                return llvm::is_contained(input, slice)
                    || (memory.banks_per_slice == 1 && llvm::is_contained(output, slice));
            }) && (memory.banks_per_slice > 1 || llvm::none_of(input, [&](auto slice) {
                return llvm::is_contained(output, slice);
            }));
        }
        function.walk([](kernel::MatmulOp op) {
            if (op->removeAttr("ftlpu.triton_kernel")) {
                op->removeAttr("ftlpu.output_tile_n");
                op->removeAttr("ftlpu.triton_overlap_weights");
                op->removeAttr("ftlpu.triton_linear_tiling");
                op->removeAttr("ftlpu.attention_v_tile_n");
                op->removeAttr("ftlpu.attention_projection_tile_n");
            }
        });
        auto graph = kernel::match_decoder_graph(function);
        function.walk([](kernel::RopeOp op) {
            op->removeAttr("ftlpu.triton_rope_head_group");
            op->removeAttr("ftlpu.triton_rope_pair_pipeline");
            op->removeAttr("ftlpu.triton_rope_coefficient_reuse");
        });
        bool residentAttention = false;
#if FTLPU_HAS_NMX2_PROJECTION
        residentAttention = !graph.attentions.empty() && target::has_resident_attention(function);
#endif
        if (!rotary.empty() && (residentAttention || !module->hasAttr("ftlpu.kv_cache_capacity"))
            && !module->hasAttr("ftlpu.decode_current_len") && !module->hasAttr("ftlpu.decode_past_len")
            && memory.hemispheres == 2 && throughput.mxms_per_hemisphere == 1
            && throughput.mxm_rows == 32 && throughput.mxm_columns == 32) {
            const auto match = [&](kernel::RopeOp op) -> const Rope* {
                const auto input = op.getInput().getType();
                const auto dim = op->getAttrOfType<mlir::IntegerAttr>("rotary_dim");
                if (input.getRank() != 3 || input.getDimSize(0) != 32 || !input.getElementType().isBF16()
                    || !op.getResult().getType().getElementType().isBF16() || op.getHeadDim() != 128
                    || (dim && dim.getInt() != 128))
                    return nullptr;
                const auto descriptor = llvm::find_if(rotary, [&](const Rope& item) {
                    return item.heads == op.getHeads() && item.normalized == residentAttention;
                });
                return descriptor == rotary.end() ? nullptr : &*descriptor;
            };
            const auto bind = [&](kernel::RopeOp op, llvm::StringRef role, const Rope& descriptor,
                                  bool pairPipeline, bool coefficientReuse) {
                mlir::Builder builder(function.getContext());
                op->setAttr("ftlpu.triton_rope_head_group", builder.getI64IntegerAttr(descriptor.headGroup));
                if (pairPipeline)
                    op->setAttr("ftlpu.triton_rope_pair_pipeline", builder.getUnitAttr());
                if (coefficientReuse)
                    op->setAttr("ftlpu.triton_rope_coefficient_reuse", builder.getUnitAttr());
                llvm::errs() << "Triton selected " << function.getSymName() << " rope_" << role
                    << " HEAD_GROUP=" << descriptor.headGroup
                    << " pair_pipeline=" << (pairPipeline ? "on" : "off")
                    << " coefficient_reuse=" << (coefficientReuse ? "on" : "off") << '\n';
                ropeSelected = true;
            };
            for (auto& attention : graph.attentions) {
                const auto* query = (residentAttention ? bool(attention.query_norm) : attention.query_bias && !attention.query_norm)
                    ? match(attention.query_rope) : nullptr;
                const auto* key = (residentAttention ? bool(attention.key_norm) : attention.key_bias && !attention.key_norm)
                    ? match(attention.key_rope) : nullptr;
                if (!table) {
                    if (query) bind(attention.query_rope, "query", *query, query->pairPipeline,
                                    query->coefficientReuse);
                    if (key) bind(attention.key_rope, "key", *key, key->pairPipeline,
                                  key->coefficientReuse);
                    continue;
                }
                const auto input = attention.query.getLhs();
                const auto policy = target::mxm_execution_policy_from_operation(attention.query);
                if (!query || !key || !measuredLayout || !macroEncoding || !overlapRope || !overlapRope.getValue()
                    || options.weight_bank != 1 || options.attention_schedule != "fused"
                    || !attention.value_bias || attention.output_gate
                    || !attention.softmax.getCausal()
                    || !attention.query.getRhs().getType().getElementType().isInteger(8)
                    || !attention.key.getRhs().getType().getElementType().isInteger(8)
                    || !attention.value.getRhs().getType().getElementType().isInteger(8)
                    || !attention.output.getRhs().getType().getElementType().isInteger(8)
                    || function->hasAttr("ftlpu.logical_inputs") || !function.getBody().hasOneBlock()
                    || !input.getDefiningOp<kernel::RmsNormOp>() || std::distance(
                        function.front().begin(), function.front().end()) != attention.operations.size() + 2
                    || !attention.output.getResult().hasOneUse()
                    || !llvm::isa<mlir::func::ReturnOp>(*attention.output.getResult().getUsers().begin())
                    || mlir::failed(policy) || *policy != target::MxmExecutionPolicy::Ws
                    || attention.output.getN() != attention.query.getK())
                    continue;
                const std::array<int64_t, 5> shape{static_cast<int64_t>(attention.query.getM()),
                    static_cast<int64_t>(attention.query.getK()), query->heads, key->heads,
                    static_cast<int64_t>(attention.query_rope.getHeadDim())};
                const auto profile = llvm::find_if(table->ropeProfiles, [&](const auto& entry) {
                    return entry.shape == shape;
                });
                if (profile == table->ropeProfiles.end()) continue;
                llvm::errs() << "Triton measured " << function.getSymName() << " rope_pair_pipeline"
                    << " cycles=" << profile->cycles << " baseline=" << profile->baseline << '\n';
                bind(attention.query_rope, "query", *query, true, false);
                bind(attention.key_rope, "key", *key, true, false);
            }
        }
        llvm::SmallPtrSet<mlir::Operation*, 16> consumed;
        for (auto &attention : graph.attentions)
            consumed.insert(attention.operations.begin(), attention.operations.end());
        for (auto &delta : graph.delta_nets)
            consumed.insert(delta.operations.begin(), delta.operations.end());
        const bool hasFused = llvm::any_of(projections, [](const Projection &p) {
            return p.upScale.has_value();
        });
        const bool hasLinear = llvm::any_of(projections, [](const Projection &p) {
            return !p.upScale.has_value();
        });
        const bool residentTiles = macroEncoding && throughput.mxm_rows == 32 &&
            throughput.mxm_columns == 32 && memory.hemispheres == 2 &&
            throughput.mxms_per_hemisphere == 1;
        const auto select = [&](kernel::MatmulOp op, kernel::MatmulOp up,
                                llvm::StringRef role, kernel::MatmulOp down = {}) {
            const auto outputN = down ? down.getNAttr().getInt() : 0;
            const auto lhs = op.getLhs().getType();
            const auto rhs = op.getRhs().getType();
            const auto result = op.getResult().getType();
            // The FFN graph retains FP32 SSA types between its
            // projections. The closed W8A16 FFN lowers these edges to BF16.
            const bool ffn = role == "ffn_gate_up" || role == "ffn_down";
            const auto isActivation = [&](mlir::Type type) {
                return type.isBF16() || (ffn && type.isF32());
            };
            if (!(role == "ffn_down" ? isActivation(lhs.getElementType()) : lhs.getElementType().isBF16())
                || !rhs.getElementType().isInteger(8)
                || !(up ? isActivation(result.getElementType()) : result.getElementType().isBF16())
                || (up && (!up.getRhs().getType().getElementType().isInteger(8)
                    || !isActivation(up.getResult().getType().getElementType())))) return;
            const auto policy = target::mxm_execution_policy_from_operation(op);
            const bool replicated = llvm::any_of(op.getResult().getUsers(),
                [](mlir::Operation *user) { return llvm::isa<kernel::SigmoidMultiplyOp>(user); });
            const bool isolated = llvm::isa<mlir::BlockArgument>(op.getLhs())
                && llvm::isa<mlir::BlockArgument>(op.getRhs())
                && op.getResult().hasOneUse()
                && llvm::isa<mlir::func::ReturnOp>(*op.getResult().getUsers().begin());
            const bool pipelineSupported = overlapLayout && isolated && !replicated
                && throughput.mxm_weight_buffers == 2
                && targetModel->supports_mxm_weight_activation_overlap()
                && targetModel->streams().streams_per_direction >= 8 + 2 * memory.hemispheres;
            const bool overlap = pipelineSupported && op.getM() <= 32;
            const bool legal = targetModel->supports_mxm_local_dequant()
                && throughput.mxm_rows == 32 && throughput.mxm_columns == 32
                && (op.getM() == 1 || op.getM() % 32 == 0)
                && mlir::succeeded(policy) && *policy != target::MxmExecutionPolicy::Is
                && (!up || (throughput.vxm_alus == 16 && memory.hemispheres == 2));
            const auto requested = options.block_n;
            const auto matchesShape = [&](const Projection &p) {
                return p.m == op.getM() && p.n == op.getN() && p.k == op.getK()
                    && p.upScale.has_value() == bool(up);
            };
            const auto suitable = [&](const Projection &p, llvm::StringRef order) {
                const bool tiled = !order.empty();
                return legal && (!requested || p.blockN == requested)
                    && matchesShape(p) && p.blockM.has_value() == tiled
                    && p.scale == op.getRhsScale().convertToFloat()
                    && (!up || *p.upScale == up.getRhsScale().convertToFloat())
                    && (tiled
                        ? (role == "linear" && pipelineSupported && memory.hemispheres == 2
                            && throughput.mxms_per_hemisphere == 1
                            && triton_linear_accumulator_rows(order, *p.blockM, p.blockN)
                                <= throughput.mxm_accumulator_blocks * 32)
                        : p.blockN / 64 <= throughput.mxm_accumulator_blocks * 32 / p.m)
                    && (role != "ffn_down" || residentTiles ||
                        p.blockN % (32 * memory.hemispheres
                            * std::max<int64_t>(2, throughput.mxms_per_hemisphere)) == 0)
                    && (role != "linear" || (linearLayout && isolated
                        && (residentTiles || p.blockN == 64 || p.m >= 32 || overlap)));
            };
            const Projection *selected = nullptr;
            const TuningCandidate *measured = nullptr;
            int64_t baseline = 0;
            int selectedRank = 0;
            bool compatible = false;
            if (table) {
                const bool logical = function->hasAttr("ftlpu.logical_inputs");
                const bool standaloneLinear = !logical && function.getBody().hasOneBlock()
                    && function.getNumArguments() == 2 && function.getNumResults() == 1
                    && std::distance(function.front().begin(), function.front().end()) == 2;
                // Raw MEM macros can accompany a native NMX2 image. Never
                // reuse a legacy schedule's measurements for that image.
                const bool native = macroEncoding && !logical;
                const bool measuredRole = options.weight_bank < 0 && ((role == "linear" && standaloneLinear)
                    || (role == "ffn_gate_up" && (logical || native) && outputN > 0));
                if (measuredLayout && (!macroEncoding || native) && measuredRole && mlir::succeeded(policy)
                    && (*policy == target::MxmExecutionPolicy::Ws
                        || *policy == target::MxmExecutionPolicy::Auto)) {
                    const std::array<int64_t, 3> shape{
                        static_cast<int64_t>(op.getM()), static_cast<int64_t>(op.getN()),
                        static_cast<int64_t>(op.getK())};
                    for (const auto& profile : table->profiles) {
                        if (profile.nmx2 != native || profile.role != role || profile.shape != shape
                            || profile.outputN != outputN || (up && (!ffnSchedule
                                || ffnSchedule.getValue() != profile.ffnSchedule))) continue;
                        compatible = true;
                        for (const auto& candidate : profile.candidates) {
                            if (native && candidate.blockM && (candidate.order != "mnk" || candidate.reuse))
                                continue;
                            if (candidate.cycles >= profile.baseline
                                || (measured && measurementScore(candidate) >= measurementScore(*measured))) continue;
                            // A whole-FFN measurement can include Down. Require
                            // its own verified TTIR and scale before accepting it.
                            if (candidate.downBlockN && (!down || !residentTiles ||
                                llvm::none_of(projections, [&](const Projection& p) {
                                    return !p.blockM && !p.upScale && p.blockN==candidate.downBlockN &&
                                        p.blockK==32 && p.m==down.getM() && p.n==down.getN() &&
                                        p.k==down.getK() && p.scale==down.getRhsScale().convertToFloat() &&
                                        p.blockN/64 <= throughput.mxm_accumulator_blocks*32/p.m;
                                }))) continue;
                            const auto projection = llvm::find_if(projections, [&](const Projection& p) {
                                return p.blockM.value_or(0) == candidate.blockM && p.blockN == candidate.blockN
                                    && p.blockK == candidate.blockK && suitable(p, candidate.order)
                                    && (role != "linear" || residentTiles || candidate.blockM || candidate.blockN == 64 || overlap);
                            });
                            if (projection == projections.end()) continue;
                            selected = &*projection;
                            measured = &candidate;
                            baseline = profile.baseline;
                        }
                    }
                }
            } else {
                const bool tiled = !options.loop_order.empty();
                for (const auto &p : projections) {
                    if (!suitable(p, options.loop_order)) continue;
                    compatible = true;
                    const auto rank = (requested || tiled) ? 1 : residentTiles ? 0 :
                        measuredRank(p, role, targetModel->abi_fingerprint());
                    if (!rank || (!requested && !tiled && role == "linear" && !overlap)) continue;
                    if (selected && std::tie(rank, p.blockM, p.blockN, p.blockK)
                            >= std::tie(selectedRank, selected->blockM, selected->blockN, selected->blockK)) continue;
                    selected = &p;
                    selectedRank = rank;
                }
            }
            if (!selected) {
                llvm::errs() << "Triton fallback " << function.getSymName() << " " << role
                    << " [" << op.getM() << "," << op.getN() << "," << op.getK()
                    << "]: " << (table ? (compatible ? "no faster measured candidate with matching TTIR"
                        : "tuning table has no matching execution profile")
                        : compatible ? "no measured speedup for this target and shape"
                        : "no verified TTIR matches the shape, scale, tile and placement") << '\n';
                if ((requested || !options.loop_order.empty()) && llvm::any_of(projections,
                    [&](const Projection& p) {
                        return matchesShape(p) && p.blockM.has_value() == !options.loop_order.empty();
                    })) strictMismatch = true;
                return;
            }
            mlir::Builder builder(function.getContext());
            const auto name = up ? "w8a16_gate_up_swiglu" : "w8a16_linear";
            op->setAttr("ftlpu.triton_kernel", builder.getStringAttr(name));
            if (measured)
                llvm::errs() << "Triton measured " << function.getSymName() << " " << role
                    << " cycles=" << measured->cycles << " baseline=" << baseline
                    << " image_bytes=" << measured->imageBytes << '\n';
            if (selected->blockM) {
                const auto& order = measured ? measured->order : options.loop_order;
                const bool reuse = measured ? measured->reuse : options.reuse_weights;
                op->setAttr("ftlpu.triton_linear_tiling", builder.getDictionaryAttr({
                    builder.getNamedAttr("block_m", builder.getI64IntegerAttr(*selected->blockM)),
                    builder.getNamedAttr("block_n", builder.getI64IntegerAttr(selected->blockN)),
                    builder.getNamedAttr("block_k", builder.getI64IntegerAttr(selected->blockK)),
                    builder.getNamedAttr("loop_order", builder.getStringAttr(order)),
                    builder.getNamedAttr("reuse_weights", builder.getBoolAttr(reuse)),
                }));
                llvm::errs() << "Triton selected " << function.getSymName()
                    << " Linear BLOCK_M=" << *selected->blockM << " BLOCK_N=" << selected->blockN
                    << " BLOCK_K=" << selected->blockK << " loop_order=" << order
                    << " reuse_weights=" << (reuse ? "on" : "off") << '\n';
                anySelected = true;
                return;
            }
            op->setAttr("ftlpu.output_tile_n", builder.getI64IntegerAttr(selected->blockN));
            if (up) {
                up->setAttr("ftlpu.triton_kernel", builder.getStringAttr(name));
                up->setAttr("ftlpu.output_tile_n", builder.getI64IntegerAttr(selected->blockN));
            }
            if (measured && measured->downBlockN) {
                down->setAttr("ftlpu.triton_kernel", builder.getStringAttr("w8a16_linear"));
                down->setAttr("ftlpu.output_tile_n", builder.getI64IntegerAttr(measured->downBlockN));
                llvm::errs() << "Triton selected " << function.getSymName()
                             << " ffn_down BLOCK_N=" << measured->downBlockN << " (joint FFN)\n";
            }
            if (role == "linear" && selected->blockN > 64 && overlap)
                op->setAttr("ftlpu.triton_overlap_weights", builder.getUnitAttr());
            llvm::errs() << "Triton selected " << function.getSymName() << " " << role
                << " template=" << name << " BLOCK_N=" << selected->blockN << " BLOCK_K=32\n";
            anySelected = true;
        };
        const bool cached=module->hasAttr("ftlpu.kv_cache_capacity") ||
            module->hasAttr("ftlpu.decode_current_len") || module->hasAttr("ftlpu.decode_past_len");
        const bool nativeCache=cached && !table && residentAttention;
        if (hasLinear && (table || options.block_n) && options.loop_order.empty()
            && (!overlapRope || !overlapRope.getValue()) && (!cached || nativeCache)
            && memory.hemispheres == 2 && throughput.mxms_per_hemisphere == 1
            && throughput.mxm_weight_buffers == 2 && throughput.mxm_accumulator_blocks >= 2) {
            for (auto& attention : graph.attentions) {
                kernel::MatmulOp qkv[] = {attention.query, attention.key, attention.value, attention.output};
                const bool nativePrefix = !table && residentAttention;
                const auto canUseTile = [&](unsigned mask, int64_t blockN) {
                    if ((mask & 8) && !nativePrefix) return false;
                    for (auto [i, op] : llvm::enumerate(qkv)) {
                        if ((mask & (1u << i)) == 0) continue;
                        const auto policy = target::mxm_execution_policy_from_operation(op);
                        if ((!nativePrefix && op.getM()!=32) ||
                            op.getN() % std::max<int64_t>(nativePrefix ? 64 : 128, blockN)
                            || !op.getLhs().getType().getElementType().isBF16()
                            || !op.getRhs().getType().getElementType().isInteger(8)
                            || !op.getResult().getType().getElementType().isBF16()
                            || mlir::failed(policy) || *policy == target::MxmExecutionPolicy::Is
                            || (table && *policy != target::MxmExecutionPolicy::Ws
                                && *policy != target::MxmExecutionPolicy::Auto)
                            || (memory.words_per_bank <= 1024 && (i != 2 || attention.value_bias))
                            || llvm::none_of(projections, [&](const Projection& p) {
                                return !p.upScale && !p.blockM && p.blockK == 32 && p.blockN == blockN
                                    && p.m == op.getM() && p.n == op.getN() && p.k == op.getK()
                                    && p.scale == op.getRhsScale().convertToFloat()
                                    && p.blockN / 64 <= throughput.mxm_accumulator_blocks;
                            })) return false;
                    }
                    return true;
                };
                if (!targetModel->supports_mxm_local_dequant() || throughput.mxm_rows != 32
                    || throughput.mxm_columns != 32) continue;
                const auto input = attention.value.getLhs();
                const auto norm = input.getDefiningOp<kernel::RmsNormOp>();
                const bool logical = function->hasAttr("ftlpu.logical_inputs");
                const bool standalone = function.getBody().hasOneBlock()
                    && std::distance(function.front().begin(), function.front().end()) ==
                        attention.operations.size() + 1 + static_cast<int64_t>(bool(norm))
                    && attention.output.getResult().hasOneUse()
                    && llvm::isa<mlir::func::ReturnOp>(*attention.output.getResult().getUsers().begin())
                    && (norm || llvm::isa<mlir::BlockArgument>(input))
                    && !attention.query_norm && !attention.output_gate;
                const int biasMask = bool(attention.query_bias) | (bool(attention.key_bias) << 1)
                    | (bool(attention.value_bias) << 2);
                const auto rotaryDim = attention.query_rope->getAttrOfType<mlir::IntegerAttr>("rotary_dim");
                const auto context = standalone ? llvm::formatv("q{0}/d{1}/r{2}/bias{3}/norm{4}/bank{5}/{6}/{7}/coalesced/{8}",
                    attention.query_rope.getHeads(), attention.query_rope.getHeadDim(),
                    rotaryDim ? rotaryDim.getInt() : attention.query_rope.getHeadDim(), biasMask, int(bool(norm)),
                    options.weight_bank, options.attention_schedule, logical ? "logical" : "kernel",
                    macroEncoding ? "macro" : "native").str()
                    : std::string{};
                const auto contextWithKv = standalone
                    ? (llvm::Twine(context) + "/kv" + llvm::Twine(attention.key_rope.getHeads())).str()
                    : std::string{};
                const AttentionProjectionSet* chosen = nullptr;
                const TuningCandidate* measured = nullptr;
                int64_t blockN = options.block_n;
                int64_t baseline = 0;
                bool compatible = false;
                if (table && measuredLayout && standalone) {
                    // Scores cover the whole Attention. Choose a single measured set;
                    // combining separate wins would assert an unmeasured schedule.
                    for (const auto& set : attentionProjectionSets) {
                        auto anchor = qkv[set.mask == 2 ? 1 : set.mask == 4 ? 2 : 0];
                        const std::array<int64_t, 3> shape{
                            static_cast<int64_t>(anchor.getM()), static_cast<int64_t>(anchor.getN()),
                            static_cast<int64_t>(anchor.getK())};
                        for (const auto& profile : table->profiles) {
                            if (profile.role != set.role || profile.shape != shape
                                || profile.outputN != attention.output.getN()
                                || profile.attentionContext != (set.mask == 4 ? context : contextWithKv))
                                continue;
                            compatible = true;
                            for (const auto& candidate : profile.candidates) {
                                if (candidate.cycles >= profile.baseline
                                    || (measured && measurementScore(candidate) >= measurementScore(*measured))
                                    || !canUseTile(set.mask, candidate.blockN))
                                    continue;
                                chosen = &set;
                                measured = &candidate;
                                baseline = profile.baseline;
                                blockN = candidate.blockN;
                            }
                        }
                    }
                } else if (!table) {
                    const llvm::StringRef requested = options.attention_projections.empty()
                        ? "v" : llvm::StringRef(options.attention_projections);
                    for (const auto& set : attentionProjectionSets) {
                        if (set.name != requested) continue;
                        if (canUseTile(set.mask, blockN)) chosen = &set;
                        else if (!options.attention_projections.empty()) strictMismatch = true;
                        break;
                    }
                }
                if (!chosen) {
                    if (table)
                        llvm::errs() << "Triton fallback " << function.getSymName()
                            << " attention projections: " << (compatible
                                ? "no faster measured candidate with matching TTIR"
                                : "tuning table has no matching execution profile") << '\n';
                    continue;
                }
                mlir::Builder builder(function.getContext());
                for (auto [i, op] : llvm::enumerate(qkv)) {
                    if ((chosen->mask & (1u << i)) == 0) continue;
                    op->setAttr("ftlpu.triton_kernel", builder.getStringAttr("w8a16_linear"));
                    op->setAttr("ftlpu.attention_projection_tile_n", builder.getI64IntegerAttr(blockN));
                }
                if (measured)
                    llvm::errs() << "Triton measured " << function.getSymName() << " " << chosen->role
                        << " cycles=" << measured->cycles << " baseline=" << baseline
                        << " image_bytes=" << measured->imageBytes << '\n';
                llvm::errs() << "Triton selected " << function.getSymName() << " " << chosen->role
                    << " BLOCK_N=" << blockN << " BLOCK_K=32 context="
                    << (chosen->mask == 4 ? context : contextWithKv) << '\n';
                anySelected = true;
            }
        }
        if (!options.attention_projections.empty() && options.attention_projections != "qkvo")
            return mlir::success();
        for (auto &ffn : graph.ffns) {
            consumed.insert(ffn.operations.begin(), ffn.operations.end());
            if (!ffn.gate.getLhs().getType().getElementType().isBF16()
                || !ffn.output.getResult().getType().getElementType().isBF16()
                || !ffn.gate.getRhs().getType().getElementType().isInteger(8)
                || !ffn.up.getRhs().getType().getElementType().isInteger(8)
                || !ffn.output.getRhs().getType().getElementType().isInteger(8)
                || !targetModel->supports_w8a16_ffn_shape(
                    ffn.gate.getM(), ffn.gate.getK(), ffn.gate.getN(), ffn.output.getN()))
                continue;
            const bool standalone = function.getBody().hasOneBlock()
                && function.getNumArguments() == 4 && function.getNumResults() == 1
                && std::distance(function.front().begin(), function.front().end()) == 6
                && llvm::isa<mlir::func::ReturnOp>(function.front().getTerminator())
                && ffn.output.getResult().hasOneUse()
                && *ffn.output.getResult().getUsers().begin() == function.front().getTerminator()
                && llvm::isa<mlir::BlockArgument>(ffn.gate.getLhs())
                && llvm::isa<mlir::BlockArgument>(ffn.gate.getRhs())
                && llvm::isa<mlir::BlockArgument>(ffn.up.getRhs())
                && llvm::isa<mlir::BlockArgument>(ffn.output.getRhs());
            if (hasFused) select(ffn.gate, ffn.up, "ffn_gate_up", standalone ? ffn.output : kernel::MatmulOp{});
            if (hasLinear && !table) select(ffn.output, {}, "ffn_down");
        }
        function.walk([&](kernel::MatmulOp op) {
            if (!consumed.contains(op)) select(op, {}, "linear");
        });
        return mlir::success();
    }

    static bool validScale(double value)
    {
        const auto rounded = static_cast<float>(value);
        return std::isfinite(rounded) && rounded > 0;
    }

    void malformed(mlir::ModuleOp module)
    {
        module.emitError("invalid kernel descriptor in Triton manifest");
        signalPassFailure();
    }

    TritonKernelOptions options;
};

} // namespace

std::unique_ptr<mlir::Pass> create_select_triton_kernels_pass(TritonKernelOptions options)
{
    return std::make_unique<SelectTritonKernels>(std::move(options));
}

} // namespace ftlpu::compiler
