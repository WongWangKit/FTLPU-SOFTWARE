#include "FfnEmitterUtils.hpp"
#include "SiluMultiplyChain.hpp"

#include "ftlpu/compiler/Dialect/Schedule/IR/schedule_dialect.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message)
{
    if (!condition) throw std::logic_error(message);
}

} // namespace

int main() try {
    using namespace ftlpu::compiler;
    mlir::MLIRContext context;
    context.getOrLoadDialect<mlir::func::FuncDialect>();
    context.getOrLoadDialect<schedule::ScheduleDialect>();

    mlir::IRRewriter rewriter(&context);
    auto module = mlir::ModuleOp::create(rewriter.getUnknownLoc());
    rewriter.setInsertionPointToStart(module.getBody());
    const auto tensor =
        mlir::RankedTensorType::get({32, 32}, rewriter.getF32Type());
    auto function = rewriter.create<mlir::func::FuncOp>(
        rewriter.getUnknownLoc(), "swish_emitter",
        rewriter.getFunctionType({tensor, tensor}, {tensor}));
    mlir::Block* entry = function.addEntryBlock();
    rewriter.setInsertionPointToStart(entry);

    target::LPUTargetModel target;
    auto [local, peer] = schedule::ffn_detail::emitFfnSwishAlu(
        rewriter, rewriter.getUnknownLoc(), tensor,
        entry->getArgument(0), entry->getArgument(1), target,
        FfnScheduleStrategy::Fused, 10, 0, 6);

    int instructions = 0;
    int expInstructions = 0;
    int reciprocalInstructions = 0;
    int castInstructions = 0;
    int64_t lastCycle = 0;
    function.walk([&](schedule::VxmOp op) {
        ++instructions;
        lastCycle = std::max(lastCycle, static_cast<int64_t>(op.getCycle()));
        if (op.getOpcode() == "exp") ++expInstructions;
        if (op.getOpcode() == "reciprocal") ++reciprocalInstructions;
        if (op.getOpcode() == "cast") ++castInstructions;
    });

    require(instructions == 8, "Swish emitter must issue one 8-stage VXM chain");
    require(expInstructions == 1, "Swish emitter must issue one exp");
    require(reciprocalInstructions == 1,
        "Swish emitter must issue one reciprocal");
    require(castInstructions == 0,
        "Swish BF16 conversion is a chain-tail cast target");
    require(lastCycle == 10, "Swish chain is issued in one cycle");
    require(local == peer,
        "one compact VXM packet represents both physical chain outputs");
    require(peer.getOutputHemisphere() == "east",
        "Swish output must keep its eastward physical propagation");
    require(peer.getQueue() == 7 && peer.getOutputStream() == 6,
        "Swish output must use the fixed 8-stage chain tail");

    static_cast<void>(schedule::ffn_detail::emitFfnSwishAlu(
        rewriter, rewriter.getUnknownLoc(), tensor,
        entry->getArgument(0), entry->getArgument(1), target,
        FfnScheduleStrategy::Tail, 20, 1, 6));
    schedule::VxmOp tailHead;
    const int64_t tailColumnBase = target.throughput().vxm_alus - 1;
    function.walk([&](schedule::VxmOp op) {
        if (op.getCycle() == 20 && op.getQueue() == tailColumnBase)
            tailHead = op;
    });
    require(tailHead != nullptr,
        "Tail Swish emitter must create its VXM chain head");
    const auto tailLhsSource =
        tailHead->getAttrOfType<mlir::StringAttr>("lhs_stream_source");
    const auto tailRhsSource =
        tailHead->getAttrOfType<mlir::StringAttr>("rhs_stream_source");
    require(tailLhsSource && tailLhsSource.getValue() == "west"
            && tailRhsSource && tailRhsSource.getValue() == "west",
        "Tail Swish streams must name their physical source hemisphere");
    schedule::VxmOp tailOutput;
    function.walk([&](schedule::VxmOp op) {
        if (op.getCycle() == 20 && op.getQueue() == 8)
            tailOutput = op;
    });
    require(tailOutput != nullptr && tailOutput.getOutputHemisphere() == "west",
        "west Swish chain must descend from C15 to C8 and continue westward");

    auto gate = entry->getArgument(0);
    auto up = entry->getArgument(1);
    auto compact = schedule::ffn_detail::emitRetainedSiluMultiply(
        rewriter, rewriter.getUnknownLoc(), target, tensor, gate, {}, 31, 5, 2,
        4, 6, "bf16", std::nullopt);
    require(compact.getQueue() == 7 && compact.getOutputHemisphere() == "west",
        "the native paired chain emits from its west output port");
    schedule::ffn_detail::emitReplayedSiluMultiply(
        rewriter, rewriter.getUnknownLoc(), target, tensor, gate, gate, up,
        50, 5, 1, 8, "bf16");
    int compactStages = 0, replayStages = 0;
    function.walk([&](schedule::VxmOp op) {
        if (op.getCycle() == 31) {
            ++compactStages;
            const auto stage = op.getQueue();
            require(op.getRepeatCount() == 5 && op.getRepeatInterval() == 2,
                "the native chain preserves every issue of its input domain");
            if (stage == 0)
                require(op.getLhsIndex() == 4 && op.getRhsIndex() == 6,
                    "the native chain accepts both inputs at its head");
            if (stage == 4 || stage == 5)
                require(op.getRhsKind() == (stage == 4 ? "original" : "auxiliary"),
                    "the native chain reuses its retained gate and up");
        }
        if (op.getCycle() == 50) {
            ++replayStages;
            const auto stage = tailColumnBase - op.getQueue();
            require(op.getRepeatCount() == 5 && op.getRepeatInterval() == 1,
                "each replay stage issues for five consecutive cycles");
            if (stage == 4 || stage == 5)
                require(op.getRhsKind() == "stream_bf16" &&
                        op.getRhsIndex() == (stage == 4 ? 12 : 10),
                    "replay must reread gate then up from their designated ports");
            require(op.getCastTarget() == (stage == 5 ? "bf16" : "fp32") &&
                    op.getOutputStream() == (stage == 5 ? 14 : -1),
                "only the replay chain tail rounds and publishes the result");
        }
    });
    require(compactStages == 8 && replayStages == 6,
        "the native and replay chains must preserve their physical lengths");

    auto placement = schedule::ffn_detail::schedule_placement(rewriter,
        {31}, 8192 + 3 * 128 + 64, 1, 1, "east",
        "fp16_mxm_activation_planar");
    require(schedule::ffn_detail::get_base_row(placement) == 8640,
        "FFN schedule placement must preserve the physical base row");
    std::cout << "ffn_swish_emitter_test passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "ffn_swish_emitter_test failed: " << error.what() << '\n';
    return 1;
}
