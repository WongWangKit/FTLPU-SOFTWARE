#pragma once

#include "ftlpu/compiler/Dialect/Plan/IR/plan_dialect.hpp"
#include "llvm/ADT/STLExtras.h"
#include <limits>
#include <optional>

namespace ftlpu::compiler::plan {

// A BF16 RHS segment is issued in complete K tiles. The relative element
// runs are serialized on the handoff. The binder splits a run at the head
// boundary even if both halves happen to share a producer.
inline bool isMxmRhsRun(llvm::ArrayRef<int64_t> run, int64_t lanes) {
    if (lanes<=0 || lanes>std::numeric_limits<int64_t>::max()/lanes || run.size()!=4)
        return false;
    const auto tile=lanes*lanes;
    return run[0]>=0 && run[0]%tile==0 && run[1]>=0 && run[1]%lanes==0 &&
           run[2]>0 && run[2]%tile==0 && run[3]==1;
}

// Captured operands have completed their reads before the streamed chain
// starts. Only two uncaptured operands need distinct ICU queues at issue.
inline bool readsConcurrently(mlir::ArrayAttr captured, int64_t lhs, int64_t rhs) {
    if (lhs == rhs) return false;
    if (!captured) return true;
    return llvm::none_of(captured, [&](mlir::Attribute arg) {
        auto index = llvm::cast<mlir::IntegerAttr>(arg).getInt();
        return index == lhs || index == rhs;
    });
}

// A token-lane word gathers a channel from consecutive token rows. Check
// every logical element, including the last tile, before choosing a gather.
// The caller has already established a single row-major logical producer.
template<class ElementRefs>
bool isTokenLaneTranspose(llvm::ArrayRef<int64_t> source, llvm::ArrayRef<int64_t> input,
                          int64_t lanes, const ElementRefs &refs) {
    if (source.size()!=2 || input.size()!=2 || lanes<=1 || input[1]!=lanes ||
        input[0]<=0 || input[0]%lanes || source[0]<lanes ||
        source[1]<=0 || source[1]%lanes ||
        source[0]>std::numeric_limits<int64_t>::max()/source[1] || refs.empty())
        return false;
    const int64_t first=refs.front().index;
    if (first<0 || first%lanes || first/source[1]>source[0]-lanes ||
        input[0]>source[1]-first%source[1] ||
        refs.size()%lanes || refs.size()/lanes!=static_cast<size_t>(input[0]))
        return false;
    for (int64_t row=0;row<input[0];++row)
        for (int64_t lane=0;lane<lanes;++lane)
            if (refs[row*lanes+lane].index!=first+lane*source[1]+row) return false;
    return true;
}

// A native MXM source segment feeds one word across the whole M tile.
// All rows must advance within the same producer at the logical row pitch.
// No physical slice, bank or base row participates in this test.
template<class ElementRefs, class ProducerShape>
bool hasProjectionWordTiles(llvm::ArrayRef<int64_t> input, int64_t lanes,
                            const ElementRefs &refs, ProducerShape shapeOf) {
    if (lanes<=0 || input.size()!=2 || input[0]!=lanes || input[1]<=0 ||
        input[1]%lanes || input[1]>std::numeric_limits<int64_t>::max()/lanes ||
        refs.size()!=static_cast<size_t>(input[1]*lanes)) return false;
    for (int64_t col=0; col<input[1]; col+=lanes) {
        const auto first=refs[col];
        auto shape=shapeOf(first);
        if (shape.size()!=2 || shape[0]<lanes || shape[1]<=0 || shape[1]%lanes ||
            shape[0]>std::numeric_limits<int64_t>::max()/shape[1] ||
            first.index<0 || first.index%lanes || first.index/shape[1]>shape[0]-lanes)
            return false;
        for (int64_t row=0; row<lanes; ++row) {
            for (int64_t lane=0; lane<lanes; ++lane) {
                const auto ref=refs[row*input[1]+col+lane];
                if (ref.node!=first.node || ref.output!=first.output ||
                    ref.index!=first.index+row*shape[1]+lane) return false;
            }
        }
    }
    return true;
}

// The solve can consume a mirrored FP32 matrix directly. The split-FP32
// MXM contraction needs the planned head partition for its operand.
inline llvm::StringRef triangularMatrixRead(llvm::StringRef operation, llvm::StringRef producer,
                                            llvm::StringRef operand) {
    const bool solve = operation == "unit_lower_solve" || operation == "unit_lower_solve_blocked" ||
                       operation == "unit_lower_inverse";
    if (!solve && operation != "head_matmul") return {};
    if (producer == operand) return "read_serial_identity";
    if (solve && producer == "fp32_quad_planar") return "read_mirrored_solve_matrix";
    return {};
}

// Merge the storage requirements of every direct reader before placing a
// buffer. A gather that explicitly unpacks striped source words also fixes
// the source format; a generic copy places no constraint on the writer.
inline mlir::FailureOr<std::optional<llvm::StringRef>> fixedReaderLayout(PlanBufferOp buffer) {
    std::optional<llvm::StringRef> layout;
    for (mlir::Operation *user : buffer.getBuffer().getUsers()) {
        auto edge = llvm::dyn_cast<PlanHandoffOp>(user);
        if (!edge) continue;
        auto contract = edge.getPorts().getAs<mlir::StringAttr>("contract");
        if (!contract) continue;
        auto role = contract.getValue();
        llvm::StringRef required;
        if (edge.getKind() == "copy" && role == "gather_striped_lane_selection")
            required = "fp16_hemisphere_pair_planar";
        else if (edge.getKind() != "direct_read") continue;
        else if (role == "read_mirrored_solve_matrix" || role == "read_fp32_matrix" || role == "read_independent_fp32_matrix" || role == "read_gate_row" ||
            role == "read_packed_coefficient_row")
            required = "fp32_quad_planar";
        else if (role == "read_paired_projection_word" || role == "read_repeated_projection_row")
            required = "fp16_pair_planar";
        else if (role == "read_striped_conv_window")
            required = "fp16_hemisphere_pair_planar";
        else continue;
        if (layout && *layout != required) {
            edge.emitOpError("requires a different producer layout from another direct reader");
            return mlir::failure();
        }
        layout = required;
    }
    return layout;
}
} // namespace ftlpu::compiler::plan
