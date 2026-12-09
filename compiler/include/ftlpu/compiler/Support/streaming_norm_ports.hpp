#pragma once

#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/STLExtras.h"

namespace ftlpu::compiler {

inline mlir::LogicalResult verifyStreamingL2Ports(mlir::Operation *op,
    mlir::RankedTensorType input, mlir::ArrayAttr inputs, mlir::ArrayAttr scratch,
    mlir::ArrayAttr results) {
    using namespace mlir;
    const int64_t width = input.getDimSize(1);
    if (input.getDimSize(0) != 32 || width % 32)
        return op->emitOpError("planar streaming requires a 32-row, 32-column-aligned tile");
    auto words = op->getAttrOfType<ArrayAttr>("native_partitioned_planar_words");
    if (words) {
        auto targetModel = target::LPUTargetModel::from_operation(op);
        if (failed(targetModel)) return failure();
        const auto &mem = targetModel->memory();
        if (int64_t(words.size()) != 2 * width)
            return op->emitOpError("partitioned normalization requires a source word for each row and feature block on each side");
        for (auto [index, attribute] : llvm::enumerate(words)) {
            auto word = llvm::dyn_cast<DictionaryAttr>(attribute);
            auto p = word ? word.getAs<DictionaryAttr>("placement") : DictionaryAttr{};
            auto ids = p ? p.getAs<ArrayAttr>("slices") : ArrayAttr{};
            auto side = p ? p.getAs<StringAttr>("hemisphere") : StringAttr{};
            auto bank = p ? p.getAs<IntegerAttr>("bank") : IntegerAttr{};
            auto address = word ? word.getAs<IntegerAttr>("address") : IntegerAttr{};
            if (!ids || ids.size() != 2 || ids[0] == ids[1] || !side ||
                side.getValue() != (int64_t(index) < width ? "east" : "west") ||
                !bank || bank.getInt() < 0 || bank.getInt() >= mem.banks_per_slice ||
                !address || address.getInt() < 0 || address.getInt() >= mem.words_per_bank)
                return op->emitOpError("invalid partitioned normalization source word ") << index;
            for (auto attribute : ids) {
                auto id = llvm::dyn_cast<IntegerAttr>(attribute);
                if (!id || id.getInt() < 0 || id.getInt() >= mem.slices_per_hemisphere ||
                    !targetModel->transport_latency(target::StreamEndpoint::Mem,
                        target::StreamEndpoint::SxmInput,target::StreamDirection::East,id.getInt()))
                    return op->emitOpError("partitioned normalization word cannot reach its local SXM");
            }
        }
    }
    int role = 0;
    for (auto allocations : {inputs, scratch, results}) {
        if (allocations.size() != 1) return op->emitOpError("planar streaming requires one allocation per role");
        auto item = llvm::dyn_cast<DictionaryAttr>(allocations[0]);
        auto p = item ? item.getAs<DictionaryAttr>("placement") : DictionaryAttr{};
        auto kind = p ? p.getAs<StringAttr>("kind") : StringAttr{};
        auto ids = p ? p.getAs<ArrayAttr>("slices") : ArrayAttr{};
        auto side = p ? p.getAs<StringAttr>("hemisphere") : StringAttr{};
        auto rows = p ? p.getAs<IntegerAttr>("instruction_count") : IntegerAttr{};
        const bool partition = role == 2 && words && kind && kind.getValue() == "token_partition_planar";
        if (!kind || (!partition && kind.getValue() != "fp16_pair_planar") ||
            !ids || ids.size() != 2 || !side || side.getValue() != "both" ||
            !rows || rows.getInt() < width + (role == 1 ? 1 : 0))
            return op->emitOpError("invalid planar normalization allocation for role ") << role;
        if (partition) {
            auto sides = p.getAs<ArrayAttr>("partition_row_sides");
            auto indices = p.getAs<ArrayAttr>("partition_row_indices");
            auto height = p.getAs<IntegerAttr>("partition_storage_rows");
            if (!sides || !indices || sides.size()!=32 || indices.size()!=32 ||
                !height || height.getInt()!=32)
                return op->emitOpError("partitioned normalization requires a physical row for every logical result row");
            for (auto [s, r] : llvm::zip(sides,indices)) {
                auto owner = llvm::dyn_cast<IntegerAttr>(s);
                auto row = llvm::dyn_cast<IntegerAttr>(r);
                if (!owner || owner.getInt()<0 || owner.getInt()>1 || !row ||
                    row.getInt()<0 || row.getInt()>=height.getInt())
                    return op->emitOpError("partitioned normalization result row is outside its hemisphere tile");
            }
        }
        ++role;
    }
    return success();
}
} // namespace ftlpu::compiler
