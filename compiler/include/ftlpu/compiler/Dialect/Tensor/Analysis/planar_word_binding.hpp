#pragma once

#include "mlir/IR/Builders.h"

namespace ftlpu::compiler::tensor {
// Bind an already selected planar word layout to a concrete MEM allocation.
inline mlir::DictionaryAttr bindPlanarWordPort(mlir::Builder &b,
    mlir::DictionaryAttr geometry, llvm::ArrayRef<int64_t> slices, int64_t bank, int64_t base) {
    mlir::NamedAttrList port(geometry);
    port.erase("word_planes");
    port.erase("words");
    port.set("slices",b.getI64ArrayAttr(slices));
    port.set("bank",b.getI64IntegerAttr(bank));
    port.set("base_row",b.getI64IntegerAttr(base));
    port.set("instruction_count",geometry.get("words"));
    port.set("address_stride",b.getI64IntegerAttr(1));
    return port.getDictionary(b.getContext());
}
} // namespace ftlpu::compiler::tensor
