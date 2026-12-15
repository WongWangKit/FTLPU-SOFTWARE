#pragma once
#include "ftlpu/compiler/Target/packed_fp4_page.hpp"
#include "ftlpu/software/runtime/moe_tile_program.hpp"
#include "ftlpu/software/runtime/csa2_program.hpp"
#include "mlir/IR/Builders.h"

namespace ftlpu::compiler::tensor {
inline mlir::DictionaryAttr fixedPort(mlir::Builder &b,int64_t side,int64_t slice,int64_t bank,int64_t row) {
    return b.getDictionaryAttr({b.getNamedAttr("side",b.getI64IntegerAttr(side)),
        b.getNamedAttr("slice",b.getI64IntegerAttr(slice)),b.getNamedAttr("bank",b.getI64IntegerAttr(bank)),
        b.getNamedAttr("base_row",b.getI64IntegerAttr(row))});
}
inline mlir::DictionaryAttr packedPagePorts(mlir::Builder &b) {
    const target::PackedFp4Placement p;
    return b.getDictionaryAttr({
        b.getNamedAttr("input",fixedPort(b,0,p.input.firstSlice,p.input.bank,p.input.row)),
        b.getNamedAttr("weight",fixedPort(b,0,p.weightSlice,0,0)),
        b.getNamedAttr("scale",fixedPort(b,0,p.scaleSlice,0,0)),
        b.getNamedAttr("output",fixedPort(b,0,p.output.firstSlice,p.output.bank,p.output.row))});
}
inline mlir::DictionaryAttr expertTilePorts(mlir::Builder &b) {
    const software::runtime::MoeTilePorts p;
    const auto named=[&](llvm::StringRef name,const software::runtime::MoeTilePort &port) {
        return b.getNamedAttr(name,fixedPort(b,port.side,port.slice,port.bank,port.row));
    };
    return b.getDictionaryAttr({named("hidden",p.hidden),named("router_hidden",p.routerHidden),
        named("scores",p.scores),named("packed",p.packed),named("expert",p.expert),named("output",p.result)});
}
inline mlir::DictionaryAttr csa2Ports(mlir::Builder &b, bool indexer) {
    namespace c = software::runtime::csa2;
    auto planar = [&](unsigned group) {
        const auto first = c::layout::planes(group).front();
        return fixedPort(b, 1, first.slice, first.bank, first.base_row);
    };
    mlir::NamedAttrList ports;
    ports.set("scores", planar(c::radix::dense_score));
    if (indexer) {
        ports.set("query", fixedPort(b,1,c::mxm_query_slice,c::mxm_bank,c::mxm_input_row));
        ports.set("keys", fixedPort(b,1,0,c::mxm_bank,c::mxm_input_row));
        ports.set("head_weights", planar(c::weight_group));
        ports.set("dots", planar(c::dot_group));
    } else {
        ports.set("indices", planar(c::radix::output));
        ports.set("candidate_ids", planar(c::layout::dense_id));
    }
    return ports.getDictionary(b.getContext());
}
} // namespace ftlpu::compiler::tensor
