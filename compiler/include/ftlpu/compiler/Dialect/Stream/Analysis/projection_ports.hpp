#pragma once
#include "ftlpu/compiler/Target/lpu_target_model.hpp"
#include "mlir/IR/BuiltinAttributes.h"

namespace ftlpu::compiler::stream {
// Both activation hemispheres, accumulator drain and weight ingress.
// A page or concurrent sum must leave the VXM operand groups free.
inline mlir::DenseI64ArrayAttr projectionPorts(mlir::DictionaryAttr config,
    const target::LPUTargetModel &target) {
    auto enabled=[&](llvm::StringRef key) {
        auto flag=config.getAs<mlir::BoolAttr>(key);
        return flag && flag.getValue();
    };
    const bool page=enabled("activation_page_overlap");
    const bool separate=page || enabled("paired_sum_overlap");
    const bool vector=enabled("projection_conv_overlap") || enabled("projection_vector_overlap");
    const bool solve=enabled("projection_solve_overlap");
    const bool narrow=page && target.throughput().mxm_prefill_weight_streams <
        target.throughput().mxm_int8_load_streams_per_cycle;
    const int64_t result=separate || vector ? 10 : solve ? 8 : 0;
    const int64_t act=!separate && vector && enabled("projection_consumer_overlap") ? 20 : result;
    const int64_t weight=target.streams().streams_per_direction -
        ((narrow || vector || solve) ? 1 : target.throughput().mxm_int8_load_streams_per_cycle);
    return mlir::DenseI64ArrayAttr::get(config.getContext(),{act,act ? act : 2,result,weight});
}
} // namespace ftlpu::compiler::stream
