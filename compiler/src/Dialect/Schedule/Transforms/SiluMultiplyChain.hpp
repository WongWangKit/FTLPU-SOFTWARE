#pragma once

#include "FfnEmitterUtils.hpp"
#include <array>

namespace ftlpu::compiler::schedule::ffn_detail {

// The first six stages compute gate * sigmoid(gate) * up. Retained-input
// wiring forwards the result for two more columns before the output port.
struct SiluStage {
    const char* opcode;
    const char* rhs;
    float immediate = 0.f;
};
inline constexpr std::array<SiluStage, 8> siluStages{{
    {"negate", "stream_bf16"}, {"exp", "immediate"}, {"add", "immediate", 1.f},
    {"reciprocal", "immediate"}, {"multiply", "original"}, {"multiply", "auxiliary"},
    {"bypass", "immediate"}, {"bypass", "immediate"}
}};
inline constexpr int siluArithmeticStages = 6;

// Without a selected hemisphere one compact command controls the paired
// datapaths. An explicit hemisphere addresses each physical column and
// retains the source stream. Both wirings take gate and up at the head.
inline VxmOp emitRetainedSiluMultiply(mlir::IRRewriter& r, mlir::Location loc,
    const target::LPUTargetModel& target, mlir::Type type, mlir::Value gate, mlir::Value up,
    int64_t cycle, int64_t count, int64_t interval, int64_t gateStream, int64_t outStream,
    llvm::StringRef format, std::optional<int64_t> hemisphere, llvm::StringRef passOpcode="bypass")
{
    const auto in = hemisphere ? hemisphere_name(*hemisphere) : llvm::StringRef("east");
    const auto out = hemisphere ? in : llvm::StringRef("west");
    const auto column = [&](int64_t stage) {
        return hemisphere && *hemisphere == 1 ? target.throughput().vxm_alus-1-stage : stage;
    };
    mlir::Value value = gate;
    VxmOp op;
    for (int64_t i=0; i<static_cast<int64_t>(siluStages.size()); ++i) {
        const auto& stage=siluStages[i];
        const bool head=i==0, tail=i+1==static_cast<int64_t>(siluStages.size());
        op=create_vxm(r,loc,value,up ? up : value,type,cycle,column(i),
            i<siluArithmeticStages ? llvm::StringRef(stage.opcode) : passOpcode,
            head ? "stream_bf16" : hemisphere ? "alu" : "previous",
            head ? gateStream : hemisphere ? column(i-1) : 0,0.f,
            stage.rhs,head ? gateStream+2 : 0,stage.immediate,
            tail ? format : "fp32",tail ? outStream : -1,count,interval,in,out);
        if (head && hemisphere) {
            op->setAttr("lhs_stream_source",r.getStringAttr(in));
            op->setAttr("rhs_stream_source",r.getStringAttr(in));
            op->setAttr("lhs_stream_tap",r.getBoolAttr(true));
        }
        value=op.getResult();
    }
    return op;
}

// Replay wiring rereads gate and up at stages 4 and 5. Each caller owns
// the corresponding MEM domains, including the distinct arrival cycles.
inline mlir::Value emitReplayedSiluMultiply(mlir::IRRewriter& r, mlir::Location loc,
    const target::LPUTargetModel& target, mlir::Type type, mlir::Value gate,
    mlir::Value prefixDependency, mlir::Value up, int64_t cycle, int64_t count,
    int64_t hemisphere, int64_t stream, llvm::StringRef format)
{
    const auto hemi=hemisphere_name(hemisphere);
    const auto column=[&](int64_t stage) {
        return hemisphere==0 ? stage : target.throughput().vxm_alus-1-stage;
    };
    mlir::Value value=gate;
    for (int64_t i=0; i<siluArithmeticStages; ++i) {
        const bool tail=i+1==siluArithmeticStages;
        const auto& stage=siluStages[i];
        value=create_vxm(r,loc,value,tail ? up : prefixDependency,type,cycle,column(i),stage.opcode,
            i==0 ? "stream_bf16" : "alu",i==0 ? stream : column(i-1),0.f,
            i>=4 ? "stream_bf16" : "immediate",i>=4 ? stream+(tail?2:4) : 0,stage.immediate,
            tail ? format : "fp32",tail ? hemisphere*8+6 : -1,count,1,hemi,hemi).getResult();
    }
    return value;
}

} // namespace ftlpu::compiler::schedule::ffn_detail
