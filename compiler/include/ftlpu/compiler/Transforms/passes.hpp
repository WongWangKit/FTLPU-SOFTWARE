#pragma once

#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace mlir::func { class FuncOp; }

namespace ftlpu::compiler {
enum class FfnScheduleStrategy {
    Tail,
    Fused,
};

enum class AttentionScheduleStrategy {
    Tail,
    Fused,
};

std::unique_ptr<mlir::Pass> create_lower_stablehlo_to_kernel_pass();
// Driver policy is scoped to a planning invocation. Never serialize it
// as Kernel, Tensor or Schedule attributes. Only chosen strategies belong
// in Plan. FromPlan preserves a saved ABI without forcing a new one.
struct PlanPassOptions {
    enum class Io { FromPlan, Resident, Scheduled };
    Io io = Io::FromPlan;
    std::optional<FfnScheduleStrategy> ffn;
};

std::unique_ptr<mlir::Pass> create_kernel_to_plan_pass(std::string output, PlanPassOptions options);
std::unique_ptr<mlir::Pass> create_plan_to_tensor_pass(std::string input, std::int64_t weight_bank,
                                                     PlanPassOptions options);
std::unique_ptr<mlir::Pass> create_kernel_to_plan_pass(std::string output = {});
std::unique_ptr<mlir::Pass> create_plan_to_tensor_pass(std::string input = {}, std::int64_t weight_bank = -1);
std::unique_ptr<mlir::Pass> create_schedule_bound_tensor_pass();
void register_plan_passes();
void recognize_csa2_kernels(mlir::func::FuncOp function);
std::unique_ptr<mlir::Pass> create_lower_tensor_to_stream_pass();
std::unique_ptr<mlir::Pass> create_lower_stream_to_schedule_pass(
    FfnScheduleStrategy ffn_strategy = FfnScheduleStrategy::Tail,
    AttentionScheduleStrategy attention_strategy =
        AttentionScheduleStrategy::Tail,
    bool stage_timing = false,
    bool projection_rope_overlap_enabled = false);
std::unique_ptr<mlir::Pass> create_assign_weight_bank_pass(
    std::int64_t bank);
std::unique_ptr<mlir::Pass> create_compress_schedule_pass();
std::unique_ptr<mlir::Pass> create_verify_schedule_pass();
std::unique_ptr<mlir::Pass> create_lower_schedule_to_command_pass();
std::unique_ptr<mlir::Pass>
create_lower_standalone_ffn_up_to_3d_command_pass();
void register_ftlpu_passes();
} // namespace ftlpu::compiler
