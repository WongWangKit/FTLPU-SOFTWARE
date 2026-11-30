#pragma once

#include "ftlpu/software/runtime/binary.hpp"

#include <cstddef>
#include <optional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ftlpu::software::runtime {

// Exhausting a caller's analysis budget is different from an invalid image.
// Optional optimizations may decline their proof on this exception; malformed
// instructions and unsafe schedules must remain hard errors.
class LogicalIssueAnalysisLimit : public std::invalid_argument {
public:
    LogicalIssueAnalysisLimit()
        : std::invalid_argument("logical issue analysis exceeds its finite work bound") {}
};

struct LogicalIssue {
    std::size_t cycle{0};
    QueueCommand instruction{};
};

struct LogicalQueueTimeline {
    QueueKind kind{QueueKind::Mem};
    std::size_t index{0};
    std::vector<LogicalIssue> issues{};
    std::size_t logical_nop_cycles{0};
};

struct LogicalIssueProgram {
    std::size_t max_cycle{0};
    std::vector<LogicalQueueTimeline> queues{};
    std::size_t functional_issues{0};
    std::size_t logical_nop_cycles{0};
};

// Expands native, control-compressed, macro, and coarse descriptor queues into
// the same sparse per-cycle functional issue representation. Every cycle not
// present in a queue timeline through max_cycle is a logical NOP/idle cycle.
LogicalIssueProgram inspect_logical_issues(const BinaryProgram& program,
    std::size_t max_issues = std::numeric_limits<std::size_t>::max());

struct MemIssueRun {
    std::uint32_t first, last; // Inclusive endpoints.
    std::size_t stream;
    std::optional<std::size_t> map_stream;
    std::uint32_t stride{1}; // Exact spacing between first and last issue.
};

// Exact occupancy for queues made solely of absolute-cycle MEM macros.
// Other queue encodings require the ordinary logical inspector.
std::optional<std::vector<MemIssueRun>> inspect_mem_macro_runs(
    const BinaryProgram& program, const QueueProgram& queue, std::size_t& work_left);

struct MxmIssueRun {
    std::uint32_t first, last; // Inclusive FU issue endpoints.
    std::optional<std::size_t> result_stream; // Address induction never changes routing.
    std::uint32_t stride{1}; // Exact spacing between first and last issue.
};

// Exact MXM issue occupancy and result routing, without allocating one entry
// per vector. All induced operand bounds are checked before compacting runs.
std::optional<std::vector<MxmIssueRun>> inspect_mxm_macro_runs(
    const BinaryProgram& program, const QueueProgram& queue, std::size_t& work_left);

struct LogicalIssueMismatch {
    QueueKind kind{QueueKind::Mem};
    std::size_t index{0};
    std::size_t cycle{0};
    std::optional<QueueCommand> left{};
    std::optional<QueueCommand> right{};
    std::string reason{};
};

struct LogicalIssueComparison {
    bool equivalent{false};
    bool same_target{false};
    bool same_horizon{false};
    std::optional<LogicalIssueMismatch> first_mismatch{};
    std::size_t left_functional_issues{};
};

LogicalIssueComparison compare_logical_issues(
    const BinaryProgram& left, const BinaryProgram& right);

std::string describe_logical_instruction(const QueueCommand& instruction);

} // namespace ftlpu::software::runtime
