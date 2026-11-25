// Keep the tool rebuilt with the BinaryProgram timeline and binding ABI.
#include "ftlpu/compiler/Dialect/Command/IR/command_dialect.hpp"
#include "ftlpu/compiler/Target/command_binary.hpp"
#include "ftlpu/compiler/Target/icu_compression.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#include "ftlpu/software/runtime/issue_inspector.hpp"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include <filesystem>
#include <algorithm>
#include <array>
#include <map>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
namespace rt = ftlpu::software::runtime;

std::size_t verifyRoundTrip(const rt::BinaryProgram& source, const rt::BinaryProgram& decoded) {
    if (source.target_name != decoded.target_name || source.target_abi != decoded.target_abi ||
        source.max_cycle != decoded.max_cycle)
        throw std::runtime_error("ICU round trip changed the target or schedule horizon");
    using Key = std::pair<rt::QueueKind, std::size_t>;
    std::map<Key, std::array<const rt::QueueProgram*, 2>> queues;
    for (unsigned side : {0u, 1u})
        for (const auto& q : (side ? decoded : source).queues) {
            auto& slot = queues[{q.kind, q.index}][side];
            if (slot) throw std::runtime_error("duplicate ICU queue");
            slot = &q;
        }
    std::size_t total = 0;
    for (const auto& [key, pair] : queues) {
        std::array<rt::BinaryProgram, 2> parts;
        for (auto& part : parts) {
            part.max_cycle = source.max_cycle;
            part.queues.push_back({key.first, key.second, {}});
        }
        const auto verify = [&] {
            const auto comparison = rt::compare_logical_issues(parts[0], parts[1]);
            if (!comparison.equivalent) {
                const auto& m = comparison.first_mismatch.value();
                throw std::runtime_error("ICU round trip changed " +
                    std::string(rt::queue_kind_name(key.first)) + "[" + std::to_string(key.second) +
                    "] at cycle " + std::to_string(m.cycle) + ": " + m.reason);
            }
            total += comparison.left_functional_issues;
            for (auto& p : parts) p.queues.front().commands.clear();
        };
        // Native REPEAT/NOP cursors depend on earlier instructions in the queue.
        const bool absolute = std::ranges::all_of(pair, [](auto* q) {
            return !q || std::ranges::all_of(q->commands, rt::is_macro_schedule_command);
        });
        if (!absolute) {
            for (unsigned side : {0u, 1u})
                if (pair[side]) parts[side].queues.front().commands = pair[side]->commands;
            verify();
            continue;
        }
        struct Entry {
            std::uint64_t first, last, count;
            unsigned side;
            const rt::QueueCommand* command;
        };
        std::vector<Entry> entries;
        for (unsigned side : {0u, 1u}) {
            if (!pair[side]) continue;
            for (const auto& cmd : pair[side]->commands) {
                const auto m = rt::decode_macro_schedule_command(cmd);
                const std::uint64_t inner = m.inner_count, outer = m.outer_count;
                if (!inner || !outer) throw std::runtime_error("empty ICU macro");
                entries.push_back({m.start_cycle, m.start_cycle + (inner-1)*m.inner_interval +
                    (outer-1)*m.outer_interval, inner*outer, side, &cmd});
            }
        }
        // Only end a batch once every earlier descriptor on both sides has
        // issued its final FU instruction, including interleaved descriptors.
        std::ranges::sort(entries, {}, &Entry::first);
        std::uint64_t last = 0, issues = 0;
        for (const auto& e : entries) {
            if (issues >= 32768 && e.first > last) {
                verify();
                issues = 0;
            }
            parts[e.side].queues.front().commands.push_back(*e.command);
            last = std::max(last, e.last);
            issues += e.count;
        }
        verify();
    }
    return total;
}
}

int main(int argc, char** argv)
try {
    std::filesystem::path input;
    std::filesystem::path output;
    std::optional<ftlpu::compiler::target::IcuCompressionMode>
        icuCompression;
    bool verifyIcuIssues = false;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--verify-icu-issues") {
            verifyIcuIssues = true;
            continue;
        }
        if (++i >= argc) throw std::runtime_error("missing value for " + argument);
        if (argument == "--input") input = argv[i];
        else if (argument == "--output") output = argv[i];
        else if (argument == "--icu-compression") {
            const std::string value = argv[i];
            icuCompression = ftlpu::compiler::target::
                parse_icu_compression_mode(value);
            if (!icuCompression)
                throw std::runtime_error(
                    "unknown ICU compression mode: " + value);
        }
        else throw std::runtime_error("unknown argument: " + argument);
    }
    if (input.empty() || output.empty())
        throw std::runtime_error(
            "usage: ftlpu-translate --input command.mlir --output program.ftlpu "
            "[--icu-compression raw-macro|macro] [--verify-icu-issues]");

    mlir::DialectRegistry registry;
    registry.insert<mlir::func::FuncDialect, ftlpu::compiler::command::CommandDialect>();
    mlir::MLIRContext context(registry);
    context.loadAllAvailableDialects();
    auto module = mlir::parseSourceFile<mlir::ModuleOp>(input.string(), &context);
    if (!module) return 1;
    if (icuCompression)
        (*module)->setAttr("ftlpu.icu_compression",
            mlir::StringAttr::get(&context,
                ftlpu::compiler::target::icu_compression_mode_name(
                    *icuCompression)));

    std::error_code error;
    std::filesystem::create_directories(output.parent_path(), error);
    auto program = ftlpu::compiler::target::translate_command_module(*module);
    if (verifyIcuIssues) {
        std::stringstream image;
        ftlpu::software::runtime::write_binary_program(program, image);
        const auto baseline = ftlpu::software::runtime::read_binary_program(image);
        const auto issueCount = verifyRoundTrip(program, baseline);
        std::cout << "verified ICU logical issue equivalence: functional_issues="
                  << issueCount
                  << " max_cycle=" << program.max_cycle << '\n';
    }
    ftlpu::software::runtime::write_binary_program(program, output);
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "ftlpu-translate failed: " << ex.what() << '\n';
    return 1;
}
