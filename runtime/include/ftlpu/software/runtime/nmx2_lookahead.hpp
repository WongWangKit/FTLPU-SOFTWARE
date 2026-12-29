#pragma once

#include "ftlpu/software/runtime/nmx2_page.hpp"
#include <set>

namespace ftlpu::software::runtime {

// A complete native Macro owns its MEM queue. The only legal concurrent
// writes are to other queues, with independent D ports and West SRs.
// Both Schedule verification and the runtime DDR linker use these records.
struct Nmx2Fragment {
    std::uint32_t binding, page, slice, bank, rows;
};

inline std::vector<Nmx2Fragment> nmx2_lookahead(const std::vector<BinaryBinding>& bindings,
                                              const BinaryProgram& current, const BinaryProgram& next) {
    const auto& uses = current.weight_page_uses;
    if (uses.empty() || uses.size() != next.weight_page_uses.size() || !AxiProfile::distributed)
        return {};
    std::vector<Nmx2Fragment> fragments;
    std::set<std::size_t> occupied;
    for (const auto& q : current.queues) {
        if (q.kind == QueueKind::Mem) occupied.insert(q.index);
        if (q.kind == QueueKind::C2cRx || q.kind == QueueKind::C2cDma) return {};
    }
    for (std::size_t i = 0; i < uses.size(); ++i) {
        const auto& a = uses[i];
        const auto& b = next.weight_page_uses[i];
        if (b.binding_index != a.binding_index || b.page_index != a.page_index + 1 ||
            b.bank != uses.front().bank || b.bank != a.bank) return {};
        const auto it = std::ranges::find_if(bindings, [&](const auto& w) {
            return w.access == BindingAccess::Input && w.index == b.binding_index;
        });
        if (it == bindings.end()) throw std::invalid_argument("missing native prefetch binding");
        if (!double_buffered_nmx2(*it)) return {};
        const auto dst = resolve_weight_page_placement(*it, b.page_index);
        const auto parts = nmx2_page_partition(*it, dst);
        for (std::uint32_t j = 0; j < parts.size(); ++j) {
            const auto slice = it->page_storage_slices.at(dst.slice_group_base + j);
            const auto q = InstructionControlUnit::mem_queue(Hemisphere::West, slice, b.bank);
            if (!occupied.insert(q).second || dst.bank != b.bank)
                throw std::invalid_argument("native prefetch aliases an occupied MEM queue");
            fragments.push_back({b.binding_index, b.page_index, slice, b.bank, parts.rows(j)});
        }
    }
    // Round robin between equal-shaped co-consumers before reusing a lane.
    if (uses.size() == 2 && fragments.size() % 2 == 0) {
        const auto n = fragments.size()/2;
        if (fragments[n-1].binding != fragments[n].binding) {
            const auto grouped = fragments;
            for (std::size_t j = 0; j < n; ++j) {
                fragments[2*j] = grouped[j];
                fragments[2*j+1] = grouped[n+j];
            }
        }
    }
    if (nmx2_prefetch_routes(current.hardware.c2c_streams_per_direction).size() != Nmx2Page::max_slices ||
        1 + fragments.size() * (C2cDmaIcuPacket::kWordCount + 1) > hw::kIcuC2cImemDepth)
        throw std::invalid_argument("native prefetch exceeds D routing or iMEM capacity");
    return fragments;
}

} // namespace ftlpu::software::runtime
