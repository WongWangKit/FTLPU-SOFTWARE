#pragma once

#include "ftlpu/software/runtime/operator_dependencies.hpp"
#include "ftlpu/software/runtime/binary.hpp"
#if __has_include("ftlpu/sxm/native_packet.hpp")
#include "ftlpu/core/port_config.hpp"
#endif

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ostream>
#include <stdexcept>

namespace ftlpu::software::runtime {

// Pair companion files across runs of the same binary. This checksum is a
// mix-up guard, not an authenticity check.
inline std::uint64_t operator_program_id(const std::filesystem::path &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot read operator map program");
    std::uint64_t id = 14695981039346656037ULL;
    std::array<char, 16384> data;
    while (file.read(data.data(), data.size()) || file.gcount())
        for (std::streamsize i = 0; i < file.gcount(); ++i)
            id = (id ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
    if (file.bad()) throw std::runtime_error("cannot checksum operator map program");
    return id;
}

// Only closed-set labels from the code generators are emitted here.
inline void write_operator_json(std::ostream &out, const OperatorMap &map,
                                std::uint64_t id = 0, const BinaryProgram *program = nullptr) {
    std::size_t instruction = 0;
    auto common = [&](const auto &r) {
        out << "{\"scope\":\"" << r.scope << "\",\"block\":" << r.block
            << ",\"op\":\"" << r.op << "\",\"panel\":" << r.panel
            << ",\"operator_id\":\"" << operator_graph::id(r)
            << "\",\"instruction_id\":\"i" << instruction++ << '"';
        const auto &t = r.tile;
        if (!t.m) return;
        out << ",\"shape\":[" << t.m << ',' << t.n << ',' << t.k
            << "],\"begin\":[" << t.m_begin << ',' << t.n_begin << ',' << t.k_begin
            << "],\"extent\":[" << t.rows << ',' << t.columns << ',' << t.depth
            << "],\"dtype\":\"" << t.dtype << '"';
    };
    out << "{\"schema\":\"ftlpu.operator-map.v3\",";
    if (id) out << "\"program_id\":\"" << id << "\",";
#if __has_include("ftlpu/sxm/native_packet.hpp")
    out << "\"compute_hop\":" << rtl::Config::compute_hop << ',';
#endif
    if (program) {
        out << "\"weight_pages\":[";
        bool comma = false;
        const auto emit = [&](const BinaryProgram &block, std::size_t i) {
            for (const auto &use : block.weight_page_uses) {
                if (comma) out << ',';
                comma = true;
                out << "{\"block\":" << i << ",\"binding\":" << use.binding_index
                    << ",\"page\":" << use.page_index << ",\"bank\":" << use.bank << '}';
            }
        };
        if (program->native_blocks.empty()) emit(*program, 0);
        for (std::size_t i = 0; i < program->native_blocks.size(); ++i)
            emit(program->native_blocks[i], i);
        out << "],";
    }
    operator_graph::write(out, map);
    out << "\"runs\":[";
    bool first = true;
    for (const auto &r : map.runs) {
        if (!first) out << ',';
        first = false;
        common(r);
        out << ",\"resource\":\"" << r.unit << '.' << r.stream << "\",\"run\":" << r.run
            << ",\"start\":" << r.start << ",\"count\":" << r.count
            << ",\"interval\":" << r.interval
            << ",\"per_token\":" << (r.per_token ? "true" : "false") << '}';
    }
    out << "],\"bindings\":[";
    first = true;
    for (const auto &r : map.bindings) {
        if (!first) out << ',';
        first = false;
        common(r);
        out << ",\"resource\":\"" << r.resource << "\",\"queue\":" << r.queue
            << ",\"record\":" << r.record << ",\"role\":\"" << r.role << '"'
            << ",\"start\":" << r.start << ",\"weight_bank\":" << (r.weight_bank ? "true" : "false") << '}';
    }
    out << "]}";
}

} // namespace ftlpu::software::runtime
