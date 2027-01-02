#pragma once
#include "ftlpu/vxm/program.hpp"

namespace ftlpu {
// Private Schedule attribute. Never accepted as a device program or by Command.
inline void validate_vxm_candidate(const VxmCommand &c) {
    if (!c.columns) return validate_vxm_command(c);
    const auto &r = c.resident;
    if (c.groups || c.phase || r.accumulate || !r.output || !r.output_each ||
        r.config.global.encode())
        throw std::invalid_argument("mixed VXM candidate controls");
    for (unsigned q = 0; q < 8; ++q)
        if (r.config.active[q] || r.config.words[q] || c.immediate[q])
            throw std::invalid_argument("mixed local and pipelined VXM candidate");
    validate_vxm_columns(*c.columns, r.count, r.interval);
}

inline std::vector<uint32_t> encode_vxm_candidate(const VxmProgram &p) {
    if (p.runs.size() != 1 || p.runs[0].per_token || p.runs[0].start ||
        !p.runs[0].command.columns)
        throw std::invalid_argument("expected one unplaced VXM frame");
    const auto &c = p.runs[0].command;
    validate_vxm_candidate(c);
    std::vector<uint32_t> words{c.resident.count, c.resident.interval};
    encode_vxm_columns(words, *c.columns);
    return words;
}

inline std::pair<VxmProgram,uint32_t> decode_vxm_candidate(const std::vector<uint32_t> &words) {
    std::size_t at = 0;
    auto get = [&](uint32_t max = UINT32_MAX) {
        if (at >= words.size() || words[at] > max)
            throw std::invalid_argument("invalid VXM candidate");
        return words[at++];
    };
    VxmCommand c;
    c.resident.count = get(kVxmResidentMaxCount);
    c.resident.interval = get(255);
    c.resident.output_each = true;
    c.columns = decode_vxm_columns(get);
    if (at != words.size()) throw std::invalid_argument("trailing VXM candidate");
    validate_vxm_candidate(c);
    return {VxmProgram{{{0,c,false}}}, 1};
}
} // namespace ftlpu
