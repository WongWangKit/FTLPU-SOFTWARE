#pragma once

#include "ftlpu/software/runtime/model_session.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <set>

namespace ftlpu::software::runtime::test {

struct HandoffContext {
    std::unique_ptr<ftlpu::C2cDmaSystem> dma;
    std::uint64_t next_address{};
    std::set<std::uint32_t> requested;
    std::map<std::uint32_t,std::size_t> last_resident_use;
    struct InputUse { unsigned mask; std::uint32_t last; };
    std::map<std::pair<std::uint32_t,std::uint32_t>,InputUse> input_uses;
    std::string resident_export;
    std::size_t step{};
    using Snapshot = std::map<std::uint32_t,std::shared_ptr<const StoredDdrBinding>>;
    Snapshot stored;
    std::map<std::uint32_t, Snapshot> history;
};

// An input line "@ddr:output:byte_offset" references a compiler layout from
// the preceding stage. The consumer never opens a diagnostic output file.
inline std::pair<std::uint32_t,std::uint64_t> parse_ddr_reference(std::string_view ref) {
    if (!ref.starts_with("@ddr:")) throw std::invalid_argument("invalid DDR reference");
    ref.remove_prefix(5);
    const auto colon = ref.find(':');
    if (colon == ref.npos) throw std::invalid_argument("missing DDR byte offset");
    std::uint32_t output{};
    std::uint64_t offset{};
    const auto split = ref.data() + colon;
    const auto end = ref.data() + ref.size();
    const auto a = std::from_chars(ref.data(), split, output);
    const auto b = std::from_chars(split + 1, end, offset);
    if (a.ec != std::errc{} || b.ec != std::errc{} || a.ptr != split || b.ptr != end)
        throw std::invalid_argument("invalid DDR output index or byte offset");
    return {output,offset};
}

// @ddr-columns:package:output:first_column names a completed package by
// its zero-based ordinal. No input file is opened for this transfer.
struct ColumnReference {
    std::uint32_t package{};
    std::uint32_t output{};
    std::uint64_t first{},row{};
};

inline ColumnReference parse_column_reference(std::string_view text) {
    const bool resident=text.starts_with("@sram-columns:");
    const std::string_view prefix=resident?"@sram-columns:":
        text.starts_with("@sram-input:")?"@sram-input:":"@ddr-columns:";
    if (!text.starts_with(prefix)) throw std::invalid_argument("expected a DDR column reference");
    text.remove_prefix(prefix.size());
    ColumnReference result;
    const auto take = [&](auto& value, bool last) {
        const auto end=text.data()+text.size();
        const auto parsed=std::from_chars(text.data(),end,value);
        if (parsed.ec!=std::errc{} || (last ? parsed.ptr!=end : parsed.ptr==end || *parsed.ptr!=':'))
            throw std::invalid_argument("invalid DDR column reference");
        if (!last) text.remove_prefix(parsed.ptr-text.data()+1);
    };
    take(result.package,false);
    take(result.output,false);
    if(resident)take(result.row,false);
    take(result.first,true);
    return result;
}

// @sram-input:package:binding:mask names the original C2C input.
inline std::string retained_input_id(unsigned package, unsigned binding) {
    return "input:"+std::to_string(package)+":"+std::to_string(binding);
}

// Publish a new snapshot only when every requested output was stored.
inline void save_handoff(ModelSession& session, HandoffContext& handoff,
                         const std::filesystem::path& path) {
    decltype(handoff.stored) next;
    handoff.next_address = session.first_free_ddr_address();
    std::ofstream spans(path);
    spans << "direction\tbinding\tbank\themisphere\tslice\trow\twords\tddr_address\n";
    for (const auto index : handoff.requested) {
        auto source = session.stored_output("output" + std::to_string(index));
        for (auto it = source->words.begin(); it != source->words.end();) {
            const auto [bank,side,slice,row] = it->first;
            const auto address = it++->second;
            std::size_t count = 1;
            while (it != source->words.end() && it->first == StoredDdrBinding::Word{bank,side,slice,row+count}
                   && it->second == address+count*ftlpu::hw::kPhysicalVectorBytes) { ++it; ++count; }
            spans << "store\t" << index << '\t' << bank << '\t' << side << '\t' << slice << '\t'
                  << row << '\t' << count << '\t' << address << '\n';
        }
        next.emplace(index,std::move(source));
    }
    for (const auto& [index,s] : session.ddr_input_segments())
        spans << "load\t" << index << '\t' << s.bank << '\t' << unsigned(s.hemisphere) << '\t'
              << s.slice << '\t' << s.base_row << '\t' << s.vector_count << '\t' << s.ddr4_address << '\n';
    if (!spans) throw std::runtime_error("cannot save DDR handoff evidence");
    handoff.stored.swap(next);
}

} // namespace ftlpu::software::runtime::test
