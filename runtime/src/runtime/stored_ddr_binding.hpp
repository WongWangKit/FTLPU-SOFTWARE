#pragma once

#include "ftlpu/software/runtime/model_session.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"
#include <array>
#include <limits>
#include <stdexcept>

namespace ftlpu::software::runtime {

struct DdrInputSegments {
    std::vector<PackedWeightSegment> placements;
    std::vector<std::uint64_t> addresses;
};

// Link the two compiler-selected physical layouts. Labels represent logical
// byte positions only. A DMA read can reuse a stored word exactly when all
// of its lane labels match; no model data is read, moved or transformed here.
template<class F>
void visit_ddr_binding_words(const BinaryBinding& binding, const ExecutableHardwareConfig& hardware,
    std::uint64_t logical_offset, F&& visit)
{
    constexpr auto width = hw::kPhysicalVectorBytes;
    // Scalar broadcast already occupies a complete physical word per byte
    // plane. Reuse the stored words only when the consumer requests the same
    // layout and all lane labels match. DMA cannot expand a packed vector.
    if (binding.layout == BindingLayout::Fp16ScalarBroadcastPlanar) {
        if ((binding.element_type != BindingElementType::BF16 && binding.element_type != BindingElementType::F16)
            || binding.slices.size() != 2 || binding.shape.size() != 2
            || !binding.shape[0] || !binding.shape[1] || binding.byte_size % 2
            || binding.byte_size / 2 / binding.shape[0] != binding.shape[1]
            || binding.byte_size / 2 % binding.shape[0])
            throw std::invalid_argument("invalid two-plane scalar broadcast DDR binding");
    } else if (binding.layout != BindingLayout::Fp16PairPlanar && binding.layout != BindingLayout::Fp32QuadPlanar) {
        throw std::invalid_argument("DDR handoff requires a supported planar compiler binding");
    }
    if (binding.byte_size > std::numeric_limits<std::uint32_t>::max() ||
        logical_offset > std::numeric_limits<std::uint32_t>::max() - binding.byte_size)
        throw std::invalid_argument("DDR binding labels exceed uint32 range");
    std::vector<std::uint8_t> labels(binding.byte_size);
    std::array<PackedWeightImage,4> packed;
    for (unsigned part = 0; part < packed.size(); ++part) {
        for (std::size_t i = 0; i < labels.size(); ++i)
            labels[i] = static_cast<std::uint8_t>((logical_offset + i + 1) >> (8 * part));
        packed[part] = pack_binding_image(binding, labels, hardware);
    }
    for (const auto& segment : packed.front().segments) {
        for (std::uint32_t row = 0; row < segment.vector_count; ++row) {
            const auto offset = segment.byte_offset + row * width;
            std::array<std::uint32_t,width> lanes{};
            for (unsigned part = 0; part < packed.size(); ++part)
                for (std::size_t lane = 0; lane < width; ++lane)
                    lanes[lane] |= std::uint32_t(packed[part].data[offset + lane]) << (part * 8);
            visit(PackedWeightSegment{offset,segment.hemisphere,segment.slice,segment.base_row + row,1}, lanes);
        }
    }
}

inline DdrInputSegments resolve_ddr_input(const StoredDdrBinding& source, const BinaryBinding& target,
    const ExecutableHardwareConfig& hardware, std::uint64_t offset)
{
    if (source.binding.element_type != target.element_type || offset > source.binding.byte_size ||
        target.byte_size > source.binding.byte_size - offset || hardware.bytes_per_word != source.hardware.bytes_per_word)
        throw std::invalid_argument("incompatible stored DDR input type, width or range");
    using Labels = std::array<std::uint32_t, hw::kPhysicalVectorBytes>;
    std::map<Labels,std::uint64_t> addresses;
    const auto register_piece = [&](const BinaryBinding& piece, std::uint64_t begin) {
        if (begin >= offset + target.byte_size || begin + piece.byte_size <= offset) return;
        if (piece.layout != target.layout)
            throw std::invalid_argument("DDR handoff requires matching compiler layouts");
        visit_ddr_binding_words(piece, source.hardware, begin, [&](auto word, const Labels& lanes) {
            const auto stored = source.words.find({piece.bank,word.hemisphere,word.slice,word.base_row});
            if (stored == source.words.end())
                throw std::logic_error("compiler output word has no committed DMA store");
            addresses.try_emplace(lanes,stored->second);
        });
    };
    if (source.binding.pieces.empty()) register_piece(source.binding, 0);
    else {
        std::uint64_t begin = 0;
        for (const auto& piece : source.binding.pieces) {
            register_piece(piece, begin);
            begin += piece.byte_size;
        }
    }
    DdrInputSegments result;
    visit_ddr_binding_words(target, hardware, offset, [&](auto word, const Labels& lanes) {
        const auto match = addresses.find(lanes);
        if (match == addresses.end())
            throw std::invalid_argument("DDR handoff needs a device layout conversion at input " +
                std::to_string(target.index) + " row " + std::to_string(word.base_row));
        if (!result.placements.empty()) {
            auto& last = result.placements.back();
            if (last.hemisphere == word.hemisphere && last.slice == word.slice &&
                last.base_row + last.vector_count == word.base_row &&
                result.addresses.back() + std::uint64_t(last.vector_count)*hw::kPhysicalVectorBytes == match->second) {
                ++last.vector_count;
                return;
            }
        }
        result.placements.push_back(word);
        result.addresses.push_back(match->second);
    });
    return result;
}
} // namespace ftlpu::software::runtime
