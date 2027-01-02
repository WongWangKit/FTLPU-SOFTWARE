#include "hemisphere_pair_layout.hpp"
#include "ftlpu/software/runtime/nmx2_page.hpp"
#include "dense_planar_words.hpp"
#include "ftlpu/software/runtime/native_projection.hpp"
#include "ftlpu/software/runtime/weight_page_builder.hpp"

#include "ftlpu/core/hardware_params.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <bit>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace ftlpu::software::runtime {
namespace {

using PhysicalRow = std::tuple<std::uint16_t, std::uint16_t, std::uint32_t>;

void validate_binding_pieces(const BinaryBinding& binding)
{
    std::uint64_t bytes = 0;
    for (const auto& piece : binding.pieces) {
        if (!piece.pieces.empty() || piece.bank != binding.bank ||
            piece.element_type != binding.element_type || piece.paged_weight ||
            piece.byte_size == 0 || piece.byte_size > binding.byte_size - bytes)
            throw std::invalid_argument("invalid native output binding pieces");
        bytes += piece.byte_size;
    }
    if (binding.access != BindingAccess::Output || bytes != binding.byte_size)
        throw std::invalid_argument("binding pieces must cover the complete output");
}


class ImageWriter {
public:
    explicit ImageWriter(const ExecutableHardwareConfig& hardware)
        : hardware_(hardware)
        , planes_(static_cast<std::size_t>(hardware.hemispheres)
              * hardware.slices_per_hemisphere)
    {
    }

    void write(std::uint16_t hemisphere, std::uint16_t slice,
        std::uint32_t row, std::uint32_t column, std::uint8_t value)
    {
        checked_row(hemisphere, slice, row, column)[column] = value;
    }

    // All pointers remain valid through finish(). Check a vector's last
    // column once before writing a complete, contiguous physical word.
    std::uint8_t* complete_row(std::uint16_t hemisphere, std::uint16_t slice,
        std::uint32_t row)
    {
        return checked_row(hemisphere, slice, row, hardware_.bytes_per_word - 1);
    }

    // Complete words need no intermediate backing pages. The returned
    // token belongs to this writer, and resolves to a byte offset in
    // finish(). A repeated address intentionally shares the same token.
    const std::size_t* plan_word(std::uint16_t hemisphere, std::uint16_t slice,
        std::uint32_t row)
    {
        auto& plane = check_address(hemisphere, slice, row, hardware_.bytes_per_word - 1);
        if (plane.offsets.empty()) {
            if (!plane.pages.empty()) throw std::logic_error("mixed packed word writers");
            plane.offsets.resize(hardware_.sram_depth_rows);
        }
        return &plane.offsets[row];
    }

private:
    struct Plane;
    Plane& check_address(std::uint16_t hemisphere, std::uint16_t slice,
        std::uint32_t row, std::uint32_t column)
    {
        if (hemisphere >= hardware_.hemispheres
            || slice >= hardware_.slices_per_hemisphere
            || row >= hardware_.sram_depth_rows
            || column >= hardware_.bytes_per_word)
            throw std::out_of_range(
                "packed weight address is outside the executable target: "
                "hemisphere=" + std::to_string(hemisphere)
                + " slice=" + std::to_string(slice)
                + " row=" + std::to_string(row)
                + " column=" + std::to_string(column));
        Plane& plane = planes_[static_cast<std::size_t>(hemisphere)
                * hardware_.slices_per_hemisphere + slice];
        if (plane.touched.empty()) plane.touched.resize(hardware_.sram_depth_rows);
        if (!plane.touched[row]) {
            plane.touched[row] = true;
            ++words_;
        }
        return plane;
    }
    std::uint8_t* checked_row(std::uint16_t hemisphere, std::uint16_t slice,
        std::uint32_t row, std::uint32_t column)
    {
        auto& plane = check_address(hemisphere, slice, row, column);
        // A scatter binding can contain thousands of fragments that each
        // touch a single word in a deep bank. Allocate zeroed pages lazily
        // while retaining stable pointers for the complete-row writer.
        if (plane.pages.empty()) {
            if (!plane.offsets.empty()) throw std::logic_error("mixed packed word writers");
            plane.pages.resize(1 + (hardware_.sram_depth_rows - 1) / page_rows);
        }
        auto& page = plane.pages[row / page_rows];
        if (!page) page = std::make_unique<std::uint8_t[]>(page_rows * hardware_.bytes_per_word);
        return page.get() + (row % page_rows) * hardware_.bytes_per_word;
    }

public:
    PackedWeightImage finish()
    {
        PackedWeightImage result;
        result.data.reserve(words_ * hardware_.bytes_per_word);
        for (std::uint16_t hemisphere = 0;
             hemisphere < hardware_.hemispheres; ++hemisphere) {
            for (std::uint16_t slice = 0;
                 slice < hardware_.slices_per_hemisphere; ++slice) {
                Plane& plane = planes_[
                    static_cast<std::size_t>(hemisphere)
                        * hardware_.slices_per_hemisphere + slice];
                if (plane.touched.empty()) continue;
                std::uint32_t row = 0;
                while (row < plane.touched.size()) {
                    while (row < plane.touched.size() && !plane.touched[row]) ++row;
                    if (row == plane.touched.size()) break;
                    const std::uint32_t base = row;
                    while (row < plane.touched.size() && plane.touched[row]) ++row;
                    const std::size_t width = hardware_.bytes_per_word;
                    result.segments.push_back(PackedWeightSegment {
                        result.data.size(), hemisphere, slice, base, row-base});
                    if (!plane.offsets.empty()) {
                        const auto start = result.data.size();
                        result.data.resize(start + (row - base) * width);
                        for (auto at = base; at < row; ++at)
                            plane.offsets[at] = start + (at - base) * width;
                        continue;
                    }
                    // A contiguous physical segment need not be contiguous
                    // in the host allocator. Preserve its original DMA order.
                    for (auto at = base; at < row;) {
                        const auto count = std::min<std::size_t>(row-at, page_rows-(at%page_rows));
                        const auto* first = plane.pages[at/page_rows].get() + (at%page_rows)*width;
                        result.data.insert(result.data.end(), first, first + count*width);
                        at += count;
                    }
                }
            }
        }
        return result;
    }

private:
    static constexpr std::size_t page_rows = 16;
    struct Plane {
        std::vector<std::unique_ptr<std::uint8_t[]>> pages{};
        std::vector<bool> touched{};
        std::vector<std::size_t> offsets{};
    };
    const ExecutableHardwareConfig& hardware_;
    std::vector<Plane> planes_{};
    std::size_t words_{};
};

std::uint32_t invocation_layer(
    const ModelInvocation& invocation, std::size_t fallback)
{
    constexpr std::string_view prefix = "layers.";
    const std::string_view name = invocation.name;
    if (!name.starts_with(prefix)) return static_cast<std::uint32_t>(fallback);
    const char* begin = name.data() + prefix.size();
    const char* end = begin;
    while (end != name.data() + name.size()
        && *end >= '0' && *end <= '9')
        ++end;
    std::uint32_t layer = 0;
    const auto parsed = std::from_chars(begin, end, layer);
    return parsed.ec == std::errc {} && parsed.ptr == end && begin != end
        ? layer : static_cast<std::uint32_t>(fallback);
}

std::size_t checked_dimension(
    const BinaryBinding& binding, std::size_t index)
{
    if (index >= binding.shape.size()
        || binding.shape[index] > std::numeric_limits<std::size_t>::max())
        throw std::invalid_argument("weight binding has an invalid shape");
    return static_cast<std::size_t>(binding.shape[index]);
}

template <typename Fn>
void for_each_hemisphere(const BinaryBinding& binding, Fn&& fn)
{
    for (std::uint16_t hemisphere = 0; hemisphere < 2; ++hemisphere)
        if ((binding.hemisphere_mask & (1u << hemisphere)) != 0)
            fn(hemisphere);
}

const ModelTensor& find_tensor(
    const ModelPackage& package, const std::string& name)
{
    const auto tensor = std::find_if(package.tensors.begin(),
        package.tensors.end(), [&](const ModelTensor& candidate) {
            return candidate.name == name;
        });
    if (tensor == package.tensors.end())
        throw std::invalid_argument(
            "weight-page input is not a model tensor: " + name);
    return *tensor;
}

const BinaryBinding& find_input_binding(
    const BinaryProgram& program, std::uint32_t index)
{
    const auto binding = std::find_if(program.bindings.begin(),
        program.bindings.end(), [&](const BinaryBinding& candidate) {
            return candidate.access == BindingAccess::Input
                && candidate.index == index;
        });
    if (binding == program.bindings.end())
        throw std::invalid_argument(
            "invocation references a missing executable input binding");
    return *binding;
}

} // namespace

std::vector<std::uint8_t> pack_rope_projection_data(
    const BinaryBinding& binding, std::span<const std::uint8_t> data)
{
    const std::size_t head = binding.rope_head_dim;
    const std::size_t rotary = binding.rope_rotary_dim;
    const bool vector = binding.shape.size() == 1;
    const std::size_t bytes = binding.element_type == BindingElementType::I8 ? 1 :
        binding.element_type == BindingElementType::BF16 ? 2 : 0;
    if (head == 0 || head % 2 || rotary == 0 || rotary > head || rotary % 2
        || (!vector && binding.shape.size() != 2) || !bytes
        || binding.shape.back() % head || data.size() != binding.byte_size)
        throw std::invalid_argument("invalid partial RoPE projection/norm packing");
    const std::size_t columns = binding.shape.back();
    const std::size_t rows = vector ? 1 : binding.shape[0];
    std::vector<std::uint8_t> packed(data.size());
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column) {
            const auto lane = column % head;
            const auto half = head / 2;
            const auto rotatedHalf = rotary / 2;
            const auto part = lane % half;
            const auto source = part < rotatedHalf
                ? (lane < half ? part : rotatedHalf + part)
                : (lane < half ? rotary + part - rotatedHalf : lane);
            std::copy_n(data.begin()+(row*columns+column-lane+source)*bytes, bytes,
                packed.begin()+(row*columns+column)*bytes);
        }
    return packed;
}

std::size_t nmx2_page_offset(const BinaryBinding& b, std::size_t page) {
    if (double_buffered_nmx2(b) && !b.page_row_counts.empty() && b.page_row_counts.front() < b.page_rows) {
        const auto prefix = b.page_row_counts.front();
        if (!prefix || prefix % hw::kMxmRows || b.page_count < 3)
            throw std::invalid_argument("invalid NMX2 cold DMA fragment");
        if (page == 1) return prefix;
        if (page) --page;
    }
    return page * b.page_rows;
}

BinaryBinding nmx2_weight_planes(const BinaryBinding& binding, std::size_t width,
                                 std::uint32_t page)
{
    const bool quantized = is_nmx2_int8(binding.layout);
    const unsigned bytes = quantized ? 1 : 2;
    if (!is_nmx2_weight(binding.layout) || width != hw::kMxmColumns || binding.shape.size() != 2 ||
        binding.element_type != (quantized ? BindingElementType::I8 : BindingElementType::BF16) ||
        binding.slices.size() != bytes ||
        binding.address_stride != 1 || binding.base_row < 0)
        throw std::invalid_argument("invalid NMX2 weight layout");
    const bool nk = binding.layout == BindingLayout::Nmx2Bf16WeightNK ||
                    binding.layout == BindingLayout::Nmx2Int8WeightNK;
    const auto k = binding.shape[nk ? 1 : 0];
    const auto n = binding.shape[nk ? 0 : 1];
    const auto limit = binding.paged_weight ? width * hw::kSramDepthRows : hw::kSramDepthRows;
    if (!k || !n || (quantized && k % width) || k > limit || n > limit ||
        binding.byte_size != k * n * bytes || binding.base_row >= hw::kSramDepthRows)
        throw std::invalid_argument("invalid NMX2 weight dimensions");
    auto rows = ((n + width - 1) / width) * ((k + width - 1) / width) * width;
    auto physical = binding;
    if (binding.paged_weight) {
        const auto placement = resolve_weight_page_placement(binding, page);
        const auto first = nmx2_page_offset(binding, page);
        if (!binding.page_rows || binding.page_rows % width ||
            binding.page_rows != binding.instruction_count || first >= rows ||
            placement.row_count != std::min<std::size_t>(rows, nmx2_page_offset(binding, page+1)) - first ||
            nmx2_page_offset(binding, binding.page_count) < rows ||
            nmx2_page_offset(binding, binding.page_count-1) >= rows ||
            placement.bank >= hw::kMemBanksPerSlice || placement.base_row >= hw::kSramDepthRows)
            throw std::invalid_argument("invalid NMX2 weight page");
        rows = placement.row_count;
        physical.instruction_count = placement.row_count;
        physical.base_row += placement.base_row;
        physical.bank = placement.bank;
        physical.paged_weight = false;
    }
    if (physical.base_row >= hw::kSramDepthRows || rows > hw::kSramDepthRows - physical.base_row ||
        rows != physical.instruction_count)
        throw std::invalid_argument("invalid NMX2 weight footprint");
    physical.layout = quantized ? BindingLayout::Vector : BindingLayout::Fp16PairPlanar;
    physical.shape = {rows, width};
    physical.byte_size = rows * width * bytes;
    return physical;
}

std::vector<std::uint8_t> convert_nmx2_weights(const BinaryBinding& binding,
    std::span<const std::uint8_t> data, bool inverse, std::uint32_t page)
{
    constexpr std::size_t tile = hw::kMxmColumns;
    const auto physical = nmx2_weight_planes(binding, tile, page);
    const auto bytes = physical.slices.size();
    if (data.size() != (inverse ? physical.byte_size : binding.byte_size))
        throw std::invalid_argument("NMX2 weight byte count mismatch");
    const bool nk = binding.layout == BindingLayout::Nmx2Bf16WeightNK ||
                    binding.layout == BindingLayout::Nmx2Int8WeightNK;
    const auto k = binding.shape[nk ? 1 : 0];
    const auto n = binding.shape[nk ? 0 : 1];
    std::vector<std::uint8_t> result(inverse ? binding.byte_size : physical.byte_size, 0);
    // The load shift register consumes the last output column first.
    // Unused columns in the final N panel must be zero on every upload.
    // Walk only the requested physical rows, even if the page cuts K.
    const auto first = nmx2_page_offset(binding, page);
    const auto padded_k = (k + tile - 1) / tile * tile;
    for (std::size_t row = 0; row < physical.instruction_count; ++row) {
        const auto global = first + row;
        const auto col = (global / padded_k) * tile + tile - 1 - global % tile;
        if (col >= n) continue;
        for (std::size_t i = 0; i < tile; ++i) {
            const auto lane = (global % padded_k / tile) * tile + i;
            if (lane >= k) break;
            const auto packed = (row * tile + i) * bytes;
            const auto logical = (nk ? col * k + lane : lane * n + col) * bytes;
            std::copy_n(data.data() + (inverse ? packed : logical), bytes,
                        result.data() + (inverse ? logical : packed));
        }
    }
    return result;
}

BinaryBinding nmx2_weight_planes(const BinaryBinding& binding, std::size_t width)
{
    if (binding.paged_weight) throw std::invalid_argument("NMX2 paged weights require page access");
    return nmx2_weight_planes(binding, width, 0);
}

std::vector<std::uint8_t> convert_nmx2_weights(const BinaryBinding& binding,
    std::span<const std::uint8_t> data, bool inverse)
{
    if (binding.paged_weight) throw std::invalid_argument("NMX2 paged weights require page access");
    return convert_nmx2_weights(binding, data, inverse, 0);
}

// The boundary tensor stays dense. All BF16 words in this binding share a
// lane rotation chosen by the compiler (e.g. one spatial scanline).
std::vector<std::uint8_t> rotate_planar_binding_words(const BinaryBinding& binding,
    std::span<const std::uint8_t> data, std::size_t width, bool inverse)
{
    if (!width || binding.element_type != BindingElementType::BF16 ||
        binding.word_lane_rotation >= width || data.size() != binding.byte_size ||
        data.size() % (2 * width))
        throw std::invalid_argument("invalid rotated planar BF16 binding");
    std::vector<std::uint8_t> result(data.begin(), data.end());
    const auto shift = 2 * (inverse ? binding.word_lane_rotation : (width-binding.word_lane_rotation)%width);
    for (std::size_t first=0; first<data.size(); first+=2*width)
        std::rotate(result.begin()+first,result.begin()+first+shift,result.begin()+first+2*width);
    return result;
}

PackedWeightImage pack_binding_image(const BinaryBinding& binding,
    std::span<const std::uint8_t> data,
    const ExecutableHardwareConfig& hardware)
{
    if (!binding.pieces.empty()) {
        validate_binding_pieces(binding);
        if (data.size() != binding.byte_size)
            throw std::invalid_argument("output piece data size mismatch");
        PackedWeightImage result;
        std::size_t offset = 0;
        for (const auto& piece : binding.pieces) {
            auto part = pack_binding_image(piece, data.subspan(offset, piece.byte_size), hardware);
            for (auto segment : part.segments) {
                segment.byte_offset += result.data.size();
                result.segments.push_back(segment);
            }
            result.data.insert(result.data.end(), part.data.begin(), part.data.end());
            offset += piece.byte_size;
        }
        // Logical output order need not be DMA order. Adjacent physical rows
        // from different token/head pieces share one C2C burst without an
        // on-chip gather. Keep the binding pieces for logical unpacking, but
        // canonicalize their address image before emitting hardware reads.
        std::sort(result.segments.begin(), result.segments.end(),
            [](const auto& a, const auto& b) {
                return std::tie(a.hemisphere,a.slice,a.base_row)
                    < std::tie(b.hemisphere,b.slice,b.base_row);
            });
        PackedWeightImage ordered;
        ordered.data.reserve(result.data.size());
        for (auto segment : result.segments) {
            const auto bytes = std::uint64_t(segment.vector_count)*hardware.bytes_per_word;
            if (segment.byte_offset > result.data.size() || bytes > result.data.size()-segment.byte_offset)
                throw std::invalid_argument("native output segment exceeds its address image");
            const auto offset = ordered.data.size();
            ordered.data.insert(ordered.data.end(), result.data.begin()+segment.byte_offset,
                result.data.begin()+segment.byte_offset+bytes);
            bool merged = false;
            if (!ordered.segments.empty()) {
                auto& previous = ordered.segments.back();
                if (previous.hemisphere == segment.hemisphere && previous.slice == segment.slice) {
                    const auto end = std::uint64_t(previous.base_row)+previous.vector_count;
                    if (segment.base_row < end)
                        throw std::invalid_argument("overlapping native output pieces");
                    if (segment.base_row == end) {
                        previous.vector_count += segment.vector_count;
                        merged = true;
                    }
                }
            }
            if (!merged) {
                segment.byte_offset = offset;
                ordered.segments.push_back(segment);
            }
        }
        return ordered;
    }
    if(binding.layout == BindingLayout::Fp16MxmBankStripedBlock4PartitionDistributed16) {
        auto physical=binding;
        physical.layout=BindingLayout::Fp16MxmBlock4PartitionDistributed16;
        auto image=pack_binding_image(physical,data,hardware);
        std::vector<PackedWeightSegment> segments;
        for(const auto &segment:image.segments) {
            for(std::uint32_t offset=0;offset<segment.vector_count;) {
                const auto count=std::min<std::uint32_t>(4-(segment.base_row+offset-binding.base_row)%4,segment.vector_count-offset);
                segments.push_back({segment.byte_offset+offset*hardware.bytes_per_word,
                    segment.hemisphere,segment.slice,segment.base_row+offset,count});
                offset+=count;
            }
        }
        // Spread each batch across slices, rather than repeatedly queueing one slice.
        std::sort(segments.begin(),segments.end(),[](const auto&a,const auto&b){
            return std::tie(a.hemisphere,a.base_row,a.slice)<std::tie(b.hemisphere,b.base_row,b.slice);
        });
        image.segments=std::move(segments);return image;
    }

    if ((binding.role == "weight" || binding.role == "bias") && binding.rope_rotary_dim
        && binding.rope_rotary_dim < binding.rope_head_dim) {
        auto physical = binding;
        physical.rope_rotary_dim = 0;
        return pack_binding_image(physical, pack_rope_projection_data(binding, data), hardware);
    }
    if (binding.base_row < 0 || binding.slices.empty()
        || binding.address_stride <= 0
        || data.size() != binding.byte_size)
        throw std::invalid_argument(
            "binding packing requires a valid logical tensor binding");
    if (hardware.bytes_per_word != hw::kPhysicalVectorBytes)
        throw std::invalid_argument(
            "weight packing currently requires 32-byte physical SRAM rows");

    PackedWeightImage packed;
    if (detail::visit_dense_planar_words(binding, hardware,
        [&](auto word, auto offset, auto live, auto bytes, auto size) {
            if (packed.data.empty()) packed.data.resize(size); // zero inactive lanes
            auto* lanes = packed.data.data() + word.byte_offset;
            for (std::size_t i = 0; i < live; ++i)
                lanes[i] = data[offset + i * bytes];
            if (!packed.segments.empty()) {
                auto& last = packed.segments.back();
                if (last.hemisphere == word.hemisphere && last.slice == word.slice &&
                    last.base_row + last.vector_count == word.base_row) {
                    ++last.vector_count;
                    return;
                }
            }
            packed.segments.push_back(word);
        }))
        return packed;

    ImageWriter image(hardware);
    const std::size_t rows = binding.shape.size() == 1
        ? 1 : checked_dimension(binding, 0);
    const std::size_t columns = binding.shape.size() == 1
        ? checked_dimension(binding, 0) : checked_dimension(binding, 1);
    const std::uint32_t base = static_cast<std::uint32_t>(binding.base_row);
    if (binding.layout == BindingLayout::Fp16HemispherePairPlanar
        || binding.layout == BindingLayout::Fp32HemispherePairPlanar) {
        visit_hemisphere_pair_bytes(binding, rows, columns, hardware.bytes_per_word,
            [&](auto offset, auto hemi, auto slice, auto row, auto lane) {
                image.write(hemi, slice, row, lane, data[offset]);
            });
        return image.finish();
    }
    const std::uint32_t stride =
        static_cast<std::uint32_t>(binding.address_stride);

    if (is_nmx2_weight(binding.layout)) {
        auto physical = nmx2_weight_planes(binding, hardware.bytes_per_word);
        return pack_binding_image(physical, convert_nmx2_weights(binding, data, false), hardware);
    }
    if (binding.layout == BindingLayout::Fp16RotatedWordPlanar) {
        auto physical=binding;physical.layout=BindingLayout::Fp16PairPlanar;
        return pack_binding_image(physical,rotate_planar_binding_words(binding,data,hardware.bytes_per_word,false),hardware);
    }
    if (binding.layout == BindingLayout::PackedE2m1SxmColumns ||
        binding.layout == BindingLayout::Ue8m0SxmColumns) {
        const bool quant = binding.layout == BindingLayout::PackedE2m1SxmColumns;
        const std::size_t planes = quant ? hardware.lanes_per_tile/2 : 1;
        if (hardware.bytes_per_word != 32 || hardware.lanes_per_tile != 8 ||
            binding.shape.size()!=2 || rows!=32 || !columns || (quant && columns%16) ||
            binding.slices.size()!=planes || binding.element_type!=BindingElementType::I8 ||
            binding.byte_size!=rows*columns || binding.instruction_count!=columns/planes)
            throw std::invalid_argument("invalid compact FP4 SXM page binding");
        for (std::size_t col=0;col<rows;++col)
            for (std::size_t j=0;j<columns;++j)
                for_each_hemisphere(binding,[&](std::uint16_t side) {
                    image.write(side,binding.slices[j%planes],base+(j/planes)*stride,
                                static_cast<std::uint32_t>(col),data[col*columns+j]);
                });
        return image.finish();
    }

    if (binding.layout == BindingLayout::Fp16PairPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.shape.size() == 2 && binding.slices.size() == 4) {
        const std::size_t width = hardware.bytes_per_word;
        if (width == 0 || stride != 1 || (binding.hemisphere_mask & 3) == 0)
            throw std::invalid_argument("invalid four-slice planar C2C binding");
        const bool dualHemisphere = (binding.hemisphere_mask & 3) == 3;
        const std::uint16_t singleHemisphere =
            (binding.hemisphere_mask & 1) != 0 ? 0 : 1;
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t localMxm =
                    (column % (2 * width)) / width;
                const std::uint16_t hemisphere = dualHemisphere
                    ? static_cast<std::uint16_t>(
                        (column / (2 * width)) % 2)
                    : singleHemisphere;
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        (dualHemisphere ? column / (4 * width)
                                        : column / (2 * width)) * rows + row);
                const std::size_t offset = (row * columns + column) * 2;
                image.write(hemisphere, binding.slices[2 * localMxm],
                    address, static_cast<std::uint32_t>(column % width),
                    data[offset]);
                image.write(hemisphere, binding.slices[2 * localMxm + 1],
                    address, static_cast<std::uint32_t>(column % width),
                    data[offset + 1]);
            }
        return image.finish();
    }

    const bool scalarPlanar =
        binding.layout == BindingLayout::Fp16ScalarBroadcastPlanar
        || binding.layout == BindingLayout::Fp32ScalarBroadcastPlanar;
    const bool packedPlanar = binding.layout == BindingLayout::Fp16PairPlanar
        || binding.layout == BindingLayout::Fp32QuadPlanar;
    const bool tokenPartition = binding.layout == BindingLayout::TokenPartitionPlanar
        || binding.layout == BindingLayout::TokenPartitionEastFirstPlanar;
    const bool eastFirst = binding.layout == BindingLayout::TokenPartitionEastFirstPlanar;
    const bool columnPartition = binding.layout == BindingLayout::ColumnPartitionPlanar;
    if (scalarPlanar || packedPlanar || tokenPartition || columnPartition) {
        const std::size_t width = hardware.bytes_per_word;
        const std::size_t bytes = binding.element_type == BindingElementType::F32 ? 4 : 2;
        if ((bytes == 4 && binding.element_type != BindingElementType::F32)
            || (bytes == 2 && binding.element_type != BindingElementType::F16
                && binding.element_type != BindingElementType::BF16)
            || binding.slices.size() != bytes)
            throw std::invalid_argument("invalid planar C2C binding");
        if (tokenPartition && binding.hemisphere_mask != 3)
            throw std::invalid_argument("token-partitioned planar binding requires both hemispheres");
        const auto half = (rows + 1) / 2;
        const auto halfColumns = (columns + 1) / 2;
        if (columnPartition && (binding.hemisphere_mask != 3 || columns % (2 * width)))
            throw std::invalid_argument("column partition requires two aligned column halves");
        if (rows && columns > data.size() / bytes / rows)
            throw std::invalid_argument("planar binding exceeds input payload");
        // A partition boundary is word aligned. Resolve its SRAM row once,
        // including the final partial word. Broadcast uses a row per scalar.
        const auto step = scalarPlanar ? std::size_t{1} : width;
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; column += step) {
                const auto count = std::min(step, columns - column);
                const auto word = columnPartition ? ((column % halfColumns) / width) * rows + row
                    : tokenPartition ? (column / width) * half + row % half
                    : scalarPlanar ? row * columns + column : (column / width) * rows + row;
                const auto address = base + static_cast<std::uint32_t>(word) * stride;
                const auto offset = (row * columns + column) * bytes;
                for_each_hemisphere(binding, [&](std::uint16_t hemisphere) {
                    if (tokenPartition && hemisphere != ((row < half) != eastFirst ? 1 : 0)) return;
                    if (columnPartition && hemisphere != (column < halfColumns ? 0 : 1)) return;
                    for (std::size_t byte = 0; byte < bytes; ++byte) {
                        auto* plane = image.complete_row(hemisphere, binding.slices[byte], address);
                        if (scalarPlanar) {
                            std::fill_n(plane, width, data[offset + byte]);
                        } else {
                            for (std::size_t lane = 0; lane < count; ++lane)
                                plane[lane] = data[offset + lane * bytes + byte];
                        }
                    }
                });
            }
        return image.finish();
    }
    if (binding.layout == BindingLayout::Fp16DepthwiseKernel4
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 8) {
        if (!rows || columns != 4)
            throw std::invalid_argument("kernel-4 binding requires [channels, 4]");
        const auto blocks = 1 + (rows - 1) / hardware.bytes_per_word;
        for (std::size_t channel = 0; channel < rows; ++channel)
            for (std::size_t tap = 0; tap < 4; ++tap)
                for_each_hemisphere(binding, [&](std::uint16_t hemisphere) {
                    const auto address = base + static_cast<std::uint32_t>(tap * blocks + channel / hardware.bytes_per_word) * stride;
                    for (std::size_t byte = 0; byte < 2; ++byte)
                        image.write(hemisphere, binding.slices[2 * tap + byte], address,
                            static_cast<std::uint32_t>(channel % hardware.bytes_per_word), data[(channel * 4 + tap) * 2 + byte]);
                });
        return image.finish();
    }

    if (binding.layout == BindingLayout::Fp16HeadPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.shape.size() == 3 && binding.slices.size() == 4) {
        const std::size_t tokens = checked_dimension(binding, 0);
        const std::size_t heads = checked_dimension(binding, 1);
        const std::size_t headDim = checked_dimension(binding, 2);
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        if (blockColumns == 0 || tokenRows == 0
            || tokens % tokenRows || headDim % blockColumns
            || hardware.hemispheres == 0)
            throw std::invalid_argument(
                "KV Key cache must have tile-aligned token/head dimensions");
        const std::size_t headBlocks = headDim / blockColumns;
        const std::size_t blocksPerHalf =
            std::max<std::size_t>(1, headBlocks / 2);
        if (headBlocks > 2 * blocksPerHalf)
            throw std::invalid_argument(
                "KV Key cache supports at most two rotary slice groups");
        const bool replicated = binding.role == "state.kv.key";
        for (std::size_t token = 0; token < tokens; ++token)
            for (std::size_t head = 0; head < heads; ++head)
                for (std::uint16_t hemisphere = 0;
                     hemisphere < hardware.hemispheres; ++hemisphere) {
                    const auto owner = static_cast<std::uint16_t>(
                        head % hardware.hemispheres);
                    if (!replicated && hemisphere != owner) continue;
                    if ((binding.hemisphere_mask & (1u << hemisphere)) == 0) {
                        if (hemisphere == owner)
                            throw std::invalid_argument(
                                "KV Key cache head maps to a disabled hemisphere");
                        continue;
                    }
                    for (std::size_t dimension = 0;
                         dimension < headDim; ++dimension) {
                        const std::size_t block = dimension / blockColumns;
                        const std::size_t group = block / blocksPerHalf;
                        const std::size_t within = block % blocksPerHalf;
                        const std::uint32_t address = base
                            + static_cast<std::uint32_t>(
                                (head * blocksPerHalf + within) * tokens
                                + token) * stride;
                        const std::size_t offset =
                            ((token * heads + head) * headDim + dimension) * 2;
                        image.write(hemisphere, binding.slices[group * 2],
                            address,
                            static_cast<std::uint32_t>(
                                dimension % blockColumns),
                            data[offset]);
                        image.write(hemisphere,
                            binding.slices[group * 2 + 1], address,
                            static_cast<std::uint32_t>(
                                dimension % blockColumns),
                            data[offset + 1]);
                    }
                }
        return image.finish();
    }

    if (binding.layout == BindingLayout::Fp16ValueX16
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.shape.size() == 3
        && (binding.slices.size() == 16 || binding.slices.size() == 32)) {
        const std::size_t tokens = checked_dimension(binding, 0);
        const std::size_t heads = checked_dimension(binding, 1);
        const std::size_t headDim = checked_dimension(binding, 2);
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        const std::size_t tileRows = hardware.tile_rows;
        const std::size_t lanesPerTile = hardware.lanes_per_tile;
        const std::size_t slicesPerGroup = 2 * lanesPerTile;
        if (blockColumns == 0 || tokenRows == 0 || tileRows == 0
            || lanesPerTile == 0 || tokenRows != tileRows * lanesPerTile
            || tokens % tokenRows || headDim % blockColumns
            || slicesPerGroup == 0
            || binding.slices.size() % slicesPerGroup != 0
            || hardware.hemispheres == 0)
            throw std::invalid_argument(
                "KV Value cache must have tile-aligned token/head dimensions");
        const std::size_t headBlocks = headDim / blockColumns;
        const std::size_t tokenBlocks = tokens / tokenRows;
        const std::size_t sliceGroups =
            binding.slices.size() / slicesPerGroup;
        for (std::size_t token = 0; token < tokens; ++token)
            for (std::size_t head = 0; head < heads; ++head) {
                const auto hemisphere = static_cast<std::uint16_t>(
                    head % hardware.hemispheres);
                if ((binding.hemisphere_mask & (1u << hemisphere)) == 0)
                    throw std::invalid_argument(
                        "KV Value cache head maps to a disabled hemisphere");
                for (std::size_t dimension = 0;
                     dimension < headDim; ++dimension) {
                    const std::size_t block = dimension / blockColumns;
                    const std::size_t group = block % sliceGroups;
                    const std::uint32_t address = base
                        + static_cast<std::uint32_t>(
                            ((head * headBlocks + block) * tokenBlocks
                                + token / tokenRows) * tileRows
                            + (token % tokenRows) / lanesPerTile) * stride;
                    const std::size_t sliceBase = group * slicesPerGroup
                        + 2 * (token % lanesPerTile);
                    const std::size_t offset =
                        ((token * heads + head) * headDim + dimension) * 2;
                    image.write(hemisphere, binding.slices[sliceBase],
                        address, static_cast<std::uint32_t>(
                                     dimension % blockColumns),
                        data[offset]);
                    image.write(hemisphere, binding.slices[sliceBase + 1],
                        address, static_cast<std::uint32_t>(
                                     dimension % blockColumns),
                        data[offset + 1]);
                }
            }
        return image.finish();
    }

    if ((binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16
            || binding.layout == BindingLayout::Fp16MxmBlock4PartitionDistributed16
            || binding.layout == BindingLayout::Fp16MxmDistributed16
            || binding.layout
                == BindingLayout::Fp16MxmBlock8Distributed16)
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 16) {
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        const std::size_t lanesPerTile = hardware.lanes_per_tile;
        const std::size_t tokenWaves = hardware.tile_rows;
        if (!lanesPerTile || !tokenRows || lanesPerTile > binding.slices.size() / 2)
            throw std::invalid_argument("MXM distributed16 requires two slices per token lane");
        if (binding.shape.size() != 2 || rows == 0 || blockColumns == 0
            || tokenRows != lanesPerTile * tokenWaves
            || columns % blockColumns)
            throw std::invalid_argument(
                "MXM distributed16 binding must have non-zero rows and "
                "physical-vector-aligned columns");
        const std::size_t hidden_blocks = columns / blockColumns;
        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t token_block = row / tokenRows;
            const std::size_t token_wave = (row % tokenRows) / lanesPerTile;
            const std::size_t token_lane = row % lanesPerTile;
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t hidden_block = column / blockColumns;
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        (binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16
                        ? token_block * (hidden_blocks / 2) + (hidden_block / 8) * 4 + hidden_block % 4
                        : token_block * hidden_blocks + hidden_block) * tokenWaves
                        + token_wave) * stride;
                const std::size_t offset = (row * columns + column) * 2;
                const auto write_hemisphere = [&](std::uint16_t hemisphere) {
                    image.write(hemisphere,
                        binding.slices[2 * token_lane], address,
                        static_cast<std::uint32_t>(column % blockColumns),
                        data[offset]);
                    image.write(hemisphere,
                        binding.slices[2 * token_lane + 1], address,
                        static_cast<std::uint32_t>(column % blockColumns),
                        data[offset + 1]);
                };
                if (binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16) {
                    write_hemisphere(static_cast<std::uint16_t>((hidden_block / 4) % 2));
                } else if (binding.layout == BindingLayout::Fp16MxmBlock4PartitionDistributed16) {
                    write_hemisphere(static_cast<std::uint16_t>(1 - (hidden_block / 4) % 2));
                } else if (binding.layout
                    == BindingLayout::Fp16MxmBlock8Distributed16) {
                    const auto hemisphere = static_cast<std::uint16_t>(
                        (hidden_block
                            % (hardware.hemispheres
                                * hardware.mxms_per_hemisphere))
                        / hardware.mxms_per_hemisphere);
                    write_hemisphere(hemisphere);
                } else {
                    for_each_hemisphere(binding, write_hemisphere);
                }
            }
        }
        return image.finish();
    }

    if (binding.layout == BindingLayout::Fp16MxmActivationPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 4) {
        const auto width = hardware.bytes_per_word;
        if (binding.shape.size() != 2 || width == 0 || columns % width)
            throw std::invalid_argument("MXM planar activation requires aligned columns");
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                const auto address = base + static_cast<std::uint32_t>(
                    (column / width) * rows + row) * stride;
                const auto offset = (row * columns + column) * 2;
                for_each_hemisphere(binding, [&](std::uint16_t hemisphere) {
                    for (std::size_t pair = 0; pair < 2; ++pair)
                        for (std::size_t byte = 0; byte < 2; ++byte)
                            image.write(hemisphere, binding.slices[2 * pair + byte],
                                address, static_cast<std::uint32_t>(column % width),
                                data[offset + byte]);
                });
            }
        return image.finish();
    }

    if (binding.layout == BindingLayout::Vector) {
        if (binding.slices.size() != 1 || columns > hardware.bytes_per_word)
            throw std::invalid_argument("unsupported vector weight binding");
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
                for_each_hemisphere(binding, [&](std::uint16_t hemisphere) {
                    image.write(hemisphere, binding.slices[0],
                        base + static_cast<std::uint32_t>(row) * stride,
                        static_cast<std::uint32_t>(column),
                        data[row * columns + column]);
                });
        return image.finish();
    }

    if (binding.layout == BindingLayout::Fp16VxmDistributed16
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 16) {
        if (columns % 32 != 0 || (binding.shape.size() != 1 && rows % 32))
            throw std::invalid_argument(
                "VXM distributed16 weight must be 32-aligned");
        const std::size_t hidden_blocks = columns / 32;
        const std::size_t stored_rows = binding.shape.size() == 1 ? 32 : rows;
        for (std::size_t row = 0; row < stored_rows; ++row) {
            const std::size_t logical_row = binding.shape.size() == 1 ? 0 : row;
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t hidden_block = column / 32;
                const std::size_t feature_wave = (column % 32) / 8;
                const std::size_t feature_lane = column % 8;
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        ((row / 32) * hidden_blocks + hidden_block) * 4
                        + feature_wave) * stride;
                const std::size_t offset =
                    (logical_row * columns + column) * 2;
                for_each_hemisphere(binding,
                    [&](std::uint16_t hemisphere) {
                        image.write(hemisphere,
                            binding.slices[2 * feature_lane], address,
                            static_cast<std::uint32_t>(row % 32), data[offset]);
                        image.write(hemisphere,
                            binding.slices[2 * feature_lane + 1], address,
                            static_cast<std::uint32_t>(row % 32),
                            data[offset + 1]);
                    });
            }
        }
        return image.finish();
    }
    if (binding.layout == BindingLayout::Fp16VxmRowParallel8
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 16) {
        if (binding.shape.size() != 1)
            throw std::invalid_argument(
                "resident VXM row-parallel binding must be a vector");
        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t offset = column * 2;
            const std::uint32_t address = base
                + static_cast<std::uint32_t>(column) * stride;
            for_each_hemisphere(binding,
                [&](std::uint16_t hemisphere) {
                    for (std::size_t pair = 0; pair < 8; ++pair) {
                        for (std::size_t lane = 0; lane < 32; ++lane) {
                            image.write(hemisphere,
                                binding.slices[2 * pair], address,
                                static_cast<std::uint32_t>(lane),
                                data[offset]);
                            image.write(hemisphere,
                                binding.slices[2 * pair + 1], address,
                                static_cast<std::uint32_t>(lane),
                                data[offset + 1]);
                        }
                    }
                });
        }
        return image.finish();
    }
    if (binding.layout == BindingLayout::Fp16VxmGammaBroadcast
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && (!binding.slices.empty() && binding.slices.size() % 2 == 0)) {
        if (binding.shape.size() != 1)
            throw std::invalid_argument(
                "VXM gamma broadcast weight must be a vector");
        const std::size_t segmentRows = binding.instruction_count > 0
            ? binding.instruction_count : hardware.sram_depth_rows;
        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t offset = column * 2;
            const std::size_t segment = column / segmentRows;
            const std::uint32_t address = base
                + static_cast<std::uint32_t>(column % segmentRows)
                    * stride;
            if (2 * segment + 1 >= binding.slices.size())
                throw std::invalid_argument(
                    "segmented gamma exceeds binding slices");
            for_each_hemisphere(binding,
                [&](std::uint16_t hemisphere) {
                    for (std::size_t lane = 0;
                         lane < hardware.bytes_per_word; ++lane) {
                        image.write(hemisphere, binding.slices[2 * segment], address,
                            static_cast<std::uint32_t>(lane), data[offset]);
                        image.write(hemisphere, binding.slices[2 * segment + 1], address,
                            static_cast<std::uint32_t>(lane),
                            data[offset + 1]);
                    }
                });
        }
        return image.finish();
    }
    if (binding.layout == BindingLayout::Fp16ProjectionBiasX4
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && (binding.slices.size() == 4 || binding.slices.size() == 8)) {
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t pairs = binding.slices.size() / 2;
        if (binding.shape.size() != 1 || blockColumns == 0
            || columns % blockColumns != 0)
            throw std::invalid_argument(
                "projection bias requires a physical-row-aligned vector");
        for (std::size_t column = 0; column < columns; ++column) {
            const std::size_t block = column / blockColumns;
            const std::size_t pair = (block / 2) % pairs;
            const std::uint32_t address = base
                + static_cast<std::uint32_t>(
                    (block / (2 * pairs)) * 2 + block % 2) * stride;
            const std::size_t offset = column * 2;
            for_each_hemisphere(binding,
                [&](std::uint16_t hemisphere) {
                    image.write(hemisphere, binding.slices[2 * pair],
                        address, static_cast<std::uint32_t>(column % blockColumns),
                        data[offset]);
                    image.write(hemisphere, binding.slices[2 * pair + 1],
                        address, static_cast<std::uint32_t>(column % blockColumns),
                        data[offset + 1]);
                });
        }
        return image.finish();
    }

    const auto write_i8 = [&](std::size_t k, std::size_t n,
                              std::uint16_t hemisphere,
                              std::size_t slice_index,
                              std::uint32_t address) {
        image.write(hemisphere, binding.slices.at(slice_index), address,
            static_cast<std::uint32_t>(k % 32), data[k * columns + n]);
    };
    if (binding.layout == BindingLayout::W8A16Native4Weight
        && binding.element_type == BindingElementType::I8
        && binding.slices.size() == 32) {
        if (rows % 32 || columns % 64)
            throw std::invalid_argument(
                "Native4 weight must be K32/N64 aligned");
        const std::size_t reductions = rows / 32;
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = 0; n < columns; ++n) {
                const std::uint16_t hemisphere =
                    static_cast<std::uint16_t>((n / 32) % 2);
                const std::size_t localWave = n / 64;
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        localWave * reductions + k / 32) * stride;
                write_i8(k, n, hemisphere, n % 32, address);
            }
        return image.finish();
    }
    if ((binding.layout == BindingLayout::W8A16MxmWeightStriped
            || binding.layout == BindingLayout::W8A16MxmWeightWaveStriped)
        && binding.element_type == BindingElementType::I8
        && binding.slices.size() == 8) {
        const auto tile = hardware.mxm_rows;
        if (!tile || tile != hardware.bytes_per_word || tile % 8 || rows % tile)
            throw std::invalid_argument("invalid striped MXM K geometry");
        const bool wave = binding.layout == BindingLayout::W8A16MxmWeightWaveStriped;
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = 0; n < columns; ++n) {
                const auto pos = striped_weight_position(k, n, tile, rows / tile, wave);
                image.write(pos.hemisphere, binding.slices[pos.stripe], base + pos.row * stride,
                    pos.lane, data[k * columns + n]);
            }
        return image.finish();
    }

    if (binding.layout == BindingLayout::W8A16MxmWeightReplicated
        && binding.element_type == BindingElementType::I8
        && binding.slices.size() == 8) {
        if (rows % 32 || columns % 32)
            throw std::invalid_argument(
                "replicated W8A16 weight must be K32/N32 aligned");
        const std::size_t reduction_blocks = rows / 32;
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = 0; n < columns; ++n) {
                const std::size_t local = n % 32;
                const std::size_t pulse = 3 - local / 8;
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        ((n / 32) * reduction_blocks + k / 32) * 4
                        + pulse) * stride;
                for (std::uint16_t hemisphere = 0;
                     hemisphere < hardware.hemispheres; ++hemisphere)
                    write_i8(k, n, hemisphere, local % 8, address);
            }
        return image.finish();
    }

    if (binding.layout == BindingLayout::W8A16AttentionWeightStriped
        && binding.element_type == BindingElementType::I8
        && binding.slices.size() == 8) {
        const std::size_t tile = hardware.mxm_rows;
        if ((tile != 16 && tile != 32)
            || hardware.bytes_per_word != tile
            || rows % tile || columns % (2 * tile))
            throw std::invalid_argument(
                "attention weight must align to K tile and N hemisphere-pair");
        // A resident tail may populate only one hemisphere pair, as the
        // compiler's QKV schedule does. Pack exactly its logical columns;
        // the address formula already keeps the unused half-wave untouched.
        const std::size_t reduction_blocks = rows / tile;
        const std::size_t slotRows = tile / 8;
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = 0; n < columns; ++n) {
                const std::size_t local = n % tile;
                const std::size_t pulse = slotRows - 1 - local / 8;
                const std::uint16_t hemisphere =
                    static_cast<std::uint16_t>((n / (2 * tile)) % 2);
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        ((n / (4 * tile)) * reduction_blocks + k / tile)
                            * (2 * slotRows)
                        + ((n % (2 * tile)) / tile) * slotRows
                        + pulse) * stride;
                image.write(hemisphere, binding.slices.at(local % 8),
                    address, static_cast<std::uint32_t>(k % tile),
                    data[k * columns + n]);
            }
        return image.finish();
    }

    if (binding.layout == BindingLayout::W8A16Block8WeightWaveStriped
        && binding.element_type == BindingElementType::I8
        && binding.slices.size() == hardware.mxms_per_hemisphere * 8) {
        const std::size_t columns_per_hemisphere =
            hardware.mxms_per_hemisphere * 32;
        const std::size_t columns_per_wave =
            hardware.hemispheres * columns_per_hemisphere;
        if (rows % 32 || columns % columns_per_wave)
            throw std::invalid_argument(
                "Block8 weight must align to the physical MXM wave");
        const std::size_t reduction_blocks = rows / 32;
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = 0; n < columns; ++n) {
                const std::size_t local = n % 32;
                const std::size_t local_mxm =
                    (n % columns_per_hemisphere) / 32;
                const std::uint16_t hemisphere =
                    static_cast<std::uint16_t>(
                        (n / columns_per_hemisphere) % hardware.hemispheres);
                const std::uint32_t address = base
                    + static_cast<std::uint32_t>(
                        ((n / columns_per_wave) * reduction_blocks + k / 32)
                            * 4
                        + 3 - local / 8) * stride;
                write_i8(k, n, hemisphere,
                    local_mxm * 8 + local % 8, address);
            }
        return image.finish();
    }

    throw std::invalid_argument(
        "offline C2C packing does not support this binding layout");
}

std::map<std::uint16_t, BinaryBinding> validated_native_output_banks(const BinaryBinding& binding,
    const ExecutableHardwareConfig& hardware)
{
    if (binding.access != BindingAccess::Output || binding.pieces.empty())
        throw std::invalid_argument("native pieces require an output binding");
    std::uint64_t bytes = 0;
    std::map<std::uint16_t, BinaryBinding> banks;
    for (const auto& piece : binding.pieces) {
        if (!piece.pieces.empty() || piece.element_type != binding.element_type ||
            piece.paged_weight || piece.byte_size == 0 ||
            piece.byte_size > binding.byte_size - bytes ||
            piece.bank >= hardware.banks_per_slice)
            throw std::invalid_argument("invalid native output binding piece");
        bytes += piece.byte_size;
        auto [it, inserted] = banks.try_emplace(piece.bank, binding);
        auto& group = it->second;
        if (inserted) {
            group.bank = piece.bank;
            group.byte_size = 0;
            group.pieces.clear();
        }
        group.pieces.push_back(piece);
        group.byte_size += piece.byte_size;
    }
    if (bytes != binding.byte_size)
        throw std::invalid_argument("native pieces must cover the complete output");
    for (const auto& [bank, group] : banks)
        pack_binding_image(group, std::vector<std::uint8_t>(group.byte_size), hardware);
    return banks;
}

void validate_native_output_pieces(const BinaryBinding& binding,
    const ExecutableHardwareConfig& hardware)
{
    validated_native_output_banks(binding, hardware);
}

PackedWeightImage pack_weight_binding(const BinaryBinding& binding,
    std::span<const std::uint8_t> data,
    const ExecutableHardwareConfig& hardware)
{
    if (binding.role != "weight")
        throw std::invalid_argument(
            "weight packing requires a weight-role binding");
    return pack_binding_image(binding, data, hardware);
}

std::vector<std::uint8_t> unpack_binding_image(
    const BinaryBinding& binding, const PackedWeightImage& image,
    const ExecutableHardwareConfig& hardware)
{
    if (!binding.pieces.empty()) {
        validate_binding_pieces(binding);
        std::vector<std::uint8_t> result;
        result.reserve(binding.byte_size);
        for (const auto& piece : binding.pieces) {
            auto data = unpack_binding_image(piece, image, hardware);
            result.insert(result.end(), data.begin(), data.end());
        }
        return result;
    }
    if (is_nmx2_weight(binding.layout)) {
        auto physical = nmx2_weight_planes(binding, hardware.bytes_per_word);
        return convert_nmx2_weights(binding, unpack_binding_image(physical, image, hardware), true);
    }
    if (binding.layout == BindingLayout::Fp16RotatedWordPlanar) {
        auto physical=binding;physical.layout=BindingLayout::Fp16PairPlanar;
        return rotate_planar_binding_words(binding,unpack_binding_image(physical,image,hardware),hardware.bytes_per_word,true);
    }
    if(binding.layout == BindingLayout::Fp16MxmBankStripedBlock4PartitionDistributed16) {
        auto physical=binding;physical.layout=BindingLayout::Fp16MxmBlock4PartitionDistributed16;
        return unpack_binding_image(physical,image,hardware);
    }

    const bool singleVector = binding.layout == BindingLayout::Vector && binding.shape.size() == 1;
    if (binding.base_row < 0
        || (!singleVector && binding.shape.size() != 2 && binding.shape.size() != 3)
        || binding.slices.empty()
        || hardware.bytes_per_word != hw::kPhysicalVectorBytes)
        throw std::invalid_argument(
            "binding unpacking requires a valid physical matrix binding");
    const auto read_span = [&](std::uint16_t hemisphere, std::uint16_t slice,
                               std::uint32_t row, std::uint32_t column,
                               std::size_t count) -> const std::uint8_t* {
        if (column >= hardware.bytes_per_word || count > hardware.bytes_per_word - column)
            throw std::out_of_range(
                "binding image column is outside one SRAM row");
        for (const PackedWeightSegment& segment : image.segments) {
            if (segment.hemisphere != hemisphere || segment.slice != slice
                || row < segment.base_row
                || row >= segment.base_row + segment.vector_count)
                continue;
            const std::uint64_t offset = segment.byte_offset
                + static_cast<std::uint64_t>(row - segment.base_row)
                    * hardware.bytes_per_word
                + column;
            if (offset >= image.data.size() || count > image.data.size() - offset)
                throw std::out_of_range(
                    "binding image segment exceeds its payload");
            return image.data.data() + static_cast<std::size_t>(offset);
        }
        throw std::out_of_range(
            "binding image does not contain a required SRAM row");
    };
    const auto read = [&](std::uint16_t hemisphere, std::uint16_t slice,
                          std::uint32_t row, std::uint32_t column) {
        return *read_span(hemisphere, slice, row, column, 1);
    };

    const std::size_t rows = singleVector ? 1 : checked_dimension(binding, 0);
    const std::size_t columns = checked_dimension(binding, singleVector ? 0 : 1);
    if (binding.layout == BindingLayout::Vector) {
        if (binding.element_type != BindingElementType::I8 || binding.shape.size() > 2
            || binding.slices.size() != 1 || !columns || columns > hardware.bytes_per_word
            || !(binding.hemisphere_mask & 3) || rows != binding.byte_size / columns
            || binding.byte_size % columns)
            throw std::invalid_argument("invalid byte-vector C2C output binding");
        const std::uint16_t side = binding.hemisphere_mask & 1 ? 0 : 1;
        std::vector<std::uint8_t> result(binding.byte_size);
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t lane = 0; lane < columns; ++lane)
                result[row * columns + lane] = read(side, binding.slices[0],
                    binding.base_row + row * binding.address_stride, lane);
        return result;
    }
    if (binding.layout == BindingLayout::Fp16HemispherePairPlanar
        || binding.layout == BindingLayout::Fp32HemispherePairPlanar) {
        std::vector<std::uint8_t> result(binding.byte_size);
        visit_hemisphere_pair_bytes(binding, rows, columns, hardware.bytes_per_word,
            [&](auto offset, auto hemi, auto slice, auto row, auto lane) {
                result[offset] = read(hemi, slice, row, lane);
            });
        return result;
    }
    if (binding.layout == BindingLayout::Fp16PairPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 4) {
        const std::size_t width = hardware.bytes_per_word;
        if (width == 0 || binding.address_stride != 1
            || (binding.hemisphere_mask & 3) == 0)
            throw std::invalid_argument(
                "invalid four-slice planar C2C output binding");
        const bool dualHemisphere = (binding.hemisphere_mask & 3) == 3;
        const std::uint16_t singleHemisphere =
            (binding.hemisphere_mask & 1) != 0 ? 0 : 1;
        std::vector<std::uint8_t> result(
            static_cast<std::size_t>(binding.byte_size));
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t localMxm =
                    (column % (2 * width)) / width;
                const std::uint16_t hemisphere = dualHemisphere
                    ? static_cast<std::uint16_t>(
                        (column / (2 * width)) % 2)
                    : singleHemisphere;
                const std::uint32_t address =
                    static_cast<std::uint32_t>(binding.base_row)
                    + static_cast<std::uint32_t>(
                        (dualHemisphere ? column / (4 * width)
                                        : column / (2 * width)) * rows + row);
                const std::size_t offset = (row * columns + column) * 2;
                result[offset] = read(hemisphere,
                    binding.slices[2 * localMxm], address,
                    static_cast<std::uint32_t>(column % width));
                result[offset + 1] = read(hemisphere,
                    binding.slices[2 * localMxm + 1], address,
                    static_cast<std::uint32_t>(column % width));
            }
        return result;
    }
    const bool scalarPlanar =
        binding.layout == BindingLayout::Fp16ScalarBroadcastPlanar
        || binding.layout == BindingLayout::Fp32ScalarBroadcastPlanar;
    const bool packedPlanar = binding.layout == BindingLayout::Fp16PairPlanar
        || binding.layout == BindingLayout::Fp32QuadPlanar;
    const bool tokenPartition = binding.layout == BindingLayout::TokenPartitionPlanar
        || binding.layout == BindingLayout::TokenPartitionEastFirstPlanar;
    const bool eastFirst = binding.layout == BindingLayout::TokenPartitionEastFirstPlanar;
    const bool columnPartition = binding.layout == BindingLayout::ColumnPartitionPlanar;
    if (scalarPlanar || packedPlanar || tokenPartition || columnPartition) {
        const std::size_t width = hardware.bytes_per_word;
        const std::size_t bytes = binding.element_type == BindingElementType::F32 ? 4 : 2;
        if (binding.slices.size() != bytes || binding.address_stride <= 0)
            throw std::invalid_argument("invalid planar C2C output binding");
        std::uint16_t hemisphere = 0;
        while (hemisphere < hardware.hemispheres
            && !(binding.hemisphere_mask & (1u << hemisphere))) ++hemisphere;
        if (hemisphere == hardware.hemispheres)
            throw std::invalid_argument("planar binding has no enabled hemisphere");
        std::vector<std::uint8_t> result(static_cast<std::size_t>(binding.byte_size));
        if (tokenPartition && binding.hemisphere_mask != 3)
            throw std::invalid_argument("token-partitioned planar binding requires both hemispheres");
        const auto half = (rows + 1) / 2;
        const auto halfColumns = (columns + 1) / 2;
        if (columnPartition && (binding.hemisphere_mask != 3 || columns % (2 * width)))
            throw std::invalid_argument("column partition requires two aligned column halves");
        if (rows && columns > result.size() / bytes / rows)
            throw std::invalid_argument("planar binding exceeds output payload");
        // A partition boundary is word aligned. Resolve its SRAM row once,
        // including the final partial word. Broadcast uses a row per scalar.
        const auto step = scalarPlanar ? std::size_t{1} : width;
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; column += step) {
                const auto count = std::min(step, columns - column);
                const auto word = columnPartition ? ((column % halfColumns) / width) * rows + row
                    : tokenPartition ? (column / width) * half + row % half
                    : scalarPlanar ? row * columns + column : (column / width) * rows + row;
                const auto address = static_cast<std::uint32_t>(binding.base_row)
                    + static_cast<std::uint32_t>(word) * static_cast<std::uint32_t>(binding.address_stride);
                const auto side = columnPartition ? (column < halfColumns ? 0 : 1)
                    : tokenPartition ? ((row < half) != eastFirst ? 1 : 0) : hemisphere;
                const auto offset = (row * columns + column) * bytes;
                for (std::size_t byte = 0; byte < bytes; ++byte) {
                    const auto* plane = read_span(side, binding.slices[byte], address, 0, count);
                    for (std::size_t lane = 0; lane < count; ++lane)
                        result[offset + lane * bytes + byte] = plane[lane];
                }
            }
        return result;
    }
    if (binding.layout == BindingLayout::Fp16HeadPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.shape.size() == 3 && binding.slices.size() == 4) {
        const std::size_t tokens = checked_dimension(binding, 0);
        const std::size_t heads = checked_dimension(binding, 1);
        const std::size_t headDim = checked_dimension(binding, 2);
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        if (blockColumns == 0 || tokenRows == 0
            || tokens % tokenRows || headDim % blockColumns
            || hardware.hemispheres == 0)
            throw std::invalid_argument(
                "KV Key cache must have tile-aligned token/head dimensions");
        const std::size_t headBlocks = headDim / blockColumns;
        const std::size_t blocksPerHalf =
            std::max<std::size_t>(1, headBlocks / 2);
        std::vector<std::uint8_t> result(
            static_cast<std::size_t>(binding.byte_size));
        for (std::size_t token = 0; token < tokens; ++token)
            for (std::size_t head = 0; head < heads; ++head) {
                const auto hemisphere = static_cast<std::uint16_t>(
                    head % hardware.hemispheres);
                for (std::size_t dimension = 0;
                     dimension < headDim; ++dimension) {
                    const std::size_t block = dimension / blockColumns;
                    const std::size_t group = block / blocksPerHalf;
                    const std::size_t within = block % blocksPerHalf;
                    const std::uint32_t address =
                        static_cast<std::uint32_t>(binding.base_row)
                        + static_cast<std::uint32_t>(
                            (head * blocksPerHalf + within) * tokens
                            + token) * static_cast<std::uint32_t>(
                                binding.address_stride);
                    const std::size_t offset =
                        ((token * heads + head) * headDim + dimension) * 2;
                    result[offset] = read(hemisphere,
                        binding.slices[group * 2], address,
                        static_cast<std::uint32_t>(
                            dimension % blockColumns));
                    result[offset + 1] = read(hemisphere,
                        binding.slices[group * 2 + 1], address,
                        static_cast<std::uint32_t>(
                            dimension % blockColumns));
                }
            }
        return result;
    }

    if (binding.layout == BindingLayout::Fp16ValueX16
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.shape.size() == 3
        && (binding.slices.size() == 16 || binding.slices.size() == 32)) {
        const std::size_t tokens = checked_dimension(binding, 0);
        const std::size_t heads = checked_dimension(binding, 1);
        const std::size_t headDim = checked_dimension(binding, 2);
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        const std::size_t tileRows = hardware.tile_rows;
        const std::size_t lanesPerTile = hardware.lanes_per_tile;
        const std::size_t slicesPerGroup = 2 * lanesPerTile;
        if (blockColumns == 0 || tokenRows == 0 || tileRows == 0
            || lanesPerTile == 0 || tokenRows != tileRows * lanesPerTile
            || tokens % tokenRows || headDim % blockColumns
            || slicesPerGroup == 0
            || binding.slices.size() % slicesPerGroup != 0
            || hardware.hemispheres == 0)
            throw std::invalid_argument(
                "KV Value cache must have tile-aligned token/head dimensions");
        const std::size_t headBlocks = headDim / blockColumns;
        const std::size_t tokenBlocks = tokens / tokenRows;
        const std::size_t sliceGroups =
            binding.slices.size() / slicesPerGroup;
        std::vector<std::uint8_t> result(
            static_cast<std::size_t>(binding.byte_size));
        for (std::size_t token = 0; token < tokens; ++token)
            for (std::size_t head = 0; head < heads; ++head) {
                const auto hemisphere = static_cast<std::uint16_t>(
                    head % hardware.hemispheres);
                for (std::size_t dimension = 0;
                     dimension < headDim; ++dimension) {
                    const std::size_t block = dimension / blockColumns;
                    const std::size_t group = block % sliceGroups;
                    const std::uint32_t address =
                        static_cast<std::uint32_t>(binding.base_row)
                        + static_cast<std::uint32_t>(
                            ((head * headBlocks + block) * tokenBlocks
                                + token / tokenRows) * tileRows
                            + (token % tokenRows) / lanesPerTile)
                            * static_cast<std::uint32_t>(
                                binding.address_stride);
                    const std::size_t sliceBase = group * slicesPerGroup
                        + 2 * (token % lanesPerTile);
                    const std::size_t offset =
                        ((token * heads + head) * headDim + dimension) * 2;
                    result[offset] = read(hemisphere,
                        binding.slices[sliceBase], address,
                        static_cast<std::uint32_t>(
                            dimension % blockColumns));
                    result[offset + 1] = read(hemisphere,
                        binding.slices[sliceBase + 1], address,
                        static_cast<std::uint32_t>(
                            dimension % blockColumns));
                }
            }
        return result;
    }
    if (binding.layout == BindingLayout::Fp16VxmDistributed16
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 16) {
        if (rows == 0 || rows % 32 || columns == 0 || columns % 32
            || binding.address_stride <= 0 || hardware.bytes_per_word != 32)
            throw std::invalid_argument("VXM distributed16 output must be 32-aligned");
        std::uint16_t hemisphere = 0;
        while (hemisphere < hardware.hemispheres
            && !(binding.hemisphere_mask & (1u << hemisphere))) ++hemisphere;
        if (hemisphere == hardware.hemispheres)
            throw std::invalid_argument("VXM output has no enabled hemisphere");
        std::vector<std::uint8_t> result(static_cast<std::size_t>(binding.byte_size));
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                const auto word = ((row / 32) * (columns / 32) + column / 32) * 4
                    + (column % 32) / 8;
                const auto address = static_cast<std::uint32_t>(binding.base_row)
                    + static_cast<std::uint32_t>(word * binding.address_stride);
                for (std::size_t byte = 0; byte < 2; ++byte)
                    result[(row * columns + column) * 2 + byte] = read(hemisphere,
                        binding.slices[2 * (column % 8) + byte], address,
                        static_cast<std::uint32_t>(row % 32));
            }
        return result;
    }
    if ((binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16
            || binding.layout == BindingLayout::Fp16MxmBlock4PartitionDistributed16
            || binding.layout == BindingLayout::Fp16MxmDistributed16
            || binding.layout
                == BindingLayout::Fp16MxmBlock8Distributed16)
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 16) {
        const std::size_t blockColumns = hardware.bytes_per_word;
        const std::size_t tokenRows = hardware.mxm_rows;
        const std::size_t lanesPerTile = hardware.lanes_per_tile;
        const std::size_t tokenWaves = hardware.tile_rows;
        if (!lanesPerTile || !tokenRows || lanesPerTile > binding.slices.size() / 2)
            throw std::invalid_argument("MXM distributed16 requires two slices per token lane");
        if (rows == 0 || blockColumns == 0
            || tokenRows != lanesPerTile * tokenWaves
            || columns % blockColumns)
            throw std::invalid_argument(
                "MXM distributed16 binding must have non-zero rows and "
                "physical-vector-aligned columns");
        std::vector<std::uint8_t> result(
            static_cast<std::size_t>(binding.byte_size));
        const std::size_t hidden_blocks = columns / blockColumns;
        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t token_block = row / tokenRows;
            const std::size_t token_wave = (row % tokenRows) / lanesPerTile;
            const std::size_t token_lane = row % lanesPerTile;
            for (std::size_t column = 0; column < columns; ++column) {
                const std::size_t hidden_block = column / blockColumns;
                const std::uint32_t address =
                    static_cast<std::uint32_t>(binding.base_row)
                    + static_cast<std::uint32_t>(
                        (binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16
                        ? token_block * (hidden_blocks / 2) + (hidden_block / 8) * 4 + hidden_block % 4
                        : token_block * hidden_blocks + hidden_block) * tokenWaves
                        + token_wave)
                        * static_cast<std::uint32_t>(
                            binding.address_stride);
                std::uint16_t hemisphere = 0;
                if (binding.layout == BindingLayout::Fp16MxmCompactBlock4PartitionDistributed16) {
                    hemisphere = static_cast<std::uint16_t>((hidden_block / 4) % 2);
                } else if (binding.layout == BindingLayout::Fp16MxmBlock4PartitionDistributed16) {
                    hemisphere = static_cast<std::uint16_t>(1 - (hidden_block / 4) % 2);
                } else if (binding.layout
                    == BindingLayout::Fp16MxmBlock8Distributed16) {
                    hemisphere = static_cast<std::uint16_t>(
                        (hidden_block
                            % (hardware.hemispheres
                                * hardware.mxms_per_hemisphere))
                        / hardware.mxms_per_hemisphere);
                } else if ((binding.hemisphere_mask & 1u) == 0) {
                    hemisphere = 1;
                }
                const auto lane = static_cast<std::uint32_t>(column % blockColumns);
                const std::size_t offset = (row * columns + column) * 2;
                result[offset] = read(hemisphere,
                    binding.slices[2 * token_lane], address, lane);
                result[offset + 1] = read(hemisphere,
                    binding.slices[2 * token_lane + 1], address, lane);
            }
        }
        return result;
    }

    if (binding.layout == BindingLayout::Fp16MxmActivationPlanar
        && (binding.element_type == BindingElementType::F16
            || binding.element_type == BindingElementType::BF16)
        && binding.slices.size() == 4) {
        const auto width = hardware.bytes_per_word;
        if (binding.shape.size() != 2 || width == 0 || columns % width
            || binding.address_stride <= 0)
            throw std::invalid_argument("MXM planar activation requires aligned columns");
        std::uint16_t hemisphere = 0;
        while (hemisphere < hardware.hemispheres
            && !(binding.hemisphere_mask & (1u << hemisphere))) ++hemisphere;
        if (hemisphere == hardware.hemispheres)
            throw std::invalid_argument("MXM activation has no enabled hemisphere");
        std::vector<std::uint8_t> result(static_cast<std::size_t>(binding.byte_size));
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column) {
                const auto address = static_cast<std::uint32_t>(binding.base_row
                    + ((column / width) * rows + row) * binding.address_stride);
                for (std::size_t byte = 0; byte < 2; ++byte)
                    result[(row * columns + column) * 2 + byte] = read(hemisphere,
                        binding.slices[byte], address, static_cast<std::uint32_t>(column % width));
            }
        return result;
    }
    throw std::invalid_argument(
        "offline C2C unpacking does not support this binding layout");
}

std::uint64_t indexed_weight_address(std::uint64_t base, std::uint64_t offset,
    std::uint32_t rows, std::uint32_t row)
{
    constexpr std::uint64_t stripe=512;
    if (!rows || rows >= (1u<<31) || row>=rows || base%stripe)
        throw std::invalid_argument("invalid indexed weight catalog");
    const auto within=offset%stripe;
    const auto room=(UINT64_MAX-base)/stripe;
    if (room<row || offset/stripe>(room-row)/rows)
        throw std::overflow_error("indexed weight catalog address overflow");
    const auto start=base+(offset/stripe*rows+row)*stripe;
    if (within>UINT64_MAX-start)
        throw std::overflow_error("indexed weight stripe address overflow");
    return start+within;
}

PackedWeightImage pack_weight_binding_page(const BinaryBinding& binding,
    std::uint32_t page_index,
    std::span<const std::uint8_t> data,
    const ExecutableHardwareConfig& hardware)
{
    if (is_nmx2_weight(binding.layout)) {
        if (!binding.paged_weight) throw std::invalid_argument("expected a paged NMX2 weight");
        const auto physical = nmx2_weight_planes(binding, hardware.bytes_per_word, page_index);
        const auto placement = resolve_weight_page_placement(binding, page_index);
        auto dataPage = convert_nmx2_weights(binding, data, false, page_index);
        if (!striped_nmx2_page(binding, placement))
            return pack_binding_image(physical, dataPage, hardware);
        const auto parts = nmx2_page_partition(binding, placement);
        PackedWeightImage image;
        image.data = std::move(dataPage);
        for (std::uint32_t i = 0; i < parts.size(); ++i)
            image.segments.push_back({std::uint64_t(parts.begin(i)) * hardware.bytes_per_word,
                static_cast<std::uint16_t>(Hemisphere::West), binding.page_storage_slices[placement.slice_group_base + i],
                0, parts.rows(i)});
        return image;
    }
    if (binding.role == "prefetch.input") {
        if (!binding.paged_weight || binding.page_count != 1 || page_index != 0)
            throw std::invalid_argument("prefetched input must describe one complete physical image");
        auto physical = binding;
        physical.paged_weight = false;
        return pack_binding_image(physical, data, hardware);
    }
    if (binding.rope_rotary_dim && binding.rope_rotary_dim < binding.rope_head_dim) {
        auto physical = binding;
        physical.rope_rotary_dim = 0;
        return pack_weight_binding_page(physical, page_index,
            pack_rope_projection_data(binding, data), hardware);
    }
    if (binding.layout == BindingLayout::W8A16Native4Weight) {
        const std::size_t reductionWidth = hardware.mxm_rows;
        const std::size_t hemisphereColumns = hardware.mxm_columns;
        const std::size_t waveColumns = 2 * hemisphereColumns;
        if (!binding.paged_weight || binding.role != "weight"
            || binding.element_type != BindingElementType::I8
            || binding.shape.size() != 2 || data.size() != binding.byte_size
            || reductionWidth == 0 || hemisphereColumns == 0
            || binding.slices.size() != hemisphereColumns
            || binding.page_storage_slices.size() < hemisphereColumns
            || page_index >= binding.page_count
            || binding.page_granularity == 0
            || binding.base_row < 0 || binding.address_stride == 0)
            throw std::invalid_argument(
                "invalid paged Native4 weight binding");
        const std::size_t rows = checked_dimension(binding, 0);
        const std::size_t columns = checked_dimension(binding, 1);
        if (rows % reductionWidth || columns % waveColumns)
            throw std::invalid_argument(
                "paged Native4 weight must align to the MXM geometry");
        const auto placement = resolve_weight_page_placement(
            binding, page_index);
        const std::size_t reductions = rows / reductionWidth;
        const std::size_t totalWaves = columns / waveColumns;
        const std::size_t wavesPerPage = binding.page_count == 1
            ? totalWaves : static_cast<std::size_t>(binding.page_granularity);
        const std::size_t firstWave =
            static_cast<std::size_t>(page_index) * wavesPerPage;
        if (firstWave >= totalWaves)
            throw std::invalid_argument(
                "paged Native4 weight page has no output waves");
        const std::size_t localWaves = std::min(
            wavesPerPage, totalWaves - firstWave);
        if (placement.row_count < localWaves * reductions
            || static_cast<std::uint64_t>(binding.base_row)
                    + (placement.base_row + localWaves * reductions - 1)
                        * static_cast<std::uint64_t>(binding.address_stride)
                >= hardware.sram_depth_rows)
            throw std::invalid_argument(
                "paged Native4 weight exceeds SRAM residency");
        ImageWriter image(hardware);
        for (std::size_t k = 0; k < rows; ++k)
            for (std::size_t n = firstWave * waveColumns;
                 n < (firstWave + localWaves) * waveColumns; ++n) {
                const std::uint16_t hemisphere =
                    static_cast<std::uint16_t>((n / hemisphereColumns) % 2);
                const std::size_t localWave = n / waveColumns - firstWave;
                const auto address = static_cast<std::uint32_t>(
                    binding.base_row + placement.base_row
                    + (localWave * reductions + k / reductionWidth)
                        * binding.address_stride);
                image.write(hemisphere,
                    binding.page_storage_slices[n % hemisphereColumns], address,
                    static_cast<std::uint32_t>(k % reductionWidth),
                    data[k * columns + n]);
            }
        return image.finish();
    }
    if (!binding.paged_weight || binding.role != "weight"
        || binding.element_type != BindingElementType::I8
        || (binding.layout != BindingLayout::W8A16MxmWeightWaveStriped
            && binding.layout != BindingLayout::W8A16MxmWeightWaveSplitDense
            && binding.layout != BindingLayout::W8A16MxmWeightStriped
            && binding.layout != BindingLayout::W8A16MxmWeightPaired
            && binding.layout != BindingLayout::W8A16MxmWeightReplicated
            && binding.layout
                != BindingLayout::W8A16AttentionWeightStriped)
        || binding.shape.size() != 2
        || data.size() != binding.byte_size
        || page_index >= binding.page_count
        || binding.page_granularity == 0
        || binding.page_items_per_slice_group == 0
        || binding.page_bank_count < 2
        || binding.page_storage_slices.empty()
        || binding.slices.size() != 8
        || binding.page_storage_slices.size() % binding.slices.size() != 0
        || binding.base_row < 0 || binding.address_stride == 0)
        throw std::invalid_argument(
            "invalid paged Vector-MXM weight binding");
    const bool attention = binding.layout
        == BindingLayout::W8A16AttentionWeightStriped;
    const std::size_t reductionWidth = hardware.mxm_rows;
    const bool paired = binding.layout == BindingLayout::W8A16MxmWeightPaired;
    const bool denseStriped = paired || binding.layout == BindingLayout::W8A16MxmWeightStriped;
    if ((!denseStriped && reductionWidth != 16 && reductionWidth != 32 && reductionWidth != 64)
        || !reductionWidth || reductionWidth % 8
        || hardware.bytes_per_word != reductionWidth
        || binding.page_rows > hardware.sram_depth_rows)
        throw std::invalid_argument(
            "paged weight does not fit the executable SRAM geometry");

    const std::size_t rows = checked_dimension(binding, 0);
    const std::size_t columns = checked_dimension(binding, 1);
    // The striped layout has both two-MXM and one-MXM page geometries.
    // Follow the page count encoded by the compiler instead of inferring
    // the grouping from the array width alone.
    const std::size_t twoWidthPages =
        (columns / (2 * reductionWidth) + binding.page_granularity - 1)
        / binding.page_granularity;
    const bool twoWidthStriped =
        denseStriped
        && binding.page_count == twoWidthPages;
    if (paired && (!twoWidthStriped || columns != 4*reductionWidth ||
            binding.page_count != 1 || binding.page_items_per_slice_group != 2 ||
            binding.page_granularity != 2 || binding.page_rows != rows/4))
        throw std::invalid_argument("invalid dual MXM W8 stripe geometry");
    const std::size_t itemColumns =
        binding.layout == BindingLayout::W8A16MxmWeightReplicated
            ? reductionWidth
            : twoWidthStriped ? 2 * reductionWidth : 4 * reductionWidth;
    constexpr std::size_t loadSlices = 8;
    constexpr std::size_t logicalSlots = 2;
    const std::size_t rowsPerLoad = hardware.tile_rows;
    const bool denseSplitDown =
        binding.layout == BindingLayout::W8A16MxmWeightWaveSplitDense;
    const bool ffnWave = denseSplitDown
        || binding.layout == BindingLayout::W8A16MxmWeightWaveStriped;
    // A channel-tiled FFN can have a Down matrix with fewer reduction rows
    // than output columns.  Shape alone cannot distinguish it from Gate/Up:
    // projection pages cover pairs of output tiles, whereas Down pages cover
    // output waves (and may additionally page the reduction dimension).
    const std::size_t projectionItems =
        columns / (2 * reductionWidth);
    const std::size_t projectionPages =
        (projectionItems + binding.page_granularity - 1)
        / binding.page_granularity;
    const bool projection = !denseSplitDown && (ffnWave
        ? binding.page_count == projectionPages : rows < columns);
    // Q/K/V guard individual output tiles; O and Down consume tile pairs.
    // Keep those tail rules in target units, including replicated projections
    // and the page-count-based Gate/Up versus channel-tiled Down distinction.
    const std::size_t outputAlignment = attention
        || binding.layout == BindingLayout::W8A16MxmWeightReplicated
        ? reductionWidth : 2 * reductionWidth;
    if (rows % reductionWidth || columns % outputAlignment
        || (ffnWave && projection && columns % (4 * reductionWidth)))
        throw std::invalid_argument(
            "paged Vector-MXM weight has an unsupported shape alignment");
    const BinaryWeightPagePlacement pagePlacement =
        resolve_weight_page_placement(binding, page_index);
    const std::size_t storageGroups =
        binding.page_storage_slices.size() / loadSlices;
    const bool splitDualMxmDownSlots = ffnWave && !projection
        && hardware.mxms_per_hemisphere == 2
        && storageGroups >= 4
        && pagePlacement.slice_group_base + pagePlacement.slice_group_count
            <= storageGroups / 2;
    if (denseSplitDown && !splitDualMxmDownSlots)
        throw std::invalid_argument(
            "dense split Down weights require disjoint MXM slice groups");
    const std::uint64_t pageBegin = pagePlacement.base_row;
    const std::uint64_t pageEnd = pageBegin + pagePlacement.row_count;
    const std::uint64_t bindingBase =
        static_cast<std::uint64_t>(binding.base_row);
    const std::uint64_t stride = binding.address_stride;
    if (pagePlacement.row_count == 0 || pageEnd <= pageBegin
        || bindingBase + (pageEnd - 1) * stride
            >= hardware.sram_depth_rows)
        throw std::invalid_argument(
            "paged weight placement exceeds the executable SRAM bank");
    const std::size_t reductionBlocks = rows / reductionWidth;
    const std::size_t outputWaves = (columns + itemColumns - 1) / itemColumns;
    const std::size_t pagesPerOutputWave = projection ? 0
        : (reductionBlocks + binding.page_granularity - 1)
            / binding.page_granularity;
    const bool flattenedDownPages = !projection
        && binding.page_count < outputWaves * pagesPerOutputWave;
    ImageWriter image(hardware);
    const auto physicalRow = [&](std::size_t pageRelativeRow) {
        if (pageRelativeRow < pageBegin || pageRelativeRow >= pageEnd)
            throw std::out_of_range(
                "packed weight row is outside its physical page: row="
                + std::to_string(pageRelativeRow) + ", begin="
                + std::to_string(pageBegin) + ", end="
                + std::to_string(pageEnd) + ", reduction_width="
                + std::to_string(reductionWidth));
        return static_cast<std::uint32_t>(
            bindingBase + pageRelativeRow * stride);
    };

    if (binding.layout == BindingLayout::W8A16MxmWeightReplicated) {
        for (std::size_t k = 0; k < rows; ++k) {
            const std::size_t reduction = k / reductionWidth;
            for (std::size_t n = 0; n < columns; ++n) {
                const std::size_t item = n / reductionWidth;
                if (item / binding.page_granularity != page_index) continue;
                const std::size_t itemInPage =
                    item % binding.page_granularity;
                const std::size_t sliceGroup =
                    pagePlacement.slice_group_base
                    + itemInPage / binding.page_items_per_slice_group;
                if (sliceGroup >= pagePlacement.slice_group_base
                        + pagePlacement.slice_group_count)
                    throw std::out_of_range(
                        "replicated weight item exceeds its slice group");
                const std::size_t localItem = itemInPage
                    % binding.page_items_per_slice_group;
                const std::size_t localColumn = n % reductionWidth;
                const std::size_t pulse =
                    reductionWidth / 8 - 1 - localColumn / 8;
                const std::size_t address = pagePlacement.base_row
                    + (localItem * reductionBlocks + reduction)
                        * rowsPerLoad + pulse;
                const std::uint16_t slice =
                    binding.page_storage_slices[
                        sliceGroup * loadSlices + localColumn % 8];
                for (std::uint16_t hemisphere = 0;
                     hemisphere < hardware.hemispheres; ++hemisphere)
                    image.write(hemisphere, slice,
                        physicalRow(address),
                        static_cast<std::uint32_t>(k % reductionWidth),
                        data[k * columns + n]);
            }
        }
        return image.finish();
    }

    if (!ffnWave) {
        const std::size_t stripes = paired ? 4 : 8;
        const std::size_t slotRows = reductionWidth / stripes;
        const std::size_t rowsPerItem = attention ? 2 * slotRows
            : denseStriped ? slotRows : rowsPerLoad;
        // The ICU destination of a column is invariant across all lanes
        // of one K block. Preserve slice/row validation and the original
        // order for every byte, including overlapping logical columns.
        if (columns && rows > data.size() / columns)
            throw std::invalid_argument("truncated paged Vector-MXM weights");
        std::vector<const std::size_t*> offsets;
        std::size_t first = columns;
        for (std::size_t reduction = 0; reduction < reductionBlocks; ++reduction) {
            for (std::size_t n = 0; n < columns; ++n) {
                const std::size_t item = n / itemColumns;
                const std::size_t logicalPage =
                    item / binding.page_granularity;
                if (logicalPage != page_index) continue;
                const std::size_t itemInPage =
                    item % binding.page_granularity;
                const std::size_t localItem = itemInPage
                    % binding.page_items_per_slice_group;
                const std::size_t sliceGroup =
                    pagePlacement.slice_group_base
                    + itemInPage / binding.page_items_per_slice_group;
                const std::size_t local = n % reductionWidth;
                const std::size_t pulse =
                    slotRows - 1 - local / stripes;
                const std::size_t stream = (paired ? localItem * stripes : 0) + local % stripes;
                if (sliceGroup >= pagePlacement.slice_group_base
                        + pagePlacement.slice_group_count
                    || sliceGroup * loadSlices + stream
                        >= binding.page_storage_slices.size())
                    throw std::out_of_range(
                        "paged weight slice group is outside its binding");
                const std::uint16_t hemisphere =
                    static_cast<std::uint16_t>(
                        attention ? (n / (2 * reductionWidth)) % 2
                                  : (n / reductionWidth) % 2);
                const std::size_t slot = attention
                    ? (n % (2 * reductionWidth)) / reductionWidth : 0;
                const std::size_t address = pagePlacement.base_row
                    + ((paired ? 0 : localItem * reductionBlocks) + reduction)
                        * rowsPerItem
                    + slot * (attention ? slotRows : rowsPerLoad) + pulse;
                if (offsets.empty()) first = n;
                offsets.push_back(image.plan_word(hemisphere,
                    binding.page_storage_slices[sliceGroup * loadSlices + stream],
                    physicalRow(address)));
            }
        }
        auto result = image.finish();
        if (offsets.empty()) return result;
        // One page selects the same contiguous interval of N in every
        // reduction block. Write into the final DMA image in the original
        // K-block/column order, preserving the last writer of aliased rows.
        const auto width = offsets.size() / reductionBlocks;
        std::array<std::uint8_t*, 64> destinations;
        for (std::size_t reduction = 0; reduction < reductionBlocks; ++reduction) {
            for (std::size_t i = 0; i < width; i += destinations.size()) {
                const auto count = std::min(width - i, destinations.size());
                for (std::size_t j = 0; j < count; ++j)
                    destinations[j] = result.data.data() + *offsets[reduction * width + i + j];
                for (std::size_t lane = 0; lane < reductionWidth; ++lane) {
                    const auto* src = data.data()
                        + (reduction * reductionWidth + lane) * columns + first + i;
                    for (std::size_t j = 0; j < count; ++j)
                        destinations[j][lane] = src[j];
                }
            }
        }
        return result;
    }

    for (std::size_t k = 0; k < rows; ++k) {
        const std::size_t reduction = k / reductionWidth;
        for (std::size_t n = 0; n < columns; ++n) {
            const std::size_t local = n % reductionWidth;
            const std::size_t pulse = reductionWidth / 8 - 1 - local / 8;
            const std::size_t stream = local % 8;
            const std::uint16_t hemisphere =
                static_cast<std::uint16_t>(
                    (n / (2 * reductionWidth)) % 2);
            std::size_t logicalPage = 0;
            std::size_t itemInPage = 0;
            std::size_t localItem = 0;
            std::size_t slot = 0;
            if (projection) {
                const std::size_t pair =
                    (n / (4 * reductionWidth)) * 2
                    + ((n % (2 * reductionWidth)) / reductionWidth);
                logicalPage = pair / binding.page_granularity;
                itemInPage = pair % binding.page_granularity;
                localItem = itemInPage
                    % binding.page_items_per_slice_group;
                slot = localItem % logicalSlots;
            } else {
                const std::size_t outputWave = n / (4 * reductionWidth);
                const std::size_t flatItem =
                    outputWave * reductionBlocks + reduction;
                logicalPage = flattenedDownPages
                    ? flatItem / binding.page_granularity
                    : outputWave * pagesPerOutputWave
                        + reduction / binding.page_granularity;
                itemInPage = flattenedDownPages
                    ? flatItem % binding.page_granularity
                    : reduction % binding.page_granularity;
                localItem = itemInPage
                    % binding.page_items_per_slice_group;
                slot = (n % (2 * reductionWidth)) / reductionWidth;
            }
            if (logicalPage != page_index) continue;
            const std::size_t sliceGroup =
                pagePlacement.slice_group_base
                + itemInPage / binding.page_items_per_slice_group;
            if (sliceGroup >= pagePlacement.slice_group_base
                    + pagePlacement.slice_group_count
                || sliceGroup * loadSlices + stream
                    >= binding.page_storage_slices.size())
                throw std::out_of_range(
                    "paged weight slice group is outside its binding");
            const std::size_t physicalSliceGroup = sliceGroup
                + (splitDualMxmDownSlots
                      ? slot * (storageGroups / 2) : 0);
            const std::uint16_t slice = binding.page_storage_slices[
                physicalSliceGroup * loadSlices + stream];
            const std::size_t address = pagePlacement.base_row
                + (projection
                ? ((localItem / logicalSlots) * reductionBlocks
                      + reduction)
                        * logicalSlots * rowsPerLoad
                    + slot * rowsPerLoad + pulse
                : localItem * (denseSplitDown ? 1 : logicalSlots) * rowsPerLoad
                    + (denseSplitDown ? 0 : slot * rowsPerLoad) + pulse);
            image.write(hemisphere, slice,
                physicalRow(address),
                static_cast<std::uint32_t>(k % reductionWidth),
                data[k * columns + n]);
        }
    }
    return image.finish();
}

void build_weight_pages(
    ModelPackage& package, const WeightPageBuildOptions& options)
{
    if (!package.weight_pages.empty())
        throw std::invalid_argument(
            "model package already contains weight pages");
    std::vector<ModelTensor> packed_tensors;
    std::unordered_set<std::string> replaced_tensors;

    for (std::size_t invocation_index = 0;
         invocation_index < package.invocations.size(); ++invocation_index) {
        ModelInvocation& invocation = package.invocations[invocation_index];
        const BinaryProgram program = materialize_model_executable(
            package.executables.at(invocation.executable_index));
        const std::uint16_t bank = static_cast<std::uint16_t>(
            (options.first_bank + package.weight_pages.size())
            % program.hardware.banks_per_slice);
        ModelWeightPage page;
        page.layer = invocation_layer(invocation, invocation_index);
        page.bank = bank;
        std::map<PhysicalRow, std::string> owners;

        for (ModelBindingRef& input : invocation.inputs) {
            const BinaryBinding& binding =
                find_input_binding(program, input.binding_index);
            if (binding.role != "weight") continue;
            // Executable-local pages reuse their physical SRAM rows at
            // compiler-scheduled cycles. Keep those logical tensors in DDR;
            // ModelSession packs and transfers each BinaryWeightPageUse.
            // Non-paged parameters such as RMSNorm gamma still belong in the
            // invocation page so they do not enter conservative resident
            // allocation alongside anonymous scratch lifetimes.
            if (binding.paged_weight) continue;
            if (binding.bank != bank)
                throw std::invalid_argument(
                    "executable weight bank does not match alternating page bank: "
                    + invocation.name + " binding "
                    + std::to_string(binding.index));
            const ModelTensor& logical = find_tensor(package, input.value);
            const PackedWeightImage image = pack_weight_binding(
                binding, logical.data, program.hardware);
            const std::string packed_name = logical.name + ".sram_page."
                + std::to_string(invocation_index);
            ModelTensor packed = logical;
            packed.name = packed_name;
            packed.element_type = BindingElementType::I8;
            packed.shape = {image.data.size()};
            packed.data = image.data;
            packed.encoding = ModelTensorEncoding::TargetPackedSramVectors;

            for (const PackedWeightSegment& source : image.segments) {
                for (std::uint32_t row = 0; row < source.vector_count; ++row) {
                    const PhysicalRow address {source.hemisphere,
                        source.slice, source.base_row + row};
                    const auto [owner, inserted] =
                        owners.emplace(address, logical.name);
                    if (!inserted && owner->second != logical.name)
                        throw std::invalid_argument(
                            "page-resident weights overlap at hemisphere="
                            + std::to_string(source.hemisphere) + " slice="
                            + std::to_string(source.slice) + " bank="
                            + std::to_string(bank) + " row="
                            + std::to_string(source.base_row + row) + ": "
                            + owner->second + " and " + logical.name);
                }
                page.segments.push_back(ModelWeightPage::Segment {
                    packed_name, source.byte_offset, source.hemisphere,
                    source.slice, source.base_row, source.vector_count,
                    static_cast<std::uint16_t>(page.segments.size()
                        % hw::kStreamsPerDirection)});
            }
            page.tensors.push_back(packed_name);
            input.value = packed_name;
            replaced_tensors.insert(logical.name);
            packed_tensors.push_back(std::move(packed));
        }
        if (!page.tensors.empty()) {
            invocation.weight_page =
                static_cast<std::uint32_t>(package.weight_pages.size());
            package.weight_pages.push_back(std::move(page));
        }
    }

    if (options.remove_logical_weights) {
        std::erase_if(package.tensors, [&](const ModelTensor& tensor) {
            return replaced_tensors.contains(tensor.name);
        });
    }
    package.tensors.insert(package.tensors.end(),
        std::make_move_iterator(packed_tensors.begin()),
        std::make_move_iterator(packed_tensors.end()));
    validate_model_package(package);
}

} // namespace ftlpu::software::runtime
