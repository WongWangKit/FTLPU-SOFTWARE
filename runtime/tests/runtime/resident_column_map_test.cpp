// Host-only checks for the physical word map shared by the compiler and
// ModelSession. Run on the configured target without a model or a device.
#include "ftlpu/software/runtime/resident_column_map.hpp"
#include <iostream>
#include <stdexcept>
#include <string>

using namespace ftlpu::software::runtime;

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<typename Op>
void reject(Op fn, const char* name) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::logic_error(std::string("accepted invalid resident mapping ") + name);
}

void verify(const ExecutableHardwareConfig& target, bool fp32) {
    const auto width = std::uint64_t(target.bytes_per_word);
    const unsigned bytes = fp32 ? 4 : 2;
    check(width > 1 && target.sram_depth_rows >= 32, "unexpected test configuration");
    BinaryBinding b;
    b.element_type = fp32 ? BindingElementType::F32 : BindingElementType::BF16;
    b.layout = fp32 ? BindingLayout::Fp32QuadPlanar : BindingLayout::Fp16PairPlanar;
    b.shape = {3, 2 * width - 1};
    b.byte_size = bytes * b.shape[0] * b.shape[1];
    b.base_row = 2;
    b.address_stride = 3;
    b.instruction_count = 6;
    b.hemisphere_mask = 3;
    for (unsigned i = 0; i < bytes; ++i) b.slices.push_back(std::uint16_t(i + 4));
    const auto flat = ResidentMatrix::decode(b, target);
    check(flat.words.size() == 6, "lost partial word");
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 2; ++c) {
            const auto& word = flat.at(r, c * width);
            check(word.row == 2 + 3 * (c * 3 + r) && word.mask == 3 && word.planes == b.slices,
                  "strided mirror mismatch");
        }
    }
    reject([&] { flat.at(0, 1); }, "unaligned column");
    reject([&] { flat.at(3, 0); }, "row past end");
    reject([&] { flat.at(1, 2 * width); }, "column past tail");
    auto malformed = [&](auto change, const char* why) {
        auto invalid = b;
        change(invalid);
        reject([&] { ResidentMatrix::decode(invalid, target); }, why);
    };
    malformed([](auto& x) { --x.byte_size; }, "byte size");
    malformed([](auto& x) { --x.instruction_count; }, "incomplete group");
    malformed([](auto& x) { x.word_lane_rotation = 1; }, "lane rotation");
    malformed([](auto& x) { x.address_stride = 0; }, "address repetition");
    malformed([](auto& x) { x.slices[1] = x.slices[0]; }, "duplicate byte lane");
    malformed([&](auto& x) { x.bank = target.banks_per_slice; }, "bank past end");
    malformed([&](auto& x) { x.base_row = target.sram_depth_rows - 1; }, "row overflow");

    b.layout = fp32 ? BindingLayout::Fp32HemispherePairPlanar : BindingLayout::Fp16HemispherePairPlanar;
    b.shape = {3, 4 * width};
    b.byte_size = bytes * b.shape[0] * b.shape[1];
    const auto paired = ResidentMatrix::decode(b, target);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            const auto& word = paired.at(r, c * width);
            check(word.mask == (1 << (c % 2)) && word.row == 2 + 3 * (c / 2 * 3 + r),
                  "split columns read the wrong side");
        }
    }
    malformed([](auto& x) { x.hemisphere_mask = 1; }, "missing paired side");
    malformed([&](auto& x) { --x.shape[1]; x.byte_size -= bytes * x.shape[0]; }, "partial side");

    // Same plane rows on opposite sides may have different logical owners.
    // The final partial word is a separate leaf and can use the other bank.
    auto head = b;
    head.shape = {1, 2 * width};
    head.byte_size = 2 * width * bytes;
    head.instruction_count = 1;
    auto tail = head;
    tail.layout = fp32 ? BindingLayout::Fp32QuadPlanar : BindingLayout::Fp16PairPlanar;
    tail.hemisphere_mask = 2;
    tail.shape[1] = width - 1;
    tail.byte_size = (width - 1) * bytes;
    if (target.banks_per_slice > 1) tail.bank = 1;
    else ++tail.base_row;
    b.shape = {1, 3 * width - 1};
    b.byte_size = bytes * b.shape[1];
    b.pieces = {head, tail};
    const auto matrix = ResidentMatrix::decode(b, target);
    const auto& final = matrix.at(0, 2 * width);
    check(matrix.words.size() == 3 && final.mask == 2 && final.row == tail.base_row
          && final.bank == tail.bank, "wrong partial word");
    malformed([](auto& x) {
        x.pieces[1].bank = x.pieces[0].bank;
        x.pieces[1].base_row = x.pieces[0].base_row;
    }, "same physical row twice");
    malformed([](auto& x) { x.pieces.pop_back(); }, "omitted tail");
    malformed([](auto& x) { std::swap(x.pieces[0], x.pieces[1]); }, "tail at row origin");
    malformed([&](auto& x) { x.pieces[1].pieces.push_back(tail); }, "nested leaf");
}
} // namespace

int main() {
    const ExecutableHardwareConfig hardware;
    for (bool fp32 : {false, true}) verify(hardware, fp32);
    std::cout << "Verified FP32 and BF16 resident views, 32 rejects, word width "
              << hardware.bytes_per_word << "\n";
}
