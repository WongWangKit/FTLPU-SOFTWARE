#pragma once

#include <cstdint>
#include <stdexcept>

namespace ftlpu::software::runtime {

struct DmaRowIndex {
    std::uint64_t address{};
    std::uint32_t row_limit{};
};

template<class Instruction>
DmaRowIndex dma_row_index(const Instruction& instruction) {
    if constexpr (requires { instruction.row_index; })
        return {instruction.row_index.address, instruction.row_index.row_limit};
    return {};
}

template<class Instruction>
void set_dma_row_index(Instruction& instruction, DmaRowIndex index) {
    if constexpr (requires { instruction.row_index; }) {
        instruction.row_index = {index.address, index.row_limit};
    } else if (index.address || index.row_limit) {
        throw std::invalid_argument("indexed C2C DMA is unavailable on this hardware target");
    }
}

} // namespace ftlpu::software::runtime
