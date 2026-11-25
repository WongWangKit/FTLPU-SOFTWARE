#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ftlpu::software::runtime {

// Host-side model control. The token map, primes and RNG-derived multipliers
// are immutable imported metadata, not instructions or physical placements.
struct EngramHashConfig {
    std::vector<std::uint32_t> token_map;
    std::uint32_t compressed_vocab_size{};
    std::uint32_t pad_token_id{};
    std::uint32_t heads{};
    std::vector<std::uint64_t> multipliers;
    std::vector<std::uint64_t> primes;

    void validate() const {
        if (!compressed_vocab_size || pad_token_id >= token_map.size()
            || !heads || multipliers.size() < 2
            || primes.size() != heads * (multipliers.size() - 1))
            throw std::invalid_argument("invalid Engram hash dimensions");
        for (auto id : token_map)
            if (id >= compressed_vocab_size)
                throw std::invalid_argument("invalid compressed token id");
        for (auto multiplier : multipliers)
            if (!(multiplier & 1) || multiplier >
                std::uint64_t(std::numeric_limits<std::int64_t>::max()) /
                    compressed_vocab_size)
                throw std::invalid_argument("Engram multiplier exceeds int64 domain");
        std::uint64_t total = 0;
        for (auto prime : primes) {
            if (prime < 2 || prime > std::numeric_limits<std::uint64_t>::max() - total)
                throw std::invalid_argument("invalid Engram bucket range");
            total += prime;
        }
    }
};

class EngramHashState {
public:
    explicit EngramHashState(EngramHashConfig config) : config_(std::move(config)) {
        config_.validate();
        std::uint64_t offset = 0;
        for (auto prime : config_.primes) { offsets_.push_back(offset); offset += prime; }
    }

    // One sequence per state. Only max_ngram_size-1 compressed IDs need to
    // persist across prefill chunks / decode. DEAD stops all older lookbacks.
    std::vector<std::uint64_t> append(std::span<const std::int64_t> tokens,
                                    std::span<const std::uint8_t> mask = {}) {
        if (!mask.empty() && mask.size() != tokens.size())
            throw std::invalid_argument("Engram token mask size mismatch");
        for (auto token : tokens)
            if (token < 0 || std::uint64_t(token) >= config_.token_map.size())
                throw std::out_of_range("Engram token id outside vocabulary");
        std::vector<std::uint64_t> result;
        result.reserve(tokens.size() * config_.primes.size());
        for (std::size_t t = 0; t < tokens.size(); ++t) {
            history_.push_back(!mask.empty() && !mask[t] ? -1 :
                std::int64_t(config_.token_map[std::size_t(tokens[t])]));
            bool blocked = false;
            std::uint64_t rolling = 0;
            for (std::size_t shift = 0; shift < config_.multipliers.size(); ++shift) {
                const auto source = shift < history_.size()
                    ? history_[history_.size() - 1 - shift] : -1;
                blocked |= source < 0;
                const auto id = blocked ? config_.token_map[config_.pad_token_id]
                                        : std::uint32_t(source);
                rolling ^= std::uint64_t(id) * config_.multipliers[shift];
                if (!shift) continue;
                for (std::size_t h = 0; h < config_.heads; ++h) {
                    const auto c = (shift - 1) * config_.heads + h;
                    result.push_back(rolling % config_.primes[c] + offsets_[c]);
                }
            }
            while (history_.size() >= config_.multipliers.size()) history_.erase(history_.begin());
            ++position_;
        }
        return result;
    }

    void reset() { history_.clear(); position_ = 0; }
    std::uint64_t position() const { return position_; }
    const std::vector<std::int64_t>& history() const { return history_; }

private:
    EngramHashConfig config_;
    std::vector<std::uint64_t> offsets_;
    std::vector<std::int64_t> history_;
    std::uint64_t position_{};
};

// Byte ranges remain external-memory addresses. This function does not gather
// payload bytes or choose any MEM slice/bank, nor does it perform dequantization.
struct TableRowRequest { std::uint64_t row, address, bytes; };
inline std::vector<TableRowRequest> make_table_row_requests(
    std::span<const std::uint64_t> rows, std::uint64_t row_count,
    std::uint64_t base, std::uint64_t stride, std::uint64_t bytes) {
    if (!bytes || stride < bytes) throw std::invalid_argument("invalid table row extent");
    std::vector<TableRowRequest> requests;
    requests.reserve(rows.size());
    const auto max = std::numeric_limits<std::uint64_t>::max();
    for (auto row : rows) {
        if (row >= row_count) throw std::out_of_range("table row out of range");
        if (base > max - (bytes - 1) || row > (max - base - (bytes - 1)) / stride)
            throw std::overflow_error("table address overflow");
        requests.push_back({row, base + row * stride, bytes});
    }
    return requests;
}

} // namespace ftlpu::software::runtime
