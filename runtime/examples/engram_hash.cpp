#include "ftlpu/software/runtime/engram_hash.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) try {
    using namespace ftlpu::software::runtime;
    const bool split_at_prefill = argc == 6 && std::string(argv[4]) == "--prefill";
    if (argc != 4 && argc != 5 && !split_at_prefill)
        throw std::runtime_error("usage: ftlpu_engram_hash config.txt token_ids.txt rows.u64.bin [token_mask.txt | --prefill N]");
    EngramHashConfig config;
    std::ifstream metadata(argv[1]);
    std::size_t vocab, ngram;
    metadata >> vocab >> config.compressed_vocab_size >> config.pad_token_id >> config.heads >> ngram;
    if (!metadata || !vocab || vocab > 10'000'000 || ngram < 2 || ngram > 32 || !config.heads || config.heads > 1024)
        throw std::runtime_error("invalid Engram metadata header");
    config.multipliers.resize(ngram); config.primes.resize((ngram - 1) * config.heads);
    config.token_map.resize(vocab);
    for (auto& x : config.multipliers) metadata >> x;
    for (auto& x : config.primes) metadata >> x;
    for (auto& x : config.token_map) metadata >> x;
    if (!metadata) throw std::runtime_error("truncated Engram metadata");
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("missing token ids");
    std::vector<std::int64_t> tokens{std::istream_iterator<std::int64_t>(input), {}};
    if (!input.eof()) throw std::runtime_error("invalid token ids");
    const auto prefix = split_at_prefill ? std::stoull(argv[5]) : 0;
    if (split_at_prefill && (!prefix || prefix > tokens.size()))
        throw std::invalid_argument("prefill length outside token sequence");
    std::vector<std::uint8_t> mask;
    if (argc == 5) {
        std::ifstream file(argv[4]);
        if (!file) throw std::runtime_error("missing token mask");
        int v;
        while (file >> v) { if (v != 0 && v != 1) throw std::runtime_error("invalid token mask"); mask.push_back(v); }
        if (!file.eof()) throw std::runtime_error("invalid token mask text");
    }
    const auto begin = std::chrono::steady_clock::now();
    EngramHashState state(config);
    auto rows = state.append(tokens, mask);
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count();
    // Exercise the persistent lookback contract on the same real fixture.
    EngramHashState chunked(config);
    std::vector<std::uint64_t> split;
    for (std::size_t t = 0; t < tokens.size();) {
        const auto count = split_at_prefill ? (t == 0 ? std::size_t(prefix) : std::size_t{1})
                                            : std::min<std::size_t>(7, tokens.size() - t);
        auto part = chunked.append(std::span(tokens).subspan(t, count),
            mask.empty() ? std::span<const std::uint8_t>{} : std::span<const std::uint8_t>(mask).subspan(t, count));
        split.insert(split.end(), part.begin(), part.end()); t += count;
    }
    if (rows != split || state.history() != chunked.history()) throw std::runtime_error("chunked hash mismatch");
    std::ofstream out(argv[3], std::ios::binary);
    for (auto row : split) for (unsigned b = 0; b < 8; ++b) out.put(char(row >> (8 * b)));
    if (!out) throw std::runtime_error("cannot write hash output");
    std::cout << "tokens=" << tokens.size() << " rows=" << rows.size()
        << " host_hash_us=" << elapsed << " chunked_match=1 history=";
    for (auto id : state.history()) std::cout << id << ',';
    std::cout << '\n';
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
