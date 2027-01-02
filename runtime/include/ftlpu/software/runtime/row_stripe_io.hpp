#pragma once

// Host I/O for a stateless, row-independent BF16 matrix executable. The
// compiler has already chosen its input bindings, including padding. The
// runtime returns the logical output after resolving the physical pieces.
#include "row_view.hpp"
#include "row_slots.hpp"
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ftlpu::row_stripe {

namespace fs = std::filesystem;
using Size = std::size_t;
using Bytes = std::vector<char>;

inline void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("row stripe: " + why);
}

inline Size number(std::string_view text) {
    Size n{};
    auto result = std::from_chars(text.data(), text.data() + text.size(), n);
    require(result.ec == std::errc{} && result.ptr == text.data() + text.size(),
            "expected unsigned integer, got " + std::string(text));
    return n;
}

inline Size byte_count(Size rows, Size cols, Size element = 2) {
    constexpr auto limit = static_cast<Size>(std::numeric_limits<std::streamsize>::max());
    require(rows && cols && element && rows <= limit / cols / element,
            "invalid matrix size");
    return rows * cols * element;
}

struct Input {
    std::string dtype;
    Size argument, offset, rows, cols, contiguous;
    Size bytes() const {
        require(dtype == "bf16" || dtype == "i8" || dtype == "f32", "unsupported input dtype");
        return byte_count(rows, cols, dtype == "bf16" ? 2 : dtype == "i8" ? 1 : 4);
    }
};

struct Plan {
    std::map<Size, Input> inputs;
    Size rows = 0, width = 0;

    void validate() const {
        byte_count(rows, width);
        Size column = 0, expected = 0;
        std::map<Size, Size> bands;
        for (const auto& [index, in] : inputs) {
            require(index == expected++, "missing binding in ordered input list");
            in.bytes();
            require(in.contiguous <= 1, "invalid source_contiguous");
            if (in.argument != 0) continue;
            require(in.dtype == "bf16" && in.rows == rows && in.offset < width,
                    "expected a BF16 column view of argument 0");
            require(!in.contiguous || rows == 1 || (in.offset == 0 && in.cols == width),
                    "a strided or padded view cannot be contiguous");
            require(bands.emplace(in.offset, in.cols).second, "duplicate column offset");
        }
        for (auto [offset, cols] : bands) {
            require(offset == column, "gap or overlap in activation columns");
            column += std::min(cols, width - column);
        }
        require(column == width, "incomplete activation");
    }

    // The text sidecar allows a machine without the compiler SDK to consume
    // the same input_sources and final_output_sources descriptors.
    static Plan read(std::istream& input) {
        Plan p;
        bool have_output = false;
        for (std::string line; std::getline(input, line);) {
            std::istringstream fields(line);
            std::string tag, index, type, arg, offset, rows, cols, contiguous, extra;
            require(bool(fields >> tag >> index >> type), "invalid binding record");
            if (tag == "input") {
                require(bool(fields >> arg >> offset >> rows >> cols >> contiguous),
                        "missing input fields");
                Input in{type, number(arg), number(offset), number(rows),
                         number(cols), number(contiguous)};
                require(p.inputs.emplace(number(index), in).second, "duplicate input binding");
            } else {
                require(!have_output && tag == "output" && number(index) == 0 &&
                        type == "bf16" && bool(fields >> rows >> cols),
                        "need exactly one BF16 output0");
                p.rows = number(rows);
                p.width = number(cols);
                have_output = true;
            }
            require(!(fields >> extra), "trailing fields");
        }
        require(input.eof() && have_output, "incomplete sidecar");
        p.validate();
        return p;
    }

    void write(std::ostream& out) const {
        for (const auto& [i, b] : inputs)
            out << "input\t" << i << '\t' << b.dtype << '\t' << b.argument << '\t'
                << b.offset << '\t' << b.rows << '\t' << b.cols << '\t' << b.contiguous << '\n';
        out << "output\t0\tbf16\t" << rows << '\t' << width << '\n';
    }
};

struct Matrix {
    Plan plan;
    Size tokens;
    Size count() const { return 1 + (tokens - 1) / plan.rows; }
    Matrix(Plan p, Size n, Size width) : plan(std::move(p)), tokens(n) {
        plan.validate();
        require(plan.width == width, "unexpected hidden width");
        byte_count(tokens, width);
    }
    Size live(Size i) const {
        require(i < count(), "stripe out of bounds");
        return std::min(plan.rows, tokens - i * plan.rows);
    }
    fs::path directory(const fs::path& base, Size i) const {
        return base / ("request" + std::to_string(i));
    }
    Bytes bind(const Input& b, const Bytes& src, Size n) const {
        require(b.argument == 0 && n <= plan.rows &&
                src.size() == byte_count(n, plan.width), "bad stripe data");
        Bytes result(b.bytes(), 0);
        require(b.offset < plan.width, "stripe starts after last column");
        using I = RowView::I;
        copyRows(src, {I(b.offset), I(plan.width)}, result, {0, I(b.cols)}, I(n),
                 I(std::min(b.cols, plan.width - b.offset)), 2);
        return result;
    }
};

inline std::ofstream create(const fs::path& path) {
    require(!fs::exists(path), "refusing to overwrite " + path.string());
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    return out;
}

inline void pack(const Matrix& m, const fs::path& listing, const fs::path& hidden,
                 const fs::path& root, Size first, Size count,
                 Size sourceStart = 0, Size sourceRows = 0, Size requestBase = 0) {
    require(count && first < m.count() && count <= m.count() - first, "invalid stripe range");
    if (!sourceRows) sourceRows=m.tokens;
    require(sourceStart<=sourceRows && m.tokens<=sourceRows-sourceStart &&
            requestBase<=std::numeric_limits<Size>::max()-first-count, "source row range");
    require(fs::file_size(hidden) == byte_count(sourceRows, m.plan.width),
            "hidden file size mismatch");
    std::ifstream paths(listing);
    std::vector<fs::path> constants;
    for (std::string line; std::getline(paths, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        require(!line.empty(), "empty input path");
        fs::path path(line);
        if (path.is_relative()) path = listing.parent_path() / path;
        constants.push_back(fs::absolute(path));
    }
    require(paths.eof() && constants.size() == m.plan.inputs.size(),
            "expected one input path per binding");
    for (const auto& [i, b] : m.plan.inputs)
        if (b.argument != 0)
            require(fs::file_size(constants[i]) == b.bytes(),
                    "constant size mismatch at binding " + std::to_string(i));
    std::ifstream in(hidden, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const auto start=sourceStart+first*m.plan.rows;
    if (start) in.seekg(byte_count(start, m.plan.width));
    for (Size i = first; i < first + count; ++i) {
        const auto dir = fs::absolute(m.directory(root, requestBase+i));
        fs::create_directories(dir);
        require(!fs::exists(dir / "inputs.txt"), "stripe already packed");
        const Size n = m.live(i);
        Bytes block(byte_count(n, m.plan.width));
        in.read(block.data(), block.size());
        auto files = constants;
        for (const auto& [j, b] : m.plan.inputs) {
            if (b.argument != 0) continue;
            files[j] = dir / ("input" + std::to_string(j) + ".bin");
            auto data = m.bind(b, block, n);
            auto file = create(files[j]);
            file.write(data.data(), data.size());
            file.close();
        }
        auto list = create(dir / "inputs.txt");
        for (const auto& path : files) list << path.string() << '\n';
        list.close();
    }
}

inline void join(const Matrix& m, const fs::path& root, const fs::path& destination) {
    const auto path = [&](Size i) { return m.directory(root, i) / "output0.bin"; };
    const Size full = byte_count(m.plan.rows, m.plan.width);
    for (Size i = 0; i < m.count(); ++i)
        require(fs::file_size(path(i)) == full, "output size mismatch at stripe " + std::to_string(i));
    auto out = create(destination);
    RowCollector collector(m.tokens, byte_count(1, m.plan.width), out);
    Bytes data(full);
    for (Size i = 0; i < m.count(); ++i) {
        std::ifstream in(path(i), std::ios::binary);
        in.exceptions(std::ios::failbit | std::ios::badbit);
        in.read(data.data(), data.size());
        collector.append(i*m.plan.rows, m.live(i), m.plan.rows, data);
    }
    collector.finish();
    out.close();
}

} // namespace ftlpu::row_stripe
