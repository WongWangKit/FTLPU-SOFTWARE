#pragma once

#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace ftlpu::row_stripe {

// Logical host buffers, never device addresses. A slot is pinned through
// the end of its last reader. Equal sizes do not imply a matching producer.
class RowSlots {
    using I = std::int64_t;
    struct Slot {
        I capacity = 0, producer = -1, until = -1;
        std::vector<char> data;
    };
    std::vector<Slot> slots;
    std::map<I, I> releases;
    I current = -1, active = 0, peak = 0, allocated = 0;
    bool stored = false;
    static void check(bool ok) {
        if (!ok) throw std::invalid_argument("invalid row slot lifetime or size");
    }
public:
    explicit RowSlots(const std::vector<I>& capacities) {
        for (I n : capacities) {
            check(n > 0 && n <= std::numeric_limits<I>::max() - allocated);
            allocated += n;
            slots.push_back(Slot{n, -1, -1, {}});
        }
    }
    void begin(I index) {
        check(current < std::numeric_limits<I>::max() && index == current+1);
        if (auto it = releases.find(current); it != releases.end()) {
            active -= it->second;
            releases.erase(it);
        }
        current = index;
        stored = false;
    }
    const std::vector<char>& store(I slot, I bytes, I last, std::istream& src) {
        check(!stored && current >= 0 && last > current && slot >= 0 && slot < I(slots.size()));
        auto& s = slots[slot];
        check(s.until < current && bytes == s.capacity);
        s.data.resize(static_cast<std::size_t>(bytes));
        src.read(s.data.data(), bytes);
        check(bool(src) && src.peek() == std::char_traits<char>::eof() && !src.bad());
        s.producer = current;
        s.until = last;
        stored = true;
        active += bytes;
        if (peak < active) peak = active;
        releases[last] += bytes;
        return s.data;
    }
    const std::vector<char>& load(I slot, I producer, I bytes) const {
        check(!stored && slot >= 0 && slot < I(slots.size()) && producer >= 0 && producer < current);
        auto& s = slots[slot];
        check(s.producer == producer && s.until >= current && s.capacity == bytes);
        return s.data;
    }
    void finish(I count) {
        begin(count);
        check(active == 0 && releases.empty());
    }
    I peakBytes() const { return peak; }
    I allocatedBytes() const { return allocated; }
};

// Commit complete, ordered output stripes. Only the physical row padding
// may be discarded. This class deliberately knows no operator or dtype.
class RowCollector {
    using I = std::uint64_t;
    I rows, stride, next = 0;
    std::ostream& dest;
public:
    RowCollector(I rows, I stride, std::ostream& out)
        : rows(rows), stride(stride), dest(out) {
        if (!rows || !stride || rows > I(std::numeric_limits<std::streamsize>::max()) / stride)
            throw std::invalid_argument("invalid row output extent");
    }
    void append(I first, I live, I physical, const std::vector<char>& bytes) {
        if (first != next || !live || live > rows-next || physical < live ||
            bytes.size() % stride || physical != bytes.size() / stride)
            throw std::invalid_argument("invalid row output order, size or padding");
        dest.write(bytes.data(), static_cast<std::streamsize>(live * stride));
        if (!dest) throw std::runtime_error("row output write failed");
        next += live;
    }
    void finish() const {
        if (next != rows || !dest) throw std::invalid_argument("incomplete row output");
    }
};

} // namespace ftlpu::row_stripe
