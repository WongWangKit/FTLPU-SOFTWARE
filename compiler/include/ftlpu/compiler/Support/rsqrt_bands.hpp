#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace ftlpu::compiler {

// The lookup accepts normal FP16 inputs. Overlap adjacent bands and use
// even exponents so that the square-root correction is an exact power of two.
struct RsqrtBand {
    int exponent;
    float minimum() const {
        return std::max(std::ldexp(1.f, -14 - exponent), std::numeric_limits<float>::denorm_min());
    }
    float scale() const { return std::ldexp(1.f, std::min(exponent, 126)); }
    float extraScale() const { return std::ldexp(1.f, std::max(exponent - 126, 0)); }
    float correction() const { return std::ldexp(1.f, exponent / 2); }
};

inline std::vector<RsqrtBand> rsqrtBands(double epsilon) {
    std::vector<RsqrtBand> bands;
    for (int e = -114;; e = std::min(136, e + 28)) {
        bands.push_back({e});
        if (e == 136 || std::ldexp(1., e) >= 0x1p-14 / epsilon)
            return bands;
    }
}

} // namespace ftlpu::compiler
