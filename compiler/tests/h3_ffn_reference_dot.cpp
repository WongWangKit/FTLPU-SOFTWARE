// CPU reference only. 16-lane common-exponent dots, FP32 lane, K-tile
// and spill accumulation. No model operations run here at device time.
#include <immintrin.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define DOT_API extern "C" __declspec(dllexport)
#else
#define DOT_API extern "C"
#endif

namespace {
using U = std::uint32_t;
using L = std::uint64_t;

// The 16 products have a common bit 58, leaving one sign and four
// carry bits in the accumulator. Truncate magnitudes *before* summing.
// Rounding the sum via binary64 would introduce a second tie break.
float integerDot(const float *x, const float *w, int stride) {
    int top = -1024, scales[16]{};
    int products[16]{};
    for (int i=0;i<16;++i) {
        U a = std::bit_cast<U>(x[i]) >> 16;
        U b = std::bit_cast<U>(w[i*stride]) >> 16;
        if (!(a & 0x7f80) || !(b & 0x7f80)) continue;
        int p = (128 + (a&127)) * (128 + (b&127));
        products[i] = ((a^b)&0x8000) ? -p : p;
        scales[i] = int((a>>7)&255) + int((b>>7)&255) - 268;
        top = std::max(top,scales[i]+(p>=32768 ? 15 : 14));
    }
    std::int64_t total = 0;
    for (int i=0;i<16;++i) if (products[i]) {
        int shift = scales[i] - top + 58;
        if (shift <= -16) continue;
        L magnitude = std::abs(products[i]);
        auto v = std::int64_t(shift<0 ? magnitude>>(-shift) : magnitude<<shift);
        total += products[i]<0 ? -v : v;
    }
    if (!total) return 0.0f;
    const U sign = total < 0 ? 0x80000000u : 0u;
    const L value = total < 0 ? L(-total) : L(total);
    int power = std::max(-126,top-58+int(std::bit_width(value))-1);
    const int cut = power-23-(top-58);
    if (cut>=64) return std::bit_cast<float>(sign);
    L sig = cut<0 ? value<<(-cut) : value>>cut;
    if (cut>0) {
        L half = L(1)<<(cut-1), remainder = value & (2*half-1);
        sig += (remainder>half || (remainder==half && (sig&1)));
    }
    if (sig==(1u<<24)) { ++power; sig>>=1; }
    if (power>127) return std::bit_cast<float>(sign|0x7f800000u);
    U exponent = sig<(1u<<23) ? 0 : U(power+127);
    return std::bit_cast<float>(sign|(exponent<<23)|(U(sig)&0x7fffff));
}

// The input consists of widened BF16 words. Apply MXM input DAZ without
// changing the caller's buffer. Reject non-finite or non-BF16 data.
double validate(const float *&v, std::size_t size, std::vector<float> &copy) {
    U largest=0;
    for (std::size_t i=0;i<size;++i) {
        U m=std::bit_cast<U>(v[i])&0x7fffffffu;
        if (m>=0x7f800000u || (m&0xffffu)) return -1;
        if (m && m<0x800000u) {
            if (copy.empty()) copy.assign(v,v+size);
            copy[i]=0;
        } else largest=std::max(largest,m);
    }
    if (!copy.empty()) v=copy.data();
    return std::bit_cast<float>(largest);
}
}

// Input [rows,K], weights [K,columns]. Use fixed-size registers only for
// independent outputs. The summation order along K cannot be interchanged.
DOT_API int native_reference(const float *x, const float *w, float *dest,
                             int rows, int k, int columns, int page) {
    if (!x || !w || !dest || rows <= 0 || k <= 0 || columns <= 0 || page <= 0 ||
        k % 16 || page % 320 || columns % 8 || rows % 4)
        return -1;
    std::vector<float> cleanX, cleanW;
    double xmax=validate(x,std::size_t(rows)*k,cleanX);
    double wmax=validate(w,std::size_t(k)*columns,cleanW);
    if (xmax<0 || wmax<0) return -2;
    // B bounds any exact BF16 product. The 16 FP64 roundings contribute
    // at most 16 * 32 B * 2^-53, the 16 truncations at most 16 B * 2^-58.
    // A radius B * 2^-43 also covers rounding the interval endpoints.
    // Use the fast result only when the entire interval rounds identically.
    const auto radius = _mm256_set1_pd(std::ldexp(xmax*wmax,-43));
    #pragma omp parallel for schedule(static)
    for (int group = 0; group < columns/8; ++group) {
        int j = 8*group;
        for (int i=0; i<rows; i+=4) {
            __m256 total[4] = {};
            for (int p=0; p<k; p+=page) {
                __m256 spill[4] = {};
                for (int tile=p; tile<std::min(k,p+page); tile+=320) {
                    __m256 tileSum[4] = {};
                    for (int start=tile; start<std::min(k,tile+320); start+=16) {
                        __m256d lo[4] = {}, hi[4] = {};
                        for (int r=start; r<start+16; ++r) {
                            const float *b = w+std::size_t(r)*columns+j;
                            auto l = _mm256_cvtps_pd(_mm_loadu_ps(b));
                            auto h = _mm256_cvtps_pd(_mm_loadu_ps(b+4));
                            for (int a=0; a<4; ++a) {
                                auto v = _mm256_set1_pd(x[std::size_t(i+a)*k+r]);
                                lo[a] = _mm256_fmadd_pd(v,l,lo[a]);
                                hi[a] = _mm256_fmadd_pd(v,h,hi[a]);
                            }
                        }
                        for (int a=0; a<4; ++a) {
                            auto bound = [](__m256d l, __m256d h) {
                                return _mm256_insertf128_ps(
                                    _mm256_castps128_ps256(_mm256_cvtpd_ps(l)),
                                    _mm256_cvtpd_ps(h),1);
                            };
                            auto dot = bound(_mm256_sub_pd(lo[a],radius),
                                             _mm256_sub_pd(hi[a],radius));
                            auto upper = bound(_mm256_add_pd(lo[a],radius),
                                               _mm256_add_pd(hi[a],radius));
                            unsigned mask = unsigned(~_mm256_movemask_ps(_mm256_castsi256_ps(
                                _mm256_cmpeq_epi32(_mm256_castps_si256(dot),
                                                   _mm256_castps_si256(upper))))) & 255u;
                            if (mask) {
                                alignas(32) float values[8];
                                _mm256_store_ps(values,dot);
                                for (;mask;mask&=mask-1) {
                                    int b = std::countr_zero(mask);
                                    values[b]=integerDot(x+std::size_t(i+a)*k+start,
                                        w+std::size_t(start)*columns+j+b,columns);
                                }
                                dot = _mm256_load_ps(values);
                            }
                            tileSum[a] = _mm256_add_ps(tileSum[a],dot);
                        }
                    }
                    for (int a=0; a<4; ++a)
                        spill[a] = _mm256_add_ps(spill[a],tileSum[a]);
                }
                for (int a=0; a<4; ++a)
                    total[a] = p ? _mm256_add_ps(total[a],spill[a]) : spill[a];
            }
            for (int a=0; a<4; ++a)
                _mm256_storeu_ps(dest+std::size_t(i+a)*columns+j,total[a]);
        }
    }
    return 0;
}
