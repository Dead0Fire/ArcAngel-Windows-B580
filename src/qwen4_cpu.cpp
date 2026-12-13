#include "qwen4_cpu.h"
#include "quant_tables.h"

#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
static bool win_has_avx2_fma_f16c() {
    int r1[4] = {0}, r7[4] = {0};
    __cpuid(r1, 1);
    const bool osxsave = (r1[2] & (1 << 27)) != 0;
    const bool fma = (r1[2] & (1 << 12)) != 0;
    const bool f16c = (r1[2] & (1 << 29)) != 0;
    if (!osxsave || !fma || !f16c) return false;
    if ((_xgetbv(0) & 6) != 6) return false;
    __cpuidex(r7, 7, 0);
    return (r7[1] & (1 << 5)) != 0;
}
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink::qwen4 {

namespace {

// the repacked & raw expert layouts of qwen4.cpp
constexpr uint32_t IQ2_XXS = 16, IQ2_XS = 17, IQ2_S = 22, IQ1_M = 29;
constexpr uint32_t IQ2_XXSE = 2016, IQ2_XSE = 2017, IQ2_SE = 2022, IQ1_ME = 2029;
constexpr uint32_t IQ3_XXSR = 2018, IQ3_SR = 2021, IQ4_XSR = 2023;
constexpr uint32_t Q4_KE = 2032, Q5_KE = 2033, Q6_KE = 2034;

inline uint16_t rd16c(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
inline uint32_t rd32c(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
inline uint32_t ksign8c(uint32_t s7) { return s7 | ((uint32_t) (__builtin_popcount(s7) & 1) << 7); }
inline uint32_t byte_mask4c(uint32_t m4) {
    return ((m4 & 1u) ? 0xFFu : 0u) | ((m4 & 2u) ? 0xFF00u : 0u) | ((m4 & 4u) ? 0xFF0000u : 0u) | ((m4 & 8u) ? 0xFF000000u : 0u);
}
inline uint32_t signed4c(uint32_t g, uint32_t mask) { return (g ^ mask) + (mask & 0x01010101u); }

// signed int8[32] w . signed int8[32] x -> two int32 sums (lo 16, hi 16) via AVX2 abs/sign + maddubs (exact for |w| <= 127)
__attribute__((target("avx2,fma"))) inline void sdot32_split(__m256i w, __m256i x, int & s0, int & s1) {
    const __m256i aw = _mm256_abs_epi8(w);
    const __m256i sx = _mm256_sign_epi8(x, w);
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1));
    const __m128i lo = _mm256_castsi256_si128(p), hi = _mm256_extracti128_si256(p, 1);
    const __m128i lo2 = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, 0x4E));
    s0 = _mm_cvtsi128_si32(_mm_add_epi32(lo2, _mm_shuffle_epi32(lo2, 0xB1)));
    const __m128i hi2 = _mm_add_epi32(hi, _mm_shuffle_epi32(hi, 0x4E));
    s1 = _mm_cvtsi128_si32(_mm_add_epi32(hi2, _mm_shuffle_epi32(hi2, 0xB1)));
}

__attribute__((target("avx2,fma"))) inline int sdot32_all(__m256i w, __m256i x) {
    const __m256i aw = _mm256_abs_epi8(w);
    const __m256i sx = _mm256_sign_epi8(x, w);
    const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1));
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}

inline void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__attribute__((target("avx2,fma,f16c"))) inline float h2f(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return _cvtsh_ss(v);
}

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// 32 unsigned values (u8) . 32 int8: 8 int32 partial sums (lanes 0-3: values 0-15, 4-7: values 16-31)
__attribute__((target("avx2,fma"))) inline __m256i udot32(__m256i w, __m256i x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
}

// the nibbles of a Q4_KE / Q5_KE block (byte k: values k, 16 + k) as 32 bytes in value order
__attribute__((target("avx2,fma"))) inline __m256i nib32(const uint8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p);
    const __m128i m = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}

// bit i of qh -> 0x10 in byte i
__attribute__((target("avx2,fma"))) inline __m256i hibits32(uint32_t qh) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh), sh), bm);
    return _mm256_and_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(0x10));
}

// activations: int8 values with a float scale per 32 (as the GPU's: per 256 measured KL 0.013 against 0.009), int sums
// per 16 and per 32 values (the offset / min terms)
struct XK {
    const int8_t * q;
    const float * d;       // per 32
    const int16_t * bs;    // per 16
    const int16_t * bs32;  // per 32
    const float * fs;      // per 32: the sum of the float values (the min terms, exactly as the GPU's)
    const float * ds16;    // per 16: scale x the int sum (the Q6 offset terms)
};

__attribute__((target("avx2,fma"))) inline int hsum_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}
__attribute__((target("avx2,fma"))) inline int hsum_i32x4(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}

// the 8 six-bit scales and mins of a K-quant superblock (12 bytes) as bytes (llama.cpp's unpacking)
inline void unpack_k4(const uint8_t * q, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u[4];
    std::memcpy(u, q, 12);
    const uint32_t m1 = 0x3f3f3f3f, m2 = 0x0f0f0f0f, m3 = 0x03030303;
    u[3] = ((u[2] >> 4) & m2) | (((u[1] >> 6) & m3) << 4);
    const uint32_t ua = u[1] & m1;
    u[1] = (u[2] & m2) | (((u[0] >> 6) & m3) << 4);
    u[2] = ua;
    u[0] &= m1;
    std::memcpy(sc, u, 8);
    std::memcpy(mn, u + 2, 8);
}

// one row of a Q4_KE / Q5_KE matrix (R rows, cols values) . nt activations: out[t] += the dot product. The block
// scales go into the integer multiply-adds; one float product per 256 values.
template <bool Q5, int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q45(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * qh = Q5 ? mat + (size_t) R * nb * 16 + (size_t) r * nb * 4 : nullptr;
    const uint8_t * hd = mat + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r * nsb * 16;
    __m256 acc[nt], minv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = minv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * h = hd + sb * 16;
        const float d = h2f(h), dm = h2f(h + 2);
        alignas(16) uint8_t sc[8], mn[8];
        unpack_k4(h + 4, sc, mn);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            __m256i w = nib32(nib + ib * 16);
            if constexpr (Q5) {
                uint32_t hb;
                std::memcpy(&hb, qh + ib * 4, 4);
                w = _mm256_or_si256(w, hibits32(hb));
            }
            const __m256i scv = _mm256_set1_epi16((int16_t) sc[j]);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
            }
        }
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(dm));
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            minv[t] = _mm256_fmadd_ps(mv, _mm256_loadu_ps(x[t].fs + sb * 8), minv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(minv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

// one row of a Q6_KE matrix: values q - 32, an int8 scale per 16 values; the 64 low and 32 high bytes of each half
// superblock loaded once for its 4 blocks
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q6(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nsb = cols / 256;
    const uint8_t * ql = mat + (size_t) r * nsb * 128;
    const uint8_t * qh = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64;
    const uint8_t * ms = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18;
    __m256 acc[nt], offv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = offv[t] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x03);
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * l0 = ql + sb * 128, * h0 = qh + sb * 64, * s = ms + sb * 18;
        const float d = h2f(s + 16);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int n = 0; n < 2; ++n) {
            const __m256i la = _mm256_loadu_si256((const __m256i *) (l0 + n * 64));
            const __m256i lb = _mm256_loadu_si256((const __m256i *) (l0 + n * 64 + 32));
            const __m256i hw = _mm256_loadu_si256((const __m256i *) (h0 + n * 32));
            const __m256i lo[4] = {_mm256_and_si256(la, m4), _mm256_and_si256(lb, m4), _mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                   _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4)};
            for (int qq = 0; qq < 4; ++qq) {
                const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hw, 2 * qq), m2), 4);
                const __m256i w = _mm256_or_si256(lo[qq], hi);
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2 + 1]),
                                                     _mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2]));
                const size_t ib = sb * 8 + n * 4 + qq;
                for (int t = 0; t < nt; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                    asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
                }
            }
        }
        // the -32 offset: 32 d sum over the 16-value groups of scale x (activation scale x int sum)
        const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
        const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
        const __m256 dv = _mm256_set1_ps(d), d32 = _mm256_set1_ps(32.0f * d);
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
            offv[t] = _mm256_fmadd_ps(o, d32, offv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(offv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

// AVX2/FMA row dot products for IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXSR, IQ3_SR, IQ4_XSR
template <uint32_t FMT, int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    float acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = 0.0f;

    const uint8_t * p0 = nullptr, * p1 = nullptr, * p2 = nullptr;
    if constexpr (FMT == IQ3_XXSR) {
        p0 = mat + (size_t) r * nb * 8;
        p1 = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
        p2 = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 2;
    } else if constexpr (FMT == IQ3_SR) {
        p0 = mat + (size_t) r * nb * 8;
        p1 = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
        p2 = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 14;
    } else if constexpr (FMT == IQ4_XSR) {
        p0 = mat + (size_t) r * nb * 16;
        p1 = mat + (size_t) R * nb * 16 + (size_t) r * nsb * 8;
    } else if constexpr (FMT == IQ2_XXS) {
        p0 = mat + (size_t) r * nsb * 66;
    } else if constexpr (FMT == IQ2_XXSE) {
        p0 = mat + (size_t) r * nb * 8;
        p1 = mat + (size_t) R * nb * 8 + (size_t) r * nsb * 2;
    } else if constexpr (FMT == IQ2_XS) {
        p0 = mat + (size_t) r * nsb * 74;
    } else if constexpr (FMT == IQ2_XSE) {
        p0 = mat + (size_t) r * nb * 8;
        p1 = mat + (size_t) R * nb * 8 + (size_t) r * nsb * 10;
    } else if constexpr (FMT == IQ2_S) {
        p0 = mat + (size_t) r * nsb * 82;
    } else if constexpr (FMT == IQ2_SE) {
        p0 = mat + (size_t) r * nb * 8;
        p1 = mat + (size_t) R * nb * 8 + (size_t) r * nsb * 18;
    } else if constexpr (FMT == IQ1_M) {
        p0 = mat + (size_t) r * nsb * 56;
    } else if constexpr (FMT == IQ1_ME) {
        p0 = mat + (size_t) r * nb * 4;
        p1 = mat + (size_t) R * nb * 4 + (size_t) r * nb * 2;
        p2 = mat + (size_t) R * nb * 6 + (size_t) r * nsb * 8;
    }

    for (size_t ib = 0; ib < nb; ++ib) {
        alignas(32) uint32_t ww[8];
        float s0 = 0.0f, s1 = 0.0f;
        constexpr bool split_sc = (FMT == IQ2_XS || FMT == IQ2_XSE || FMT == IQ2_S || FMT == IQ2_SE || FMT == IQ1_M || FMT == IQ1_ME);
        if constexpr (FMT == IQ3_XXSR) {
            uint64_t qs;
            std::memcpy(&qs, p0 + 8 * ib, 8);
            const uint32_t a = rd32c(p1 + 4 * ib);
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = ksign8c((a >> (7 * l)) & 127);
                ww[2 * l]     = signed4c(ink::tables::iq3xxs_grid[(qs >> (16 * l)) & 0xFF], byte_mask4c(sg & 0xF));
                ww[2 * l + 1] = signed4c(ink::tables::iq3xxs_grid[(qs >> (16 * l + 8)) & 0xFF], byte_mask4c(sg >> 4));
            }
            s0 = h2f(p2 + 2 * (ib / 8)) * (0.5f + (float) (a >> 28)) * 0.5f;
        } else if constexpr (FMT == IQ3_SR) {
            uint64_t qs;
            std::memcpy(&qs, p0 + 8 * ib, 8);
            const uint32_t sg = rd32c(p1 + 4 * ib);
            const uint8_t * mt = p2 + 14 * (ib / 8);
            const int c = (int) (ib % 8);
            const uint32_t qh = mt[c];
            for (int l = 0; l < 4; ++l) {
                const uint32_t s = (sg >> (8 * l)) & 0xFF;
                const uint32_t i0 = (uint32_t) ((qs >> (16 * l)) & 0xFF), i1 = (uint32_t) ((qs >> (16 * l + 8)) & 0xFF);
                ww[2 * l]     = signed4c(ink::tables::iq3s_grid[i0 | ((qh << (8 - 2 * l)) & 256)], byte_mask4c(s & 0xF));
                ww[2 * l + 1] = signed4c(ink::tables::iq3s_grid[i1 | ((qh << (7 - 2 * l)) & 256)], byte_mask4c(s >> 4));
            }
            s0 = h2f(mt + 12) * (float) (1 + 2 * ((mt[8 + c / 2] >> (4 * (c % 2))) & 0xF));
        } else if constexpr (FMT == IQ4_XSR) {
            const uint8_t * qw = p0 + 16 * ib;
            const uint8_t * mt = p1 + 8 * (ib / 8);
            const int c = (int) (ib % 8);
            const uint32_t sh = rd16c(mt + 2);
            const int ls = ((mt[4 + c / 2] >> (4 * (c % 2))) & 0xF) | (((sh >> (2 * c)) & 3) << 4);
            int8_t * wb = (int8_t *) ww;
            for (int j = 0; j < 16; ++j) {
                wb[j]      = ink::tables::kvalues_iq4nl[qw[j] & 0xF];
                wb[16 + j] = ink::tables::kvalues_iq4nl[qw[j] >> 4];
            }
            s0 = h2f(mt) * (float) (ls - 32);
        } else if constexpr (FMT == IQ2_XXS) {
            const uint8_t * b = p0 + (ib / 8) * 66;
            const int c = (int) (ib % 8);
            const uint32_t a0 = rd32c(b + 2 + 8 * c), a1 = rd32c(b + 6 + 8 * c);
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = ink::tables::iq2xxs_grid[(a0 >> (8 * l)) & 0xFF];
                const uint32_t sg = ksign8c((a1 >> (7 * l)) & 127);
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg >> 4));
            }
            s0 = h2f(b) * (0.5f + (float) (a1 >> 28)) * 0.25f;
        } else if constexpr (FMT == IQ2_XXSE) {
            const uint32_t a0 = rd32c(p0 + 8 * ib), a1 = rd32c(p0 + 8 * ib + 4);
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = ink::tables::iq2xxs_grid[(a0 >> (8 * l)) & 0xFF];
                const uint32_t sg = ksign8c((a1 >> (7 * l)) & 127);
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg >> 4));
            }
            s0 = h2f(p1 + 2 * (ib / 8)) * (0.5f + (float) (a1 >> 28)) * 0.25f;
        } else if constexpr (FMT == IQ2_XS) {
            const uint8_t * b = p0 + (ib / 8) * 74;
            const int c = (int) (ib % 8);
            const float d = h2f(b);
            const uint8_t s = b[66 + c];
            s0 = d * (0.5f + (float) (s & 0xF)) * 0.25f;
            s1 = d * (0.5f + (float) (s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = rd16c(b + 2 + 2 * (4 * c + l));
                const uint64_t g = ink::tables::iq2xs_grid[v & 511];
                const uint32_t sg = ksign8c(v >> 9);
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg >> 4));
            }
        } else if constexpr (FMT == IQ2_XSE) {
            const uint8_t * mt = p1 + 10 * (ib / 8);
            const float d = h2f(mt + 8);
            const uint8_t s = mt[ib % 8];
            s0 = d * (0.5f + (float) (s & 0xF)) * 0.25f;
            s1 = d * (0.5f + (float) (s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint16_t v = rd16c(p0 + 8 * ib + 2 * l);
                const uint64_t g = ink::tables::iq2xs_grid[v & 511];
                const uint32_t sg = ksign8c(v >> 9);
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg >> 4));
            }
        } else if constexpr (FMT == IQ2_S) {
            const uint8_t * b = p0 + (ib / 8) * 82;
            const int c = (int) (ib % 8);
            const float d = h2f(b);
            const uint8_t * qs = b + 2 + 4 * c, * sg = b + 34 + 4 * c;
            const uint32_t qh = b[66 + c];
            const uint8_t s = b[74 + c];
            s0 = d * (0.5f + (float) (s & 0xF)) * 0.25f;
            s1 = d * (0.5f + (float) (s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = ink::tables::iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg[l] & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg[l] >> 4));
            }
        } else if constexpr (FMT == IQ2_SE) {
            const uint8_t * qs = p0 + 8 * ib, * sg = qs + 4;
            const uint8_t * mt = p1 + 18 * (ib / 8);
            const int c = (int) (ib % 8);
            const uint32_t qh = mt[c];
            const uint8_t s = mt[8 + c];
            const float d = h2f(mt + 16);
            s0 = d * (0.5f + (float) (s & 0xF)) * 0.25f;
            s1 = d * (0.5f + (float) (s >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint64_t g = ink::tables::iq2s_grid[qs[l] | ((qh << (8 - 2 * l)) & 0x300)];
                ww[2 * l]     = signed4c((uint32_t) g, byte_mask4c(sg[l] & 0xF));
                ww[2 * l + 1] = signed4c((uint32_t) (g >> 32), byte_mask4c(sg[l] >> 4));
            }
        } else if constexpr (FMT == IQ1_M) {
            const uint8_t * b = p0 + (ib / 8) * 56;
            const int c = (int) (ib % 8);
            const uint16_t sc0 = rd16c(b + 48), sc1 = rd16c(b + 50), sc2 = rd16c(b + 52), sc3 = rd16c(b + 54);
            const uint16_t du16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = _cvtsh_ss(du16);
            const uint16_t sci = rd16c(b + 48 + 2 * (c / 2));
            const int sh = 6 * (c & 1);
            s0 = d * (float) (2 * ((sci >> (sh + 0)) & 7) + 1) * 0.125f;
            s1 = d * (float) (2 * ((sci >> (sh + 3)) & 7) + 1) * 0.125f;
            const uint8_t * qs = b + 4 * c, * qh = b + 32 + 2 * c;
            int8_t * wb = (int8_t *) ww;
            for (int l = 0; l < 4; ++l) {
                const uint8_t qhb = qh[l >> 1];
                const uint32_t idx = qs[l] | (((uint32_t) qhb << ((l & 1) ? 4 : 8)) & 0x700u);
                const int8_t dlt = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? (int8_t) -1 : (int8_t) 1;
                const uint64_t g = ink::tables::iq1s_grid[idx];
                const int8_t * gb = (const int8_t *) &g;
                for (int j = 0; j < 8; ++j) wb[8 * l + j] = (int8_t) (gb[j] * 8 + dlt);
            }
        } else if constexpr (FMT == IQ1_ME) {
            const uint8_t * qs = p0 + 4 * ib, * qh = p1 + 2 * ib, * sc = p2 + 8 * (ib / 8);
            const int c = (int) (ib % 8);
            const uint16_t sc0 = rd16c(sc), sc1 = rd16c(sc + 2), sc2 = rd16c(sc + 4), sc3 = rd16c(sc + 6);
            const uint16_t du16 = (uint16_t) ((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            const float d = _cvtsh_ss(du16);
            const uint16_t sci = rd16c(sc + 2 * (c / 2));
            const int sh = 6 * (c & 1);
            s0 = d * (float) (2 * ((sci >> (sh + 0)) & 7) + 1) * 0.125f;
            s1 = d * (float) (2 * ((sci >> (sh + 3)) & 7) + 1) * 0.125f;
            int8_t * wb = (int8_t *) ww;
            for (int l = 0; l < 4; ++l) {
                const uint8_t qhb = qh[l >> 1];
                const uint32_t idx = qs[l] | (((uint32_t) qhb << ((l & 1) ? 4 : 8)) & 0x700u);
                const int8_t dlt = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? (int8_t) -1 : (int8_t) 1;
                const uint64_t g = ink::tables::iq1s_grid[idx];
                const int8_t * gb = (const int8_t *) &g;
                for (int j = 0; j < 8; ++j) wb[8 * l + j] = (int8_t) (gb[j] * 8 + dlt);
            }
        }
        const __m256i wv = _mm256_load_si256((const __m256i *) ww);
        for (int t = 0; t < nt; ++t) {
            const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
            if constexpr (split_sc) {
                int i0, i1;
                sdot32_split(wv, xv, i0, i1);
                acc[t] += x[t].d[ib] * (s0 * (float) i0 + s1 * (float) i1);
            } else {
                acc[t] += x[t].d[ib] * s0 * (float) sdot32_all(wv, xv);
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] += acc[t];
}

template <int nt> void row_dot_t(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    switch (fmt) {
        case Q4_KE:    row_q45<false, nt>(mat, R, cols, r, x, out); break;
        case Q5_KE:    row_q45<true, nt>(mat, R, cols, r, x, out); break;
        case Q6_KE:    row_q6<nt>(mat, R, cols, r, x, out); break;
        case IQ3_XXSR: row_iq<IQ3_XXSR, nt>(mat, R, cols, r, x, out); break;
        case IQ3_SR:   row_iq<IQ3_SR, nt>(mat, R, cols, r, x, out); break;
        case IQ4_XSR:  row_iq<IQ4_XSR, nt>(mat, R, cols, r, x, out); break;
        case IQ2_XXS:  row_iq<IQ2_XXS, nt>(mat, R, cols, r, x, out); break;
        case IQ2_XXSE: row_iq<IQ2_XXSE, nt>(mat, R, cols, r, x, out); break;
        case IQ2_XS:   row_iq<IQ2_XS, nt>(mat, R, cols, r, x, out); break;
        case IQ2_XSE:  row_iq<IQ2_XSE, nt>(mat, R, cols, r, x, out); break;
        case IQ2_S:    row_iq<IQ2_S, nt>(mat, R, cols, r, x, out); break;
        case IQ2_SE:   row_iq<IQ2_SE, nt>(mat, R, cols, r, x, out); break;
        case IQ1_M:    row_iq<IQ1_M, nt>(mat, R, cols, r, x, out); break;
        case IQ1_ME:   row_iq<IQ1_ME, nt>(mat, R, cols, r, x, out); break;
    }
}

void row_dot(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, int nt, const XK * x, float * out) {
    while (nt > 0) {
        const int c = std::min(nt, 4);
        switch (c) {
            case 1: row_dot_t<1>(fmt, mat, R, cols, r, x, out); break;
            case 2: row_dot_t<2>(fmt, mat, R, cols, r, x, out); break;
            case 3: row_dot_t<3>(fmt, mat, R, cols, r, x, out); break;
            case 4: row_dot_t<4>(fmt, mat, R, cols, r, x, out); break;
        }
        x += c;
        out += c;
        nt -= c;
    }
}

// n floats -> int8 with a scale per 32 and sums per 16 and per 32
__attribute__((target("avx2,fma"))) void quant_k(const float * v, int n, int8_t * q, float * d, int16_t * bs, int16_t * bs32, float * fs,
                                                 float * ds16) {
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / 32; ++b) {
        const float * vb = v + 32 * b;
        const __m256 v0 = _mm256_loadu_ps(vb), v1 = _mm256_loadu_ps(vb + 8), v2 = _mm256_loadu_ps(vb + 16), v3 = _mm256_loadu_ps(vb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sgn, v0), _mm256_andnot_ps(sgn, v1)),
                                  _mm256_max_ps(_mm256_andnot_ps(sgn, v2), _mm256_andnot_ps(sgn, v3)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float am = _mm_cvtss_f32(m4), dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
        d[b] = dd;
        fs[b] = hsum(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
        const __m256 iv = _mm256_set1_ps(id);
        const __m256i a0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, iv)), a1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, iv));
        const __m256i a2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, iv)), a3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, iv));
        const int s01 = hsum_i32(_mm256_add_epi32(a0, a1)), s23 = hsum_i32(_mm256_add_epi32(a2, a3));
        bs[2 * b] = (int16_t) s01;
        bs[2 * b + 1] = (int16_t) s23;
        bs32[b] = (int16_t) (s01 + s23);
        ds16[2 * b] = dd * (float) s01;
        ds16[2 * b + 1] = dd * (float) s23;
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0xD8), p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a2, a3), 0xD8);
        const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) (q + 32 * b), p8);
    }
}

}  // namespace

static bool cpu_fmt_ok(uint32_t f) {
    return f == Q4_KE || f == Q5_KE || f == Q6_KE || f == IQ3_XXSR || f == IQ3_SR || f == IQ4_XSR ||
           f == IQ2_XXS || f == IQ2_XS || f == IQ2_S || f == IQ1_M ||
           f == IQ2_XXSE || f == IQ2_XSE || f == IQ2_SE || f == IQ1_ME;
}

bool CpuMoe::supports(uint32_t g, uint32_t d) {
#ifdef _WIN32
    return win_has_avx2_fma_f16c() && cpu_fmt_ok(g) && cpu_fmt_ok(d);
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
           cpu_fmt_ok(g) && cpu_fmt_ok(d);
#endif
}

CpuMoe::CpuMoe(int threads) {
    if (threads <= 0) threads = getenv("Q4_CPU_THREADS") ? atoi(getenv("Q4_CPU_THREADS")) : 0;
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

CpuMoe::~CpuMoe() {
    stop_ = true;
    gen_.fetch_add(1);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuMoe::worker() {
    uint32_t seen = 0;
    for (;;) {
        // spin a little (the next layer's job comes within ~0.3 ms while decoding), then sleep
        uint32_t g;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 400000) _mm_pause();  // ~several ms: decode layers come every ~0.3 ms
            else gen_.wait(seen);
        }
        seen = g;
        if (stop_) return;
        for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMoe::parallel(int n, const std::function<void(int, int)> & fn) {
    job_ = fn;
    job_n_ = n;
    job_chunk_ = 1;
    next_ = 0;
    done_ = 0;
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
    for (int i; (i = next_.fetch_add(job_chunk_)) < job_n_;) job_(i, std::min(job_n_, i + job_chunk_));
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuMoe::run(const Layer & L, int n, const int32_t * ids, const float * w, int ldw, int T, const float * x, float * y) {
    const int D = L.D, FF = L.FF;
    std::fill(y, y + (size_t) T * D, 0.0f);
    if (n <= 0) return;
    // the tokens each expert serves
    int tl[64][8], ntl[64];
    for (int j = 0; j < n; ++j) {
        ntl[j] = 0;
        for (int t = 0; t < T; ++t)
            if (w[j * ldw + t] != 0.0f) tl[j][ntl[j]++] = t;
    }
    xq_.resize((size_t) T * D);
    xd_.resize((size_t) T * D / 32);
    xb_.resize((size_t) T * D / 16);
    xb32_.resize((size_t) T * D / 32);
    xfs_.resize((size_t) T * D / 32);
    xds_.resize((size_t) T * D / 16);
    for (int t = 0; t < T; ++t)
        quant_k(x + (size_t) t * D, D, xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16);
    act_.resize((size_t) n * T * FF);
    static const bool tprof = getenv("Q4_CPU_TPROF") != nullptr;
    static double tg = 0, td = 0;
    static int np = 0;
    const auto p0 = std::chrono::steady_clock::now();
    // gate-up: (expert, 16 rows) chunks
    constexpr int RC = 16;
    const int gch = FF / RC;
    parallel(n * gch, [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const int j = c / gch, r0 = (c % gch) * RC, ex = ids[j], nt = ntl[j];
            const uint8_t * g = L.g + (size_t) ex * L.gs, * u = L.u + (size_t) ex * L.us;
            XK xk[8];
            for (int k = 0; k < nt; ++k) {
                const int t = tl[j][k];
                xk[k] = {xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                         xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16};
            }
            for (int r = r0; r < r0 + RC; ++r) {
                float gv[8] = {}, uv[8] = {};
                row_dot(L.gfmt, g, FF, D, r, nt, xk, gv);
                row_dot(L.gfmt, u, FF, D, r, nt, xk, uv);
                for (int k = 0; k < nt; ++k) act_[((size_t) j * T + tl[j][k]) * FF + r] = gv[k] / (1.0f + std::exp(-gv[k])) * uv[k];
            }
        }
    });
    const auto p1 = std::chrono::steady_clock::now();
    aq_.resize((size_t) n * T * FF);
    ad_.resize((size_t) n * T * FF / 32);
    ab_.resize((size_t) n * T * FF / 16);
    ab32_.resize((size_t) n * T * FF / 32);
    afs_.resize((size_t) n * T * FF / 32);
    ads_.resize((size_t) n * T * FF / 16);
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < ntl[j]; ++k) {
            const size_t row = (size_t) j * T + tl[j][k];
            quant_k(act_.data() + row * FF, FF, aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16,
                    ab32_.data() + row * FF / 32, afs_.data() + row * FF / 32, ads_.data() + row * FF / 16);
        }
    // down: 32-row chunks of the output, every expert's row for every token it serves
    constexpr int DC = 32;
    parallel(D / DC, [&](int b, int e) {
        for (int c = b; c < e; ++c)
            for (int i = c * DC; i < (c + 1) * DC; ++i) {
                float acc[8] = {};
                for (int j = 0; j < n; ++j) {
                    const int nt = ntl[j];
                    XK xk[8];
                    for (int k = 0; k < nt; ++k) {
                        const size_t row = (size_t) j * T + tl[j][k];
                        xk[k] = {aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16, ab32_.data() + row * FF / 32,
                                 afs_.data() + row * FF / 32, ads_.data() + row * FF / 16};
                    }
                    float v[8] = {};
                    row_dot(L.dfmt, L.d + (size_t) ids[j] * L.ds, D, FF, i, nt, xk, v);
                    for (int k = 0; k < nt; ++k) acc[tl[j][k]] += w[j * ldw + tl[j][k]] * v[k];
                }
                for (int t = 0; t < T; ++t) y[(size_t) t * D + i] = acc[t];
            }
    });
    if (tprof) {
        const auto p2 = std::chrono::steady_clock::now();
        tg += std::chrono::duration<double, std::micro>(p1 - p0).count();
        td += std::chrono::duration<double, std::micro>(p2 - p1).count();
        if (++np % 200 == 0) {
            std::fprintf(stderr, "cpu moe phases: gate-up %.1f us, down %.1f us\n", tg / 200, td / 200);
            tg = td = 0;
        }
    }
}

}  // namespace ink::qwen4
