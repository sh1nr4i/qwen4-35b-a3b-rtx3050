#include "moe_cpu_avx.hpp"
#include "weights.hpp"
#include "../ik2/ik2_iq_tables.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace qwen4 {
namespace {

struct alignas(32) BlockQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

static inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static void quantize_q8k(const float* __restrict__ x, BlockQ8K* __restrict__ out, int n) {
    const int nb = n >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 8);
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 v128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, _MM_SHUFFLE(2, 3, 0, 1)));
        v128 = _mm_max_ps(v128, _mm_shuffle_ps(v128, v128, _MM_SHUFFLE(1, 0, 3, 2)));
        const float amax = _mm_cvtss_f32(v128);
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            std::memset(out[b].qs, 0, 256);
            std::memset(out[b].bsums, 0, 32);
            continue;
        }
        const float iscale = -127.0f / amax;
        out[b].d = -amax / 127.0f;
        const __m256 vis = _mm256_set1_ps(iscale);
        const __m128i ones8 = _mm_set1_epi8(1);
        for (int g = 0; g < 16; ++g) {
            __m256 v0 = _mm256_mul_ps(_mm256_loadu_ps(xb + (g << 4)), vis);
            __m256 v1 = _mm256_mul_ps(_mm256_loadu_ps(xb + (g << 4) + 8), vis);
            __m256i i0 = _mm256_cvtps_epi32(v0);
            __m256i i1 = _mm256_cvtps_epi32(v1);
            __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
            __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
            __m128i q8 = _mm_packs_epi16(p0, p1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + (g << 4)), q8);
            // Horizontal sum of 16 int8 -> int16
            __m128i s16 = _mm_maddubs_epi16(ones8, q8);
            __m128i s32 = _mm_madd_epi16(s16, _mm_set1_epi16(1));
            s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(1, 0, 3, 2)));
            s32 = _mm_add_epi32(s32, _mm_shuffle_epi32(s32, _MM_SHUFFLE(2, 3, 0, 1)));
            out[b].bsums[g] = static_cast<int16_t>(_mm_cvtsi128_si32(s32));
        }
    }
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline void unpack_scales_q4k(const uint8_t* __restrict__ sc, uint8_t* __restrict__ s, uint8_t* __restrict__ m) {
    for (int j = 0; j < 4; ++j) {
        s[j] = sc[j] & 63;
        m[j] = sc[j + 4] & 63;
    }
    for (int j = 4; j < 8; ++j) {
        s[j] = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m[j] = (sc[j + 4] >> 4)  | ((sc[j]     >> 6) << 4);
    }
}

static inline __m256i dpbusd_q4_q8(__m256i acc, __m256i u4, __m256i i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u4, i8);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u4, i8), ones16));
#endif
}

// 4-row zero-spill AVX-VNNI dot for M==1: loads Q8_K activation once for 4 Q4_K weight rows.
static inline void dot4_q4k_q8k_m1(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const BlockQ8K* __restrict__ y,
    int nb,
    float* __restrict__ out4)
{
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    float msum0 = 0.0f, msum1 = 0.0f, msum2 = 0.0f, msum3 = 0.0f;

    const uint8_t* wp[4] = {w0, w1, w2, w3};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const int8_t* qy = y[i].qs;
        const int16_t* bsums = y[i].bsums;

        float d[4], dm[4];
        uint8_t sc[4][8], mn[4][8];
        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = wp[r] + size_t(i) * 144;
            uint16_t dh, dmh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dmh, blk + 2, 2);
            d[r] = fp16_to_f32(dh) * dy;
            dm[r] = fp16_to_f32(dmh) * dy;
            unpack_scales_q4k(blk + 4, sc[r], mn[r]);
            int32_t mb = 0;
            for (int j = 0; j < 8; ++j) {
                mb += int32_t(mn[r][j]) * (int32_t(bsums[2 * j]) + int32_t(bsums[2 * j + 1]));
            }
            if (r == 0) msum0 += dm[0] * float(mb);
            else if (r == 1) msum1 += dm[1] * float(mb);
            else if (r == 2) msum2 += dm[2] * float(mb);
            else msum3 += dm[3] * float(mb);
        }

        for (int g = 0; g < 4; ++g) {
            const __m256i y_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + g * 64));
            const __m256i y_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + g * 64 + 32));
            const int s_lo = g * 2;
            const int s_hi = g * 2 + 1;

            auto step_row = [&](int r, __m256& acc) {
                const uint8_t* qx = wp[r] + size_t(i) * 144 + 16 + g * 32;
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx));
                const __m256i ql = _mm256_and_si256(b, low_mask);
                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(b, 4), low_mask);
                const __m256i p_lo = dpbusd_q4_q8(zero, ql, y_lo);
                const __m256i p_hi = dpbusd_q4_q8(zero, qh, y_hi);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d[r] * float(sc[r][s_lo])), _mm256_cvtepi32_ps(p_lo), acc);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d[r] * float(sc[r][s_hi])), _mm256_cvtepi32_ps(p_hi), acc);
            };
            step_row(0, acc0);
            step_row(1, acc1);
            step_row(2, acc2);
            step_row(3, acc3);
        }
    }
    out4[0] = hsum256_ps(acc0) - msum0;
    out4[1] = hsum256_ps(acc1) - msum1;
    out4[2] = hsum256_ps(acc2) - msum2;
    out4[3] = hsum256_ps(acc3) - msum3;
}

// Canonical multi-token (MT=1..4) x 2-row zero-spill AVX-VNNI Q4_K dot:
// unpacks each Q4_K weight block ONCE from DDR5 and dots against all MT tokens in registers.
template <int MT>
static inline void dot2_q4k_q8k_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const BlockQ8K* const* __restrict__ ys,
    int nb,
    float out0[MT],
    float out1[MT])
{
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0[MT], acc1[MT];
    float msum0[MT], msum1[MT];
    for (int t = 0; t < MT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        msum0[t] = 0.0f;
        msum1[t] = 0.0f;
    }

    for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = w0 + size_t(i) * 144;
        const uint8_t* b1 = w1 + size_t(i) * 144;
        uint16_t d0h, dm0h, d1h, dm1h;
        std::memcpy(&d0h, b0, 2);     std::memcpy(&dm0h, b0 + 2, 2);
        std::memcpy(&d1h, b1, 2);     std::memcpy(&dm1h, b1 + 2, 2);
        const float d0_raw = fp16_to_f32(d0h), dm0_raw = fp16_to_f32(dm0h);
        const float d1_raw = fp16_to_f32(d1h), dm1_raw = fp16_to_f32(dm1h);
        uint8_t s0[8], m0[8], s1[8], m1[8];
        unpack_scales_q4k(b0 + 4, s0, m0);
        unpack_scales_q4k(b1 + 4, s1, m1);

        for (int t = 0; t < MT; ++t) {
            const float dy = ys[t][i].d;
            const int16_t* bsums = ys[t][i].bsums;
            int32_t mb0 = 0, mb1 = 0;
            for (int j = 0; j < 8; ++j) {
                const int32_t bs = int32_t(bsums[2 * j]) + int32_t(bsums[2 * j + 1]);
                mb0 += int32_t(m0[j]) * bs;
                mb1 += int32_t(m1[j]) * bs;
            }
            msum0[t] += (dm0_raw * dy) * float(mb0);
            msum1[t] += (dm1_raw * dy) * float(mb1);
        }

        const uint8_t* qx0 = b0 + 16;
        const uint8_t* qx1 = b1 + 16;
        for (int g = 0; g < 4; ++g) {
            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx0 + g * 32));
            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qx1 + g * 32));
            const __m256i ql0 = _mm256_and_si256(raw0, low_mask);
            const __m256i qh0 = _mm256_and_si256(_mm256_srli_epi16(raw0, 4), low_mask);
            const __m256i ql1 = _mm256_and_si256(raw1, low_mask);
            const __m256i qh1 = _mm256_and_si256(_mm256_srli_epi16(raw1, 4), low_mask);
            const float ds0l = d0_raw * float(s0[g * 2]);
            const float ds0h = d0_raw * float(s0[g * 2 + 1]);
            const float ds1l = d1_raw * float(s1[g * 2]);
            const float ds1h = d1_raw * float(s1[g * 2 + 1]);

            for (int t = 0; t < MT; ++t) {
                const float dy = ys[t][i].d;
                const int8_t* qy = ys[t][i].qs + g * 64;
                const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy));
                const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 32));
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds0l * dy), _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, ql0, yl)), acc0[t]);
                acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds0h * dy), _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, qh0, yh)), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds1l * dy), _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, ql1, yl)), acc1[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(ds1h * dy), _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, qh1, yh)), acc1[t]);
            }
        }
    }
    for (int t = 0; t < MT; ++t) {
        out0[t] = hsum256_ps(acc0[t]) - msum0[t];
        out1[t] = hsum256_ps(acc1[t]) - msum1[t];
    }
}

// 4-row x MT-token Q4_K x Q8_K dot product (MT == 2 -> 8 YMM accumulators, <= 14 YMM peak, zero spill).
template <int MT>
static inline void dot4_q4k_q8k_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const BlockQ8K* const* __restrict__ ys,
    int nb,
    float out[4][MT])
{
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc[4][MT];
    float msum[4][MT];
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < MT; ++t) {
            acc[r][t] = _mm256_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }

    const uint8_t* ws[4] = {w0, w1, w2, w3};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* b[4];
        float d_raw[4], dm_raw[4];
        uint8_t sc[4][8], mn[4][8];
        for (int r = 0; r < 4; ++r) {
            b[r] = ws[r] + size_t(i) * 144;
            uint16_t dh, dmh;
            std::memcpy(&dh, b[r], 2);
            std::memcpy(&dmh, b[r] + 2, 2);
            d_raw[r] = fp16_to_f32(dh);
            dm_raw[r] = fp16_to_f32(dmh);
            unpack_scales_q4k(b[r] + 4, sc[r], mn[r]);
        }

        float dy[MT];
        for (int t = 0; t < MT; ++t) {
            dy[t] = ys[t][i].d;
            const int16_t* bsums = ys[t][i].bsums;
            int32_t mb[4] = {0, 0, 0, 0};
            for (int j = 0; j < 8; ++j) {
                const int32_t bs = int32_t(bsums[2 * j]) + int32_t(bsums[2 * j + 1]);
                mb[0] += int32_t(mn[0][j]) * bs;
                mb[1] += int32_t(mn[1][j]) * bs;
                mb[2] += int32_t(mn[2][j]) * bs;
                mb[3] += int32_t(mn[3][j]) * bs;
            }
            for (int r = 0; r < 4; ++r) {
                msum[r][t] += (dm_raw[r] * dy[t]) * float(mb[r]);
            }
        }

        for (int g = 0; g < 4; ++g) {
            for (int r = 0; r < 4; ++r) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[r] + 16 + g * 32));
                const __m256i ql = _mm256_and_si256(raw, low_mask);
                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(raw, 4), low_mask);
                const float dsl = d_raw[r] * float(sc[r][g * 2]);
                const float dsh = d_raw[r] * float(sc[r][g * 2 + 1]);
                for (int t = 0; t < MT; ++t) {
                    const int8_t* qy = ys[t][i].qs + g * 64;
                    const __m256i yl = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy));
                    acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dsl * dy[t]),
                                                _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, ql, yl)), acc[r][t]);
                    const __m256i yh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + 32));
                    acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(dsh * dy[t]),
                                                _mm256_cvtepi32_ps(dpbusd_q4_q8(zero, qh, yh)), acc[r][t]);
                }
            }
        }
    }

    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < MT; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]) - msum[r][t];
        }
    }
}

// ---- Q3_K x Q8_K AVX2 / AVX-VNNI microkernels ----
// Q3_K block = 110 bytes / 256 weights: hmask[32], qs[64], scales[12], d_fp16[2].
// Weight = d * (sc[hg] - 32) * (u3 - 4), u3 in [0..7] unsigned -> exact dpbusd(u3, y_i8) - 4*bsums[hg]!
static inline void unpack_scales_q3k(const uint8_t* __restrict__ raw, int8_t* __restrict__ sc) {
    uint32_t aux[4];
    std::memcpy(aux, raw, 12);
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const __m128i v = _mm_sub_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(aux)), _mm_set1_epi8(32));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(sc), v);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline __m256i unpack_q3k_u3(__m256i qb, __m256i hm, int sub, int g, __m256i mask03, __m256i mask04) {
    const __m256i q2 = (sub == 0) ? _mm256_and_si256(qb, mask03)
                                  : _mm256_and_si256(_mm256_srli_epi16(qb, 2 * sub), mask03);
    __m256i hb;
    if (g == 0)      hb = _mm256_and_si256(_mm256_slli_epi16(hm, 2), mask04);
    else if (g == 1) hb = _mm256_and_si256(_mm256_slli_epi16(hm, 1), mask04);
    else if (g == 2) hb = _mm256_and_si256(hm, mask04);
    else             hb = _mm256_and_si256(_mm256_srli_epi16(hm, g - 2), mask04);
    return _mm256_or_si256(q2, hb);
}

static inline void dot4_q3k_q8k_m1(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const BlockQ8K* __restrict__ y,
    int nb,
    float* __restrict__ out4)
{
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask04 = _mm256_set1_epi8(0x04);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    float bsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* wp[4] = {w0, w1, w2, w3};

    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const int8_t* qy = y[i].qs;
        const __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].bsums));
        __m256i yv[8];
        for (int g = 0; g < 8; ++g) {
            yv[g] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qy + g * 32));
        }

        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = wp[r] + size_t(i) * 110;
            if (i + 2 < nb) {
                _mm_prefetch(reinterpret_cast<const char*>(blk + 220), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(blk + 284), _MM_HINT_T0);
            }
            uint16_t dh;
            std::memcpy(&dh, blk + 108, 2);
            const float d = fp16_to_f32(dh) * dy;
            int8_t sc[16];
            unpack_scales_q3k(blk + 96, sc);

            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc)));
            const int32_t bias_i = hsum256_epi32(_mm256_madd_epi16(sc16, bs16));
            bsum[r] += d * float(-4 * bias_i);

            const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
            __m256i isum = zero;
            for (int n = 0; n < 2; ++n) {
                const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32 + n * 32));
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const __m256i u3 = unpack_q3k_u3(qb, hm, sub, g, mask03, mask04);
                    const __m256i p = dpbusd_q4_q8(zero, u3, yv[g]);
                    const __m256i scv = _mm256_set_m128i(_mm_set1_epi32(int32_t(sc[2 * g + 1])),
                                                         _mm_set1_epi32(int32_t(sc[2 * g])));
                    isum = _mm256_add_epi32(isum, _mm256_mullo_epi32(p, scv));
                }
            }
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(isum), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out4[r] = hsum256_ps(acc[r]) + bsum[r];
}

template <int MT>
static inline void dot2_q3k_q8k_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const BlockQ8K* const* __restrict__ ys,
    int nb,
    float out0[MT],
    float out1[MT])
{
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask04 = _mm256_set1_epi8(0x04);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc0[MT], acc1[MT];
    float bsum0[MT], bsum1[MT];
    for (int t = 0; t < MT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        bsum0[t] = 0.0f;
        bsum1[t] = 0.0f;
    }

    for (int i = 0; i < nb; ++i) {
        const uint8_t* b0 = w0 + size_t(i) * 110;
        const uint8_t* b1 = w1 + size_t(i) * 110;
        if (i + 2 < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(b0 + 220), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(b1 + 220), _MM_HINT_T0);
        }
        uint16_t d0h, d1h;
        std::memcpy(&d0h, b0 + 108, 2);
        std::memcpy(&d1h, b1 + 108, 2);
        const float d0_raw = fp16_to_f32(d0h), d1_raw = fp16_to_f32(d1h);
        int8_t s0[16], s1[16];
        unpack_scales_q3k(b0 + 96, s0);
        unpack_scales_q3k(b1 + 96, s1);
        const __m256i sc0_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s0)));
        const __m256i sc1_16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s1)));

        for (int t = 0; t < MT; ++t) {
            const float dy = ys[t][i].d;
            const __m256i bs16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].bsums));
            const int32_t bi0 = hsum256_epi32(_mm256_madd_epi16(sc0_16, bs16));
            const int32_t bi1 = hsum256_epi32(_mm256_madd_epi16(sc1_16, bs16));
            bsum0[t] += (d0_raw * dy) * float(-4 * bi0);
            bsum1[t] += (d1_raw * dy) * float(-4 * bi1);
        }

        const __m256i hm0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0));
        const __m256i hm1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1));
        __m256i isum0[MT], isum1[MT];
        for (int t = 0; t < MT; ++t) { isum0[t] = zero; isum1[t] = zero; }

        for (int n = 0; n < 2; ++n) {
            const __m256i qb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0 + 32 + n * 32));
            const __m256i qb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1 + 32 + n * 32));
            for (int sub = 0; sub < 4; ++sub) {
                const int g = n * 4 + sub;
                const __m256i u0 = unpack_q3k_u3(qb0, hm0, sub, g, mask03, mask04);
                const __m256i u1 = unpack_q3k_u3(qb1, hm1, sub, g, mask03, mask04);
                const __m256i scv0 = _mm256_set_m128i(_mm_set1_epi32(int32_t(s0[2 * g + 1])),
                                                      _mm_set1_epi32(int32_t(s0[2 * g])));
                const __m256i scv1 = _mm256_set_m128i(_mm_set1_epi32(int32_t(s1[2 * g + 1])),
                                                      _mm_set1_epi32(int32_t(s1[2 * g])));
                for (int t = 0; t < MT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].qs + g * 32));
                    isum0[t] = _mm256_add_epi32(isum0[t], _mm256_mullo_epi32(dpbusd_q4_q8(zero, u0, yv), scv0));
                    isum1[t] = _mm256_add_epi32(isum1[t], _mm256_mullo_epi32(dpbusd_q4_q8(zero, u1, yv), scv1));
                }
            }
        }
        for (int t = 0; t < MT; ++t) {
            const float dy = ys[t][i].d;
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0_raw * dy), _mm256_cvtepi32_ps(isum0[t]), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1_raw * dy), _mm256_cvtepi32_ps(isum1[t]), acc1[t]);
        }
    }
    for (int t = 0; t < MT; ++t) {
        out0[t] = hsum256_ps(acc0[t]) + bsum0[t];
        out1[t] = hsum256_ps(acc1[t]) + bsum1[t];
    }
}

template <int MT>
static inline void dot4_q3k_q8k_mt(
    const uint8_t* __restrict__ w0,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w3,
    const BlockQ8K* const* __restrict__ ys,
    int nb,
    float out[4][MT])
{
    const __m256i mask03 = _mm256_set1_epi8(0x03);
    const __m256i mask04 = _mm256_set1_epi8(0x04);
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc[4][MT];
    float bsum[4][MT];
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < MT; ++t) {
            acc[r][t] = _mm256_setzero_ps();
            bsum[r][t] = 0.0f;
        }
    }
    const uint8_t* ws[4] = {w0, w1, w2, w3};
    for (int i = 0; i < nb; ++i) {
        float dy[MT];
        __m256i bs16[MT];
        for (int t = 0; t < MT; ++t) {
            dy[t] = ys[t][i].d;
            bs16[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].bsums));
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = ws[r] + size_t(i) * 110;
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(blk + 220), _MM_HINT_T0);
            uint16_t dh;
            std::memcpy(&dh, blk + 108, 2);
            const float d_raw = fp16_to_f32(dh);
            int8_t sc[16];
            unpack_scales_q3k(blk + 96, sc);
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sc)));
            for (int t = 0; t < MT; ++t) {
                const int32_t bi = hsum256_epi32(_mm256_madd_epi16(sc16, bs16[t]));
                bsum[r][t] += (d_raw * dy[t]) * float(-4 * bi);
            }
            const __m256i hm = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk));
            __m256i isum[MT];
            for (int t = 0; t < MT; ++t) isum[t] = zero;
            for (int n = 0; n < 2; ++n) {
                const __m256i qb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32 + n * 32));
                for (int sub = 0; sub < 4; ++sub) {
                    const int g = n * 4 + sub;
                    const __m256i u3 = unpack_q3k_u3(qb, hm, sub, g, mask03, mask04);
                    const __m256i scv = _mm256_set_m128i(_mm_set1_epi32(int32_t(sc[2 * g + 1])),
                                                         _mm_set1_epi32(int32_t(sc[2 * g])));
                    for (int t = 0; t < MT; ++t) {
                        const __m256i yv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ys[t][i].qs + g * 32));
                        isum[t] = _mm256_add_epi32(isum[t], _mm256_mullo_epi32(dpbusd_q4_q8(zero, u3, yv), scv));
                    }
                }
            }
            for (int t = 0; t < MT; ++t) {
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(d_raw * dy[t]), _mm256_cvtepi32_ps(isum[t]), acc[r][t]);
            }
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int t = 0; t < MT; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]) + bsum[r][t];
        }
    }
}

// ---- IQ3_S / IQ4_XS x Q8_K AVX2 / AVX-VNNI microkernels ----
static const uint32_t kIQ3SGridHost[512] = {IK2_IQ3S_GRID};

struct IqSignTable {
    uint64_t v[256];
    IqSignTable() {
        for (int b = 0; b < 256; ++b) {
            uint64_t m = 0;
            for (int j = 0; j < 8; ++j) {
                m |= uint64_t((b >> j) & 1 ? 0xFF : 0x01) << (8 * j);
            }
            v[b] = m;
        }
    }
};
static const IqSignTable kIqSignTable;

// Unsigned byte x signed byte dot that never saturates int16 (Q3_K only needs <= 7).
static inline __m256i dpbusd_safe(__m256i acc, __m256i u8, __m256i i8) {
#if defined(__AVXVNNI__)
    return _mm256_dpbusd_avx_epi32(acc, u8, i8);
#else
    const __m128i ul = _mm256_castsi256_si128(u8);
    const __m128i uh = _mm256_extracti128_si256(u8, 1);
    const __m128i il = _mm256_castsi256_si128(i8);
    const __m128i ih = _mm256_extracti128_si256(i8, 1);
    __m256i p = _mm256_madd_epi16(_mm256_cvtepu8_epi16(ul), _mm256_cvtepi8_epi16(il));
    p = _mm256_add_epi32(p, _mm256_madd_epi16(_mm256_cvtepu8_epi16(uh), _mm256_cvtepi8_epi16(ih)));
    return _mm256_add_epi32(acc, p);
#endif
}

// IQ3_S is 110 bytes / 256 weights: d[2], qs[64], grid-hi[8], signs[32], scales[4].
static inline __m256i iq3s_mags32(const uint8_t* __restrict__ qs, uint8_t hib) {
    const uint32_t g0 = kIQ3SGridHost[int(qs[0]) | (((hib >> 0) & 1) << 8)];
    const uint32_t g1 = kIQ3SGridHost[int(qs[1]) | (((hib >> 1) & 1) << 8)];
    const uint32_t g2 = kIQ3SGridHost[int(qs[2]) | (((hib >> 2) & 1) << 8)];
    const uint32_t g3 = kIQ3SGridHost[int(qs[3]) | (((hib >> 3) & 1) << 8)];
    const uint32_t g4 = kIQ3SGridHost[int(qs[4]) | (((hib >> 4) & 1) << 8)];
    const uint32_t g5 = kIQ3SGridHost[int(qs[5]) | (((hib >> 5) & 1) << 8)];
    const uint32_t g6 = kIQ3SGridHost[int(qs[6]) | (((hib >> 6) & 1) << 8)];
    const uint32_t g7 = kIQ3SGridHost[int(qs[7]) | (((hib >> 7) & 1) << 8)];
    return _mm256_set_epi32(int(g7), int(g6), int(g5), int(g4), int(g3), int(g2), int(g1), int(g0));
}

static inline __m256i iq3s_sign_ctl(const uint8_t* __restrict__ signs) {
    const __m128i lo = _mm_set_epi64x(static_cast<long long>(kIqSignTable.v[signs[1]]),
                                      static_cast<long long>(kIqSignTable.v[signs[0]]));
    const __m128i hi = _mm_set_epi64x(static_cast<long long>(kIqSignTable.v[signs[3]]),
                                      static_cast<long long>(kIqSignTable.v[signs[2]]));
    return _mm256_set_m128i(hi, lo);
}

template <int MT>
static inline void dot4_iq3s_q8k(const uint8_t* __restrict__ w0,
                                 const uint8_t* __restrict__ w1,
                                 const uint8_t* __restrict__ w2,
                                 const uint8_t* __restrict__ w3,
                                 const BlockQ8K* const* __restrict__ ys,
                                 int nb,
                                 float out[4][MT])
{
    const __m256i zero = _mm256_setzero_si256();
    __m256 acc[4][MT];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < MT; ++t) acc[r][t] = _mm256_setzero_ps();
    const uint8_t* ws[4] = {w0, w1, w2, w3};

    for (int i = 0; i < nb; ++i) {
        float dy[MT];
        for (int t = 0; t < MT; ++t) dy[t] = ys[t][i].d;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = ws[r] + size_t(i) * 110;
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(blk + 220), _MM_HINT_T0);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d_raw = fp16_to_f32(dh);
            __m256i isum[MT];
            for (int t = 0; t < MT; ++t) isum[t] = zero;
            for (int g = 0; g < 8; ++g) {
                const __m256i mags = iq3s_mags32(blk + 2 + 8 * g, blk[66 + g]);
                const __m256i sctl = iq3s_sign_ctl(blk + 74 + 4 * g);
                const int sc = (blk[106 + (g >> 1)] >> (4 * (g & 1))) & 15;
                const __m256i scale = _mm256_set1_epi32(1 + 2 * sc);
                for (int t = 0; t < MT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(ys[t][i].qs + g * 32));
                    const __m256i ysigned = _mm256_sign_epi8(yv, sctl);
                    isum[t] = _mm256_add_epi32(isum[t], _mm256_mullo_epi32(dpbusd_safe(zero, mags, ysigned), scale));
                }
            }
            for (int t = 0; t < MT; ++t) {
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(d_raw * dy[t]), _mm256_cvtepi32_ps(isum[t]), acc[r][t]);
            }
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < MT; ++t) out[r][t] = hsum256_ps(acc[r][t]);
}

static inline void dot4_iq3s_q8k_m1(
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3,
    const BlockQ8K* y, int nb, float out4[4]) {
    const BlockQ8K* ys[1] = {y};
    float tmp[4][1];
    dot4_iq3s_q8k<1>(w0, w1, w2, w3, ys, nb, tmp);
    for (int r = 0; r < 4; ++r) out4[r] = tmp[r][0];
}

// IQ4_XS is 136 bytes / 256 weights: d[2], scales-hi[2], scales-lo[4], qs[128].
static constexpr int8_t kIq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline __m256i iq4xs_weights32(const uint8_t* __restrict__ qs) {
    const __m128i tbl = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIq4nlValues));
    const __m256i table = _mm256_set_m128i(tbl, tbl);
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_and_si128(q, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), _mm_set1_epi8(0x0F));
    const __m256i idx_lo = _mm256_castsi128_si256(lo);
    const __m256i idx_hi = _mm256_inserti128_si256(_mm256_setzero_si256(), hi, 1);
    const __m256i v_lo = _mm256_shuffle_epi8(table, idx_lo);
    const __m256i v_hi = _mm256_shuffle_epi8(table, idx_hi);
    return _mm256_blend_epi32(v_lo, v_hi, 0xF0);
}

template <int MT>
static inline void dot4_iq4xs_q8k(const uint8_t* __restrict__ w0,
                                  const uint8_t* __restrict__ w1,
                                  const uint8_t* __restrict__ w2,
                                  const uint8_t* __restrict__ w3,
                                  const BlockQ8K* const* __restrict__ ys,
                                  int nb,
                                  float out[4][MT])
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi8(1);
    __m256 acc[4][MT];
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < MT; ++t) acc[r][t] = _mm256_setzero_ps();
    const uint8_t* ws[4] = {w0, w1, w2, w3};

    for (int i = 0; i < nb; ++i) {
        float dy[MT];
        for (int t = 0; t < MT; ++t) dy[t] = ys[t][i].d;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* blk = ws[r] + size_t(i) * 136;
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char*>(blk + 272), _MM_HINT_T0);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d_raw = fp16_to_f32(dh);
            const uint32_t sh = uint32_t(blk[2]) | (uint32_t(blk[3]) << 8);
            __m256i isum[MT];
            for (int t = 0; t < MT; ++t) isum[t] = zero;
            for (int g = 0; g < 8; ++g) {
                const __m256i wq = iq4xs_weights32(blk + 8 + 16 * g);
                const __m256i neg = _mm256_cmpgt_epi8(zero, wq);
                const __m256i corr_mask = _mm256_and_si256(neg, one);
                const int ls = ((blk[4 + (g >> 1)] >> (4 * (g & 1))) & 15) | (int((sh >> (2 * g)) & 3u) << 4);
                const __m256i scale = _mm256_set1_epi32(ls - 32);
                for (int t = 0; t < MT; ++t) {
                    const __m256i yv = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(ys[t][i].qs + g * 32));
                    const __m256i raw = dpbusd_safe(zero, wq, yv);
                    const __m256i corr = dpbusd_safe(zero, corr_mask, yv);
                    const __m256i dot = _mm256_sub_epi32(raw, _mm256_slli_epi32(corr, 8));
                    isum[t] = _mm256_add_epi32(isum[t], _mm256_mullo_epi32(dot, scale));
                }
            }
            for (int t = 0; t < MT; ++t) {
                acc[r][t] = _mm256_fmadd_ps(_mm256_set1_ps(d_raw * dy[t]), _mm256_cvtepi32_ps(isum[t]), acc[r][t]);
            }
        }
    }
    for (int r = 0; r < 4; ++r)
        for (int t = 0; t < MT; ++t) out[r][t] = hsum256_ps(acc[r][t]);
}

static inline void dot4_iq4xs_q8k_m1(
    const uint8_t* w0, const uint8_t* w1, const uint8_t* w2, const uint8_t* w3,
    const BlockQ8K* y, int nb, float out4[4]) {
    const BlockQ8K* ys[1] = {y};
    float tmp[4][1];
    dot4_iq4xs_q8k<1>(w0, w1, w2, w3, ys, nb, tmp);
    for (int r = 0; r < 4; ++r) out4[r] = tmp[r][0];
}

static inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

struct UniqueExp {
    int id;
    const uint8_t* ptr;
    int n_tok;
    int tok_idx[8];
    float tok_w[8];
};

// Persistent grow-only worker pool with Wave-104 zero-barrier pipelined Phase 1 -> Phase 2
// dynamic atomic tile work-stealing across Alder Lake 4P+4E physical cores.
struct ColdMoeWorkerPool {
    static constexpr int kMaxThreads = 12;
    static constexpr int kGuTilesPerExp = 16;  // 512 / 16 = 32 rows/tile
    static constexpr int kDnTilesPerExp = 16;  // 2048 / 16 = 128 rows/tile

    int n_threads = 0;
    std::vector<std::thread> workers;

    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> next_gu{0};
    alignas(64) std::atomic<int> next_dn{0};
    alignas(64) std::atomic<int> dn_ready_cnt{0};
    alignas(64) std::atomic<int> dn_ready_exp[64];
    alignas(64) std::atomic<int> gu_rem[64];
    alignas(64) std::atomic<bool> shutdown_flag{false};
    alignas(64) std::atomic<int> sleeping_cnt{0};
    struct alignas(64) TouchedSlot { uint8_t v = 0; };
    TouchedSlot touched[kMaxThreads];

    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;

    // Current dispatch state (owned by pool; written before job_gen increment)
    UniqueExp uniq_buf[64];
    std::vector<BlockQ8K> qx_buf;
    std::vector<float> mid_f_buf;
    std::vector<BlockQ8K> qmid_buf;
    std::vector<float> thread_out_buf;

    const UniqueExp* uniq = nullptr;
    int n_uniq = 0;
    int M = 0;
    int width = 0;
    int ff_dim = 0;
    int nb_w = 0;
    int nb_ff = 0;
    size_t gate_row_bytes = 0;
    size_t down_row_bytes = 0;
    size_t gate_bytes = 0;
    const BlockQ8K* qx = nullptr;
    float* mid_f = nullptr;
    BlockQ8K* qmid = nullptr;
    float* thread_out = nullptr;
    size_t out_stride = 0;
    float* out_host = nullptr;
    bool accumulate = false;
    uint32_t gu_type = QUANT_Q4_K;
    uint32_t dn_type = QUANT_Q4_K;
    bool active_async = false;
    bool tid0_ran = false;

    static void pin_to_core(int cpu_id) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }

    void ensure_started(int req_threads) {
        if (n_threads > 0) return;
        n_threads = std::clamp(req_threads, 1, kMaxThreads);
        // Physical cores on i5-12450HX (4P + 4E): 0,2,4,6 (P), 8,9,10,11 (E), then SMT 1,3,5,7.
        // Spawn all n_threads dedicated workers (including P-core 0!) so dispatch_async engages
        // 100% of physical P+E cores immediately while the main thread submits CUDA/PCIe work.
        static constexpr int kCoreOrder[12] = {0, 2, 4, 6, 8, 9, 10, 11, 1, 3, 5, 7};
        const int hw = std::max(1, int(std::thread::hardware_concurrency()));
        workers.reserve(n_threads);
        static const int spin_iters = []() {
            if (const char* env = std::getenv("TINTERO_QWEN4_CPU_SPIN"); env && *env) {
                return std::clamp(std::atoi(env), 0, 16000);
            }
            return 4000; // ~150us spin: keeps workers hot across 14K+ context GPU layers without futex wake stalls
        }();
        for (int tid = 0; tid < n_threads; ++tid) {
            int cpu = kCoreOrder[tid % 12] % hw;
            workers.emplace_back([this, tid, cpu]() {
                pin_to_core(cpu);
                uint64_t seen = 0;
                while (true) {
                    // Brief spin to catch back-to-back layers with low wake latency
                    uint64_t g = job_gen.load(std::memory_order_acquire);
                    if (g == seen) {
                        for (int spin = 0; spin < spin_iters; ++spin) {
                            _mm_pause();
                            g = job_gen.load(std::memory_order_acquire);
                            if (g != seen || shutdown_flag.load(std::memory_order_relaxed)) break;
                        }
                    }
                    if (g == seen) {
                        sleeping_cnt.fetch_add(1, std::memory_order_seq_cst);
                        std::unique_lock<std::mutex> lk(sleep_mtx);
                        sleep_cv.wait(lk, [&]() {
                            return job_gen.load(std::memory_order_seq_cst) != seen ||
                                   shutdown_flag.load(std::memory_order_acquire);
                        });
                        g = job_gen.load(std::memory_order_acquire);
                        sleeping_cnt.fetch_sub(1, std::memory_order_release);
                    }
                    if (shutdown_flag.load(std::memory_order_acquire)) break;
                    seen = g;
                    run_worker(tid);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    ~ColdMoeWorkerPool() {
        if (active_async) wait();
        shutdown_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mtx);
        }
        sleep_cv.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    template <bool Q3K>
    void process_gu_tile_impl(int u, int r0, int r_end) const {
        const UniqueExp& E = uniq[u];
        const uint8_t* gate_ptr = E.ptr;
        const uint8_t* up_ptr   = E.ptr + gate_bytes;
        const int nt = E.n_tok;

        if (nt == 1) {
            const int m = E.tok_idx[0];
            const BlockQ8K* qx_m = qx + size_t(m) * nb_w;
            float* mid_dst = mid_f + (size_t(u) * M + m) * ff_dim;
            int r = r0;
            for (; r + 3 < r_end; r += 4) {
                float gv[4], uv[4];
                if constexpr (Q3K) {
                    dot4_q3k_q8k_m1(
                        gate_ptr + size_t(r)     * gate_row_bytes,
                        gate_ptr + size_t(r + 1) * gate_row_bytes,
                        gate_ptr + size_t(r + 2) * gate_row_bytes,
                        gate_ptr + size_t(r + 3) * gate_row_bytes,
                        qx_m, nb_w, gv);
                    dot4_q3k_q8k_m1(
                        up_ptr + size_t(r)     * gate_row_bytes,
                        up_ptr + size_t(r + 1) * gate_row_bytes,
                        up_ptr + size_t(r + 2) * gate_row_bytes,
                        up_ptr + size_t(r + 3) * gate_row_bytes,
                        qx_m, nb_w, uv);
                } else {
                    dot4_q4k_q8k_m1(
                        gate_ptr + size_t(r)     * gate_row_bytes,
                        gate_ptr + size_t(r + 1) * gate_row_bytes,
                        gate_ptr + size_t(r + 2) * gate_row_bytes,
                        gate_ptr + size_t(r + 3) * gate_row_bytes,
                        qx_m, nb_w, gv);
                    dot4_q4k_q8k_m1(
                        up_ptr + size_t(r)     * gate_row_bytes,
                        up_ptr + size_t(r + 1) * gate_row_bytes,
                        up_ptr + size_t(r + 2) * gate_row_bytes,
                        up_ptr + size_t(r + 3) * gate_row_bytes,
                        qx_m, nb_w, uv);
                }
                mid_dst[r]     = silu_f(gv[0]) * uv[0];
                mid_dst[r + 1] = silu_f(gv[1]) * uv[1];
                mid_dst[r + 2] = silu_f(gv[2]) * uv[2];
                mid_dst[r + 3] = silu_f(gv[3]) * uv[3];
            }
            for (; r < r_end; ++r) {
                const BlockQ8K* ys[1] = {qx_m};
                float g0[1], g1[1], u0[1], u1[1];
                if constexpr (Q3K) {
                    dot2_q3k_q8k_mt<1>(gate_ptr + size_t(r) * gate_row_bytes, gate_ptr + size_t(r) * gate_row_bytes, ys, nb_w, g0, g1);
                    dot2_q3k_q8k_mt<1>(up_ptr + size_t(r) * gate_row_bytes, up_ptr + size_t(r) * gate_row_bytes, ys, nb_w, u0, u1);
                } else {
                    dot2_q4k_q8k_mt<1>(gate_ptr + size_t(r) * gate_row_bytes, gate_ptr + size_t(r) * gate_row_bytes, ys, nb_w, g0, g1);
                    dot2_q4k_q8k_mt<1>(up_ptr + size_t(r) * gate_row_bytes, up_ptr + size_t(r) * gate_row_bytes, ys, nb_w, u0, u1);
                }
                mid_dst[r] = silu_f(g0[0]) * u0[0];
            }
        } else {
            // Process tokens in chunks of up to 4 (amortizes DDR5 reads by 2x..4x!)
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int mt = std::min(4, nt - t0);
                const BlockQ8K* ys[4];
                float* mid_ptrs[4];
                for (int k = 0; k < mt; ++k) {
                    const int m = E.tok_idx[t0 + k];
                    ys[k] = qx + size_t(m) * nb_w;
                    mid_ptrs[k] = mid_f + (size_t(u) * M + m) * ff_dim;
                }
                auto run_mt = [&](auto tag) {
                    constexpr int MT = decltype(tag)::value;
                    for (int r = r0; r < r_end; r += 2) {
                        const uint8_t* g0p = gate_ptr + size_t(r) * gate_row_bytes;
                        const uint8_t* g1p = gate_ptr + size_t(std::min(r + 1, r_end - 1)) * gate_row_bytes;
                        const uint8_t* u0p = up_ptr   + size_t(r) * gate_row_bytes;
                        const uint8_t* u1p = up_ptr   + size_t(std::min(r + 1, r_end - 1)) * gate_row_bytes;
                        float g0[MT], g1[MT], u0[MT], u1[MT];
                        if constexpr (Q3K) {
                            dot2_q3k_q8k_mt<MT>(g0p, g1p, ys, nb_w, g0, g1);
                            dot2_q3k_q8k_mt<MT>(u0p, u1p, ys, nb_w, u0, u1);
                        } else {
                            dot2_q4k_q8k_mt<MT>(g0p, g1p, ys, nb_w, g0, g1);
                            dot2_q4k_q8k_mt<MT>(u0p, u1p, ys, nb_w, u0, u1);
                        }
                        for (int k = 0; k < MT; ++k) {
                            mid_ptrs[k][r] = silu_f(g0[k]) * u0[k];
                            if (r + 1 < r_end) mid_ptrs[k][r + 1] = silu_f(g1[k]) * u1[k];
                        }
                    }
                };
                if (mt == 1) {
                    run_mt(std::integral_constant<int, 1>{});
                } else if (mt == 2) {
                    int r = r0;
                    for (; r + 3 < r_end; r += 4) {
                        float gv[4][2], uv[4][2];
                        if constexpr (Q3K) {
                            dot4_q3k_q8k_mt<2>(
                                gate_ptr + size_t(r)     * gate_row_bytes,
                                gate_ptr + size_t(r + 1) * gate_row_bytes,
                                gate_ptr + size_t(r + 2) * gate_row_bytes,
                                gate_ptr + size_t(r + 3) * gate_row_bytes,
                                ys, nb_w, gv);
                            dot4_q3k_q8k_mt<2>(
                                up_ptr + size_t(r)     * gate_row_bytes,
                                up_ptr + size_t(r + 1) * gate_row_bytes,
                                up_ptr + size_t(r + 2) * gate_row_bytes,
                                up_ptr + size_t(r + 3) * gate_row_bytes,
                                ys, nb_w, uv);
                        } else {
                            dot4_q4k_q8k_mt<2>(
                                gate_ptr + size_t(r)     * gate_row_bytes,
                                gate_ptr + size_t(r + 1) * gate_row_bytes,
                                gate_ptr + size_t(r + 2) * gate_row_bytes,
                                gate_ptr + size_t(r + 3) * gate_row_bytes,
                                ys, nb_w, gv);
                            dot4_q4k_q8k_mt<2>(
                                up_ptr + size_t(r)     * gate_row_bytes,
                                up_ptr + size_t(r + 1) * gate_row_bytes,
                                up_ptr + size_t(r + 2) * gate_row_bytes,
                                up_ptr + size_t(r + 3) * gate_row_bytes,
                                ys, nb_w, uv);
                        }
                        for (int k = 0; k < 2; ++k) {
                            mid_ptrs[k][r]     = silu_f(gv[0][k]) * uv[0][k];
                            mid_ptrs[k][r + 1] = silu_f(gv[1][k]) * uv[1][k];
                            mid_ptrs[k][r + 2] = silu_f(gv[2][k]) * uv[2][k];
                            mid_ptrs[k][r + 3] = silu_f(gv[3][k]) * uv[3][k];
                        }
                    }
                    for (; r < r_end; r += 2) {
                        const uint8_t* g0p = gate_ptr + size_t(r) * gate_row_bytes;
                        const uint8_t* g1p = gate_ptr + size_t(std::min(r + 1, r_end - 1)) * gate_row_bytes;
                        const uint8_t* u0p = up_ptr   + size_t(r) * gate_row_bytes;
                        const uint8_t* u1p = up_ptr   + size_t(std::min(r + 1, r_end - 1)) * gate_row_bytes;
                        float g0[2], g1[2], u0[2], u1[2];
                        if constexpr (Q3K) {
                            dot2_q3k_q8k_mt<2>(g0p, g1p, ys, nb_w, g0, g1);
                            dot2_q3k_q8k_mt<2>(u0p, u1p, ys, nb_w, u0, u1);
                        } else {
                            dot2_q4k_q8k_mt<2>(g0p, g1p, ys, nb_w, g0, g1);
                            dot2_q4k_q8k_mt<2>(u0p, u1p, ys, nb_w, u0, u1);
                        }
                        for (int k = 0; k < 2; ++k) {
                            mid_ptrs[k][r] = silu_f(g0[k]) * u0[k];
                            if (r + 1 < r_end) mid_ptrs[k][r + 1] = silu_f(g1[k]) * u1[k];
                        }
                    }
                } else if (mt == 3) {
                    run_mt(std::integral_constant<int, 3>{});
                } else {
                    run_mt(std::integral_constant<int, 4>{});
                }
            }
        }
    }

    void process_gu_tile(int u, int r0, int r_end) const {
        switch (gu_type) {
            case QUANT_Q3_K: process_gu_tile_impl<true>(u, r0, r_end); break;
            case QUANT_IQ3_S: process_gu_tile_iq<false>(u, r0, r_end); break;
            case QUANT_IQ4_XS: process_gu_tile_iq<true>(u, r0, r_end); break;
            default: process_gu_tile_impl<false>(u, r0, r_end); break;
        }
    }

    template <bool Q3K>
    void process_dn_tile_impl(int u, int r0, int r_end, float* __restrict__ my_out) const {
        const UniqueExp& E = uniq[u];
        const uint8_t* down_ptr = E.ptr + 2 * gate_bytes;
        const int nt = E.n_tok;

        if (nt == 1) {
            const int m = E.tok_idx[0];
            const float w = E.tok_w[0];
            const BlockQ8K* qm = qmid + (size_t(u) * M + m) * nb_ff;
            float* dst = my_out + size_t(m) * width;
            int r = r0;
            for (; r + 3 < r_end; r += 4) {
                float dv[4];
                if constexpr (Q3K) {
                    dot4_q3k_q8k_m1(
                        down_ptr + size_t(r)     * down_row_bytes,
                        down_ptr + size_t(r + 1) * down_row_bytes,
                        down_ptr + size_t(r + 2) * down_row_bytes,
                        down_ptr + size_t(r + 3) * down_row_bytes,
                        qm, nb_ff, dv);
                } else {
                    dot4_q4k_q8k_m1(
                        down_ptr + size_t(r)     * down_row_bytes,
                        down_ptr + size_t(r + 1) * down_row_bytes,
                        down_ptr + size_t(r + 2) * down_row_bytes,
                        down_ptr + size_t(r + 3) * down_row_bytes,
                        qm, nb_ff, dv);
                }
                dst[r]     += w * dv[0];
                dst[r + 1] += w * dv[1];
                dst[r + 2] += w * dv[2];
                dst[r + 3] += w * dv[3];
            }
            for (; r < r_end; ++r) {
                const BlockQ8K* ys[1] = {qm};
                float d0[1], d1[1];
                if constexpr (Q3K) {
                    dot2_q3k_q8k_mt<1>(down_ptr + size_t(r) * down_row_bytes, down_ptr + size_t(r) * down_row_bytes, ys, nb_ff, d0, d1);
                } else {
                    dot2_q4k_q8k_mt<1>(down_ptr + size_t(r) * down_row_bytes, down_ptr + size_t(r) * down_row_bytes, ys, nb_ff, d0, d1);
                }
                dst[r] += w * d0[0];
            }
        } else {
            for (int t0 = 0; t0 < nt; t0 += 4) {
                const int mt = std::min(4, nt - t0);
                const BlockQ8K* ys[4];
                float* dst_ptrs[4];
                float ws[4];
                for (int k = 0; k < mt; ++k) {
                    const int m = E.tok_idx[t0 + k];
                    ys[k] = qmid + (size_t(u) * M + m) * nb_ff;
                    dst_ptrs[k] = my_out + size_t(m) * width;
                    ws[k] = E.tok_w[t0 + k];
                }
                auto run_mt = [&](auto tag) {
                    constexpr int MT = decltype(tag)::value;
                    for (int r = r0; r < r_end; r += 2) {
                        const uint8_t* d0p = down_ptr + size_t(r) * down_row_bytes;
                        const uint8_t* d1p = down_ptr + size_t(std::min(r + 1, r_end - 1)) * down_row_bytes;
                        float d0[MT], d1[MT];
                        if constexpr (Q3K) {
                            dot2_q3k_q8k_mt<MT>(d0p, d1p, ys, nb_ff, d0, d1);
                        } else {
                            dot2_q4k_q8k_mt<MT>(d0p, d1p, ys, nb_ff, d0, d1);
                        }
                        for (int k = 0; k < MT; ++k) {
                            dst_ptrs[k][r] += ws[k] * d0[k];
                            if (r + 1 < r_end) dst_ptrs[k][r + 1] += ws[k] * d1[k];
                        }
                    }
                };
                if (mt == 1) {
                    run_mt(std::integral_constant<int, 1>{});
                } else if (mt == 2) {
                    int r = r0;
                    for (; r + 3 < r_end; r += 4) {
                        float dv[4][2];
                        if constexpr (Q3K) {
                            dot4_q3k_q8k_mt<2>(
                                down_ptr + size_t(r)     * down_row_bytes,
                                down_ptr + size_t(r + 1) * down_row_bytes,
                                down_ptr + size_t(r + 2) * down_row_bytes,
                                down_ptr + size_t(r + 3) * down_row_bytes,
                                ys, nb_ff, dv);
                        } else {
                            dot4_q4k_q8k_mt<2>(
                                down_ptr + size_t(r)     * down_row_bytes,
                                down_ptr + size_t(r + 1) * down_row_bytes,
                                down_ptr + size_t(r + 2) * down_row_bytes,
                                down_ptr + size_t(r + 3) * down_row_bytes,
                                ys, nb_ff, dv);
                        }
                        for (int k = 0; k < 2; ++k) {
                            dst_ptrs[k][r]     += ws[k] * dv[0][k];
                            dst_ptrs[k][r + 1] += ws[k] * dv[1][k];
                            dst_ptrs[k][r + 2] += ws[k] * dv[2][k];
                            dst_ptrs[k][r + 3] += ws[k] * dv[3][k];
                        }
                    }
                    for (; r < r_end; r += 2) {
                        const uint8_t* d0p = down_ptr + size_t(r) * down_row_bytes;
                        const uint8_t* d1p = down_ptr + size_t(std::min(r + 1, r_end - 1)) * down_row_bytes;
                        float d0[2], d1[2];
                        if constexpr (Q3K) {
                            dot2_q3k_q8k_mt<2>(d0p, d1p, ys, nb_ff, d0, d1);
                        } else {
                            dot2_q4k_q8k_mt<2>(d0p, d1p, ys, nb_ff, d0, d1);
                        }
                        for (int k = 0; k < 2; ++k) {
                            dst_ptrs[k][r] += ws[k] * d0[k];
                            if (r + 1 < r_end) dst_ptrs[k][r + 1] += ws[k] * d1[k];
                        }
                    }
                } else if (mt == 3) {
                    run_mt(std::integral_constant<int, 3>{});
                } else {
                    run_mt(std::integral_constant<int, 4>{});
                }
            }
        }
    }

    void process_dn_tile(int u, int r0, int r_end, float* __restrict__ my_out) const {
        switch (dn_type) {
            case QUANT_Q3_K: process_dn_tile_impl<true>(u, r0, r_end, my_out); break;
            case QUANT_IQ3_S: process_dn_tile_iq<false>(u, r0, r_end, my_out); break;
            case QUANT_IQ4_XS: process_dn_tile_iq<true>(u, r0, r_end, my_out); break;
            default: process_dn_tile_impl<false>(u, r0, r_end, my_out); break;
        }
    }

    template <bool IQ4>
    void process_gu_tile_iq(int u, int r0, int r_end) const {
        const UniqueExp& E = uniq[u];
        const uint8_t* gate_ptr = E.ptr;
        const uint8_t* up_ptr = E.ptr + gate_bytes;
        for (int k = 0; k < E.n_tok; ++k) {
            const int m = E.tok_idx[k];
            const BlockQ8K* qx_m = qx + size_t(m) * nb_w;
            float* mid_dst = mid_f + (size_t(u) * M + m) * ff_dim;
            int r = r0;
            for (; r + 3 < r_end; r += 4) {
                const uint8_t* g0 = gate_ptr + size_t(r) * gate_row_bytes;
                const uint8_t* u0 = up_ptr + size_t(r) * gate_row_bytes;
                float gv[4], uv[4];
                if constexpr (IQ4) {
                    dot4_iq4xs_q8k_m1(g0, g0 + gate_row_bytes, g0 + 2 * gate_row_bytes, g0 + 3 * gate_row_bytes, qx_m, nb_w, gv);
                    dot4_iq4xs_q8k_m1(u0, u0 + gate_row_bytes, u0 + 2 * gate_row_bytes, u0 + 3 * gate_row_bytes, qx_m, nb_w, uv);
                } else {
                    dot4_iq3s_q8k_m1(g0, g0 + gate_row_bytes, g0 + 2 * gate_row_bytes, g0 + 3 * gate_row_bytes, qx_m, nb_w, gv);
                    dot4_iq3s_q8k_m1(u0, u0 + gate_row_bytes, u0 + 2 * gate_row_bytes, u0 + 3 * gate_row_bytes, qx_m, nb_w, uv);
                }
                for (int j = 0; j < 4; ++j) mid_dst[r + j] = silu_f(gv[j]) * uv[j];
            }
            for (; r < r_end; ++r) {
                const uint8_t* g0 = gate_ptr + size_t(r) * gate_row_bytes;
                const uint8_t* u0 = up_ptr + size_t(r) * gate_row_bytes;
                float gv[4], uv[4];
                if constexpr (IQ4) {
                    dot4_iq4xs_q8k_m1(g0, g0, g0, g0, qx_m, nb_w, gv);
                    dot4_iq4xs_q8k_m1(u0, u0, u0, u0, qx_m, nb_w, uv);
                } else {
                    dot4_iq3s_q8k_m1(g0, g0, g0, g0, qx_m, nb_w, gv);
                    dot4_iq3s_q8k_m1(u0, u0, u0, u0, qx_m, nb_w, uv);
                }
                mid_dst[r] = silu_f(gv[0]) * uv[0];
            }
        }
    }

    template <bool IQ4>
    void process_dn_tile_iq(int u, int r0, int r_end, float* __restrict__ my_out) const {
        const UniqueExp& E = uniq[u];
        const uint8_t* down_ptr = E.ptr + 2 * gate_bytes;
        for (int k = 0; k < E.n_tok; ++k) {
            const int m = E.tok_idx[k];
            const float w = E.tok_w[k];
            const BlockQ8K* qm = qmid + (size_t(u) * M + m) * nb_ff;
            float* dst = my_out + size_t(m) * width;
            int r = r0;
            for (; r + 3 < r_end; r += 4) {
                const uint8_t* d0 = down_ptr + size_t(r) * down_row_bytes;
                float dv[4];
                if constexpr (IQ4) {
                    dot4_iq4xs_q8k_m1(d0, d0 + down_row_bytes, d0 + 2 * down_row_bytes, d0 + 3 * down_row_bytes, qm, nb_ff, dv);
                } else {
                    dot4_iq3s_q8k_m1(d0, d0 + down_row_bytes, d0 + 2 * down_row_bytes, d0 + 3 * down_row_bytes, qm, nb_ff, dv);
                }
                dst[r] += w * dv[0];
                dst[r + 1] += w * dv[1];
                dst[r + 2] += w * dv[2];
                dst[r + 3] += w * dv[3];
            }
            for (; r < r_end; ++r) {
                const uint8_t* d0 = down_ptr + size_t(r) * down_row_bytes;
                float dv[4];
                if constexpr (IQ4) dot4_iq4xs_q8k_m1(d0, d0, d0, d0, qm, nb_ff, dv);
                else dot4_iq3s_q8k_m1(d0, d0, d0, d0, qm, nb_ff, dv);
                dst[r] += w * dv[0];
            }
        }
    }

    void process_gu_tile_iq_dispatch(int u, int r0, int r_end) const {
        if (gu_type == QUANT_IQ4_XS) process_gu_tile_iq<true>(u, r0, r_end);
        else process_gu_tile_iq<false>(u, r0, r_end);
    }

    void process_dn_tile_iq_dispatch(int u, int r0, int r_end, float* __restrict__ my_out) const {
        if (dn_type == QUANT_IQ4_XS) process_dn_tile_iq<true>(u, r0, r_end, my_out);
        else process_dn_tile_iq<false>(u, r0, r_end, my_out);
    }

    void run_worker(int tid) {
        float* my_out = thread_out + size_t(tid) * out_stride;
        bool zeroed = false;

        const int total_gu = n_uniq * kGuTilesPerExp;
        const int gu_step = (ff_dim + kGuTilesPerExp - 1) / kGuTilesPerExp;

        // Phase 1: Dynamic tile work-stealing + inline last-tile parallel quantize
        while (true) {
            const int tile = next_gu.fetch_add(1, std::memory_order_relaxed);
            if (tile >= total_gu) break;
            const int u = tile / kGuTilesPerExp;
            const int sub = tile % kGuTilesPerExp;
            const int r0 = sub * gu_step;
            const int r1 = std::min(ff_dim, r0 + gu_step);
            if (r0 < r1) process_gu_tile(u, r0, r1);
            if (gu_rem[u].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                // Last tile of expert u: quantize mid_f -> qmid hot in cache & publish for Phase 2!
                const UniqueExp& E = uniq[u];
                for (int k = 0; k < E.n_tok; ++k) {
                    const int m = E.tok_idx[k];
                    quantize_q8k(mid_f + (size_t(u) * M + m) * ff_dim,
                                 qmid + (size_t(u) * M + m) * nb_ff, ff_dim);
                }
                const int slot = dn_ready_cnt.fetch_add(1, std::memory_order_relaxed);
                dn_ready_exp[slot].store(u, std::memory_order_release);
            }
        }

        // Phase 2 (Zero-barrier pipelined): immediately steal Down tiles as experts become ready!
        const int total_dn = n_uniq * kDnTilesPerExp;
        const int dn_step = (width + kDnTilesPerExp - 1) / kDnTilesPerExp;
        while (true) {
            const int tile = next_dn.fetch_add(1, std::memory_order_relaxed);
            if (tile >= total_dn) break;
            const int slot = tile / kDnTilesPerExp;
            const int sub = tile % kDnTilesPerExp;
            int u = -1;
            while ((u = dn_ready_exp[slot].load(std::memory_order_acquire)) < 0) {
                _mm_pause();
            }
            const int r0 = sub * dn_step;
            const int r1 = std::min(width, r0 + dn_step);
            if (r0 < r1) {
                if (!zeroed) {
                    std::memset(my_out, 0, out_stride * sizeof(float));
                    zeroed = true;
                    touched[tid].v = 1;
                }
                process_dn_tile(u, r0, r1, my_out);
            }
        }
    }

    void dispatch_async(int req_threads) {
        ensure_started(req_threads);
        next_gu.store(0, std::memory_order_relaxed);
        next_dn.store(0, std::memory_order_relaxed);
        dn_ready_cnt.store(0, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_relaxed);
        for (int t = 0; t < n_threads; ++t) {
            touched[t].v = 0;
        }
        for (int u = 0; u < n_uniq; ++u) {
            gu_rem[u].store(kGuTilesPerExp, std::memory_order_relaxed);
            dn_ready_exp[u].store(-1, std::memory_order_relaxed);
        }
        active_async = true;
        tid0_ran = false;
        job_gen.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_cnt.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }
    }

    void wait() {
        if (!active_async) return;
        const int need = n_threads;
        while (done_cnt.load(std::memory_order_acquire) < need) {
            _mm_pause();
        }
        if (!accumulate) {
            std::memset(out_host, 0, out_stride * sizeof(float));
        }
        for (int tid = 0; tid < n_threads; ++tid) {
            if (!touched[tid].v) continue;
            const float* src = thread_out + size_t(tid) * out_stride;
            size_t i = 0;
            for (; i + 7 < out_stride; i += 8) {
                __m256 a = _mm256_loadu_ps(out_host + i);
                __m256 b = _mm256_loadu_ps(src + i);
                _mm256_storeu_ps(out_host + i, _mm256_add_ps(a, b));
            }
            for (; i < out_stride; ++i) out_host[i] += src[i];
        }
        active_async = false;
    }

    void dispatch(int req_threads) {
        dispatch_async(req_threads);
        wait();
    }
};

static ColdMoeWorkerPool& get_pool() {
    static ColdMoeWorkerPool pool;
    return pool;
}

static inline size_t cpu_moe_block_bytes(uint32_t type) {
    switch (type) {
        case QUANT_Q3_K:
        case QUANT_IQ3_S: return 110;
        case QUANT_IQ4_XS: return 136;
        default: return 144;
    }
}

static bool prepare_pool_job(
    ColdMoeWorkerPool& pool,
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate,
    uint32_t gu_type,
    uint32_t dn_type,
    int& req_threads_out)
{
    if (pool.active_async) pool.wait();
    if (M <= 0 || k_used <= 0) {
        if (!accumulate && M > 0 && width > 0) {
            std::memset(out_host, 0, size_t(M) * width * sizeof(float));
        }
        return false;
    }

    int n_uniq = 0;
    for (int m = 0; m < M; ++m) {
        for (int s = 0; s < k_used; ++s) {
            const int slot = m * k_used + s;
            const uint8_t* ptr = expert_ptrs[slot];
            const float w = exp_w[slot];
            if (!ptr || w == 0.0f) continue;
            const int eid = exp_ids[slot];
            int found = -1;
            for (int u = 0; u < n_uniq; ++u) {
                if (pool.uniq_buf[u].id == eid) { found = u; break; }
            }
            if (found < 0) {
                if (n_uniq >= 64) continue;
                found = n_uniq++;
                pool.uniq_buf[found].id = eid;
                pool.uniq_buf[found].ptr = ptr;
                pool.uniq_buf[found].n_tok = 0;
            }
            if (pool.uniq_buf[found].n_tok < 8) {
                const int idx = pool.uniq_buf[found].n_tok++;
                pool.uniq_buf[found].tok_idx[idx] = m;
                pool.uniq_buf[found].tok_w[idx] = w;
            }
        }
    }
    if (n_uniq == 0) {
        if (!accumulate) {
            std::memset(out_host, 0, size_t(M) * width * sizeof(float));
        }
        return false;
    }

    const int nb_w = width >> 8;
    const int nb_ff = ff_dim >> 8;
    const size_t gate_blk = cpu_moe_block_bytes(gu_type);
    const size_t down_blk = cpu_moe_block_bytes(dn_type);
    const size_t gate_row_bytes = size_t(nb_w) * gate_blk;
    const size_t down_row_bytes = size_t(nb_ff) * down_blk;
    const size_t gate_bytes = size_t(ff_dim) * gate_row_bytes;

    if (pool.qx_buf.size() < size_t(M) * nb_w) pool.qx_buf.resize(size_t(M) * nb_w);
    for (int m = 0; m < M; ++m) {
        quantize_q8k(x_host + size_t(m) * width, pool.qx_buf.data() + size_t(m) * nb_w, width);
    }

    const size_t mid_need = size_t(n_uniq) * M * ff_dim;
    const size_t qmid_need = size_t(n_uniq) * M * nb_ff;
    if (pool.mid_f_buf.size() < mid_need) pool.mid_f_buf.resize(mid_need);
    if (pool.qmid_buf.size() < qmid_need) pool.qmid_buf.resize(qmid_need);

    static const int req_threads = []() {
        if (const char* env = std::getenv("TINTERO_QWEN4_CPU_THREADS")) {
            return std::clamp(std::atoi(env), 1, 12);
        }
        return 8; // 4P + 4E physical cores on i5-12450HX
    }();
    req_threads_out = req_threads;

    const size_t out_stride = size_t(M) * width;
    if (pool.thread_out_buf.size() < size_t(req_threads) * out_stride) {
        pool.thread_out_buf.resize(size_t(req_threads) * out_stride);
    }

    pool.uniq = pool.uniq_buf;
    pool.n_uniq = n_uniq;
    pool.M = M;
    pool.width = width;
    pool.ff_dim = ff_dim;
    pool.nb_w = nb_w;
    pool.nb_ff = nb_ff;
    pool.gate_row_bytes = gate_row_bytes;
    pool.down_row_bytes = down_row_bytes;
    pool.gate_bytes = gate_bytes;
    pool.qx = pool.qx_buf.data();
    pool.mid_f = pool.mid_f_buf.data();
    pool.qmid = pool.qmid_buf.data();
    pool.thread_out = pool.thread_out_buf.data();
    pool.out_stride = out_stride;
    pool.out_host = out_host;
    pool.accumulate = accumulate;
    pool.gu_type = gu_type;
    pool.dn_type = dn_type;
    return true;
}

} // namespace

bool cpu_moe_q4k_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, QUANT_Q4_K, QUANT_Q4_K, req_threads)) {
        return false;
    }
    pool.dispatch_async(req_threads);
    return true;
}

void cpu_moe_q4k_wait() {
    get_pool().wait();
}

void cpu_moe_q4k_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, QUANT_Q4_K, QUANT_Q4_K, req_threads)) {
        return;
    }
    pool.dispatch(req_threads);
}

bool cpu_moe_q3k_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, QUANT_Q3_K, QUANT_Q3_K, req_threads)) {
        return false;
    }
    pool.dispatch_async(req_threads);
    return true;
}

void cpu_moe_q3k_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, QUANT_Q3_K, QUANT_Q3_K, req_threads)) {
        return;
    }
    pool.dispatch(req_threads);
}

bool cpu_moe_mixed_forward_async(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    uint32_t gate_up_type,
    uint32_t down_type,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, gate_up_type, down_type, req_threads)) {
        return false;
    }
    pool.dispatch_async(req_threads);
    return true;
}

void cpu_moe_mixed_forward(
    int M, int width, int ff_dim, int k_used,
    const float* x_host,
    const int* exp_ids,
    const float* exp_w,
    const uint8_t* const* expert_ptrs,
    float* out_host,
    uint32_t gate_up_type,
    uint32_t down_type,
    bool accumulate)
{
    ColdMoeWorkerPool& pool = get_pool();
    int req_threads = 8;
    if (!prepare_pool_job(pool, M, width, ff_dim, k_used,
                          x_host, exp_ids, exp_w, expert_ptrs,
                          out_host, accumulate, gate_up_type, down_type, req_threads)) {
        return;
    }
    pool.dispatch(req_threads);
}

} // namespace qwen4
