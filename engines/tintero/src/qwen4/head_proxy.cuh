#pragma once

#include "top20.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

namespace qwen4 {

// 1-bit / 2-bit per-32-group LM-head shortlist proxy.
//
// Scores all `vocab` rows via a compact 1-bit (sign + L2 scale) or 2-bit ({-3,-1,+1,+3} + L2 scale)
// quantized proxy, selects the top `k_cand` candidate rows via a 2-pass GPU histogram, and lets
// the caller evaluate exact quantized dot products only on those `k_cand` rows.
//
// - 1-bit proxy (96 bytes / 256 elems = 384 B/row for K=2048): ~91 MiB for 248K vocab.
//   Used for MTP drafting (100% lossless because the target model verifies every draft token).
// - 2-bit proxy (160 bytes / 256 elems = 640 B/row for K=2048): ~152 MiB for 248K vocab.
//   Opt-in for single-token decode (`TINTERO_QWEN4_HEAD_PROXY=1`) with exact top-4096 rescore.

namespace head_proxy_detail {

constexpr int kHistBins = 1024;
constexpr int kAuxMaxOrd = 0;
constexpr int kAuxMinOrd = 1;
constexpr int kAuxCutBin = 2;
constexpr int kAuxEqBudget = 3;
constexpr int kAuxOutCount = 4;
constexpr int kAuxEqTaken = 5;
constexpr int kAuxNonFinite = 6;
constexpr int kAuxInts = 16;

__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ord_to_f32(uint32_t u) {
    const uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float wp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

__device__ __forceinline__ float wp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

template <int BITS>
__global__ void build_proxy_kernel(const float* __restrict__ w_f32,
                                   void* __restrict__ codes_v,
                                   __half* __restrict__ scales,
                                   int K, int row0, int rn) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_groups = K >> 5;
    if (g >= n_groups || r >= rn) return;

    const float w = w_f32[size_t(r) * K + (g << 5) + lane];
    const size_t dst = size_t(row0 + r) * n_groups + g;

    if constexpr (BITS == 1) {
        const float sum_abs = wp_sum(fabsf(w));
        const float sc = sum_abs * (1.0f / 32.0f);
        const uint32_t mask = __ballot_sync(0xffffffff, w >= 0.0f);
        if (lane == 0) {
            static_cast<uint32_t*>(codes_v)[dst] = mask;
            scales[dst] = __float2half_rn(sc);
        }
    } else {
        static_assert(BITS == 2);
        const float amax = wp_max(fabsf(w));
        float sc = amax * (1.0f / 3.0f);
        uint32_t q = 2u;
        if (sc > 0.0f) {
            // Two Lloyd-Max / least-squares iterations for symmetric 2-bit levels {-3, -1, +1, +3}.
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const float u = w / sc;
                q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
                const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
                const float num = wp_sum(w * c);
                const float den = wp_sum(c * c);
                sc = (den > 0.0f && num > 0.0f) ? (num / den) : sc;
            }
            const float u = w / sc;
            q = (u >= 0.0f) ? ((u >= 2.0f) ? 3u : 2u) : ((u <= -2.0f) ? 0u : 1u);
            const float c = static_cast<float>(static_cast<int>(q) * 2 - 3);
            const float num = wp_sum(w * c);
            const float den = wp_sum(c * c);
            sc = (den > 0.0f) ? fmaxf(0.0f, num / den) : 0.0f;
        }
        const uint32_t b0 = __ballot_sync(0xffffffff, (q & 1u) != 0u);
        const uint32_t b1 = __ballot_sync(0xffffffff, (q & 2u) != 0u);
        if (lane == 0) {
            static_cast<uint2*>(codes_v)[dst] = make_uint2(b0, b1);
            scales[dst] = __float2half_rn(sc);
        }
    }
}

__global__ void proxy_reset_aux_kernel(uint32_t* __restrict__ aux, uint32_t* __restrict__ hist) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        aux[kAuxMaxOrd] = 0u;
        aux[kAuxMinOrd] = 0xFFFFFFFFu;
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = 0u;
        aux[kAuxOutCount] = 0u;
        aux[kAuxEqTaken] = 0u;
        aux[kAuxNonFinite] = 0u;
    }
    for (int i = tid; i < kHistBins; i += blockDim.x) hist[i] = 0u;
}

// 4 warps/block = 128 threads. Each warp scores one vocab row at a time.
// For K <= 2048, builds a 4-element signed subset-sum LUT in shared memory
// (group stride 129 floats -> coprime with 32 banks) so 1-bit is 8 LUT loads
// and 2-bit is 16 LUT loads per 32 weights with zero branches.
// For 2048 < K <= 4096, falls back to conflict-free sx[n_groups * 33] layout.
template <int BITS>
__global__ void proxy_gemv_smem_kernel(const void* __restrict__ codes_v,
                                       const __half* __restrict__ scales,
                                       const float* __restrict__ x,
                                       float* __restrict__ scores,
                                       uint32_t* __restrict__ aux,
                                       int K, int vocab) {
    extern __shared__ float smem[];
    const int n_groups = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool use_lut4 = (K <= 2048);

    float* sx = smem;
    float* sx_sum = smem + n_groups * 33;

    if (use_lut4) {
        // Each group of 32 floats -> 8 quadruples * 16 signed subset sums = 128 floats, padded to 129.
        const int n_quads = n_groups * 8;
        for (int q = tid; q < n_quads; q += blockDim.x) {
            const int g = q >> 3;
            const int n = q & 7;
            const float* xp = x + (q << 2);
            const float x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            float* dst = smem + g * 129 + n * 16;
            const float p00 = -x0 - x1, p01 = x0 - x1, p10 = -x0 + x1, p11 = x0 + x1;
            const float q00 = -x2 - x3, q01 = x2 - x3, q10 = -x2 + x3, q11 = x2 + x3;
            dst[0]  = p00 + q00; dst[1]  = p01 + q00; dst[2]  = p10 + q00; dst[3]  = p11 + q00;
            dst[4]  = p00 + q01; dst[5]  = p01 + q01; dst[6]  = p10 + q01; dst[7]  = p11 + q01;
            dst[8]  = p00 + q10; dst[9]  = p01 + q10; dst[10] = p10 + q10; dst[11] = p11 + q10;
            dst[12] = p00 + q11; dst[13] = p01 + q11; dst[14] = p10 + q11; dst[15] = p11 + q11;
        }
    } else {
        for (int g = warp; g < n_groups; g += 4) {
            const float xv = x[(g << 5) + lane];
            sx[g * 33 + lane] = xv;
            const float gs = wp_sum(xv);
            if (lane == 0) sx_sum[g] = gs;
        }
    }
    __syncthreads();

    float local_max = -INFINITY;
    float local_min = INFINITY;
    int local_nf = 0;

    const int row_step = gridDim.x * 4;
    for (int row = blockIdx.x * 4 + warp; row < vocab; row += row_step) {
        float acc = 0.0f;
        const size_t base = size_t(row) * n_groups;
        if (use_lut4) {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(scales[base + g]);
                const float* gl = smem + g * 129;
                if constexpr (BITS == 1) {
                    const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                    float s0 = gl[0 * 16 + (m0 & 15u)]
                             + gl[1 * 16 + ((m0 >> 4) & 15u)]
                             + gl[2 * 16 + ((m0 >> 8) & 15u)]
                             + gl[3 * 16 + ((m0 >> 12) & 15u)]
                             + gl[4 * 16 + ((m0 >> 16) & 15u)]
                             + gl[5 * 16 + ((m0 >> 20) & 15u)]
                             + gl[6 * 16 + ((m0 >> 24) & 15u)]
                             + gl[7 * 16 + (m0 >> 28)];
                    acc = fmaf(s0, sc, acc);
                } else {
                    const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                    const uint32_t m0 = m.x, m1 = m.y;
                    float s0 = gl[0 * 16 + (m0 & 15u)]
                             + gl[1 * 16 + ((m0 >> 4) & 15u)]
                             + gl[2 * 16 + ((m0 >> 8) & 15u)]
                             + gl[3 * 16 + ((m0 >> 12) & 15u)]
                             + gl[4 * 16 + ((m0 >> 16) & 15u)]
                             + gl[5 * 16 + ((m0 >> 20) & 15u)]
                             + gl[6 * 16 + ((m0 >> 24) & 15u)]
                             + gl[7 * 16 + (m0 >> 28)];
                    float s1 = gl[0 * 16 + (m1 & 15u)]
                             + gl[1 * 16 + ((m1 >> 4) & 15u)]
                             + gl[2 * 16 + ((m1 >> 8) & 15u)]
                             + gl[3 * 16 + ((m1 >> 12) & 15u)]
                             + gl[4 * 16 + ((m1 >> 16) & 15u)]
                             + gl[5 * 16 + ((m1 >> 20) & 15u)]
                             + gl[6 * 16 + ((m1 >> 24) & 15u)]
                             + gl[7 * 16 + (m1 >> 28)];
                    acc = fmaf(fmaf(2.0f, s1, s0), sc, acc);
                }
            }
        } else {
            for (int g = lane; g < n_groups; g += 32) {
                const float sc = __half2float(scales[base + g]);
                const float* xg = sx + g * 33;
                const float gsum = sx_sum[g];
                if constexpr (BITS == 1) {
                    const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                    float s0 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        if ((m0 >> j) & 1u) s0 += xg[j];
                    }
                    acc = fmaf(fmaf(2.0f, s0, -gsum), sc, acc);
                } else {
                    const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                    float s0 = 0.0f, s1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const float xv = xg[j];
                        if ((m.x >> j) & 1u) s0 += xv;
                        if ((m.y >> j) & 1u) s1 += xv;
                    }
                    acc = fmaf(fmaf(4.0f, s1, fmaf(2.0f, s0, -3.0f * gsum)), sc, acc);
                }
            }
        }
        acc = wp_sum(acc);
        if (lane == 0) {
            scores[row] = acc;
            if (isfinite(acc)) {
                local_max = fmaxf(local_max, acc);
                local_min = fminf(local_min, acc);
            } else {
                local_nf = 1;
            }
        }
    }

    __shared__ float sm_max[4], sm_min[4];
    __shared__ int sm_nf[4];
    if (lane == 0) {
        sm_max[warp] = local_max;
        sm_min[warp] = local_min;
        sm_nf[warp] = local_nf;
    }
    __syncthreads();
    if (tid == 0) {
        float bmax = -INFINITY, bmin = INFINITY;
        int bnf = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            bmax = fmaxf(bmax, sm_max[w]);
            bmin = fminf(bmin, sm_min[w]);
            bnf |= sm_nf[w];
        }
        if (isfinite(bmax)) atomicMax(&aux[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&aux[kAuxMinOrd], f32_to_ord(bmin));
        if (bnf) atomicOr(&aux[kAuxNonFinite], 1u);
    }
}

inline int proxy_opt_tristate() {
    static const int v = []() {
        const char* p = std::getenv("TINTERO_QWEN4_OPT_PROXY");
        if (p && p[0] != '\0') return (std::string_view(p) != "0") ? 1 : 0;
        const char* m = std::getenv("TINTERO_QWEN4_DENSE_OPT");
        if (m && m[0] != '\0') return (std::string_view(m) != "0") ? 1 : 0;
        return -1;
    }();
    return v;
}

inline bool proxy_opt_enabled() {
    const int tri = proxy_opt_tristate();
    return tri != 0;
}

inline bool proxy_carveout_enabled(int cc_major, int cc_minor) {
    const int tri = proxy_opt_tristate();
    if (tri >= 0) return tri != 0;
    return cc_major == 8 && cc_minor == 9;
}

__global__ void proxy_hist_kernel(const float* __restrict__ scores,
                                  const uint32_t* __restrict__ aux,
                                  uint32_t* __restrict__ hist,
                                  int vocab) {
    __shared__ uint32_t sh[kHistBins];
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        if (sh[i]) atomicAdd(&hist[i], sh[i]);
    }
}

__global__ void proxy_find_cut_kernel(const uint32_t* __restrict__ hist,
                                      uint32_t* __restrict__ aux,
                                      int k_cand) {
    uint32_t above = 0;
    for (int b = kHistBins - 1; b >= 0; --b) {
        const uint32_t c = hist[b];
        if (above + c >= static_cast<uint32_t>(k_cand)) {
            aux[kAuxCutBin] = static_cast<uint32_t>(b);
            aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand) - above;
            return;
        }
        above += c;
    }
    aux[kAuxCutBin] = 0u;
    aux[kAuxEqBudget] = static_cast<uint32_t>(k_cand);
}

// Bit-exact parallel reverse prefix scan over kHistBins bins in 1 block of 256 threads.
__global__ void proxy_find_cut_parallel_kernel(const uint32_t* __restrict__ hist,
                                               uint32_t* __restrict__ aux,
                                               int k_cand) {
    static_assert(kHistBins % 256 == 0, "kHistBins must be a multiple of 256");
    constexpr int kPerThread = kHistBins / 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t csum = 0u;
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        csum += hist[(kHistBins - 1) - (tid * kPerThread + i)];
    }
    uint32_t wsum = csum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[8];
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
    }
    __syncthreads();
    const uint32_t end_above = sm_woff[warp] + wsum;
    const uint32_t start_above = end_above - csum;
    const uint32_t target = static_cast<uint32_t>(k_cand);
    if (target == 0u) {
        if (tid == 0) {
            aux[kAuxCutBin] = kHistBins - 1;
            aux[kAuxEqBudget] = 0u;
        }
        return;
    }
    if (start_above < target && end_above >= target) {
        uint32_t above = start_above;
        for (int i = 0; i < kPerThread; ++i) {
            const int b = (kHistBins - 1) - (tid * kPerThread + i);
            const uint32_t c = hist[b];
            if (above + c >= target) {
                aux[kAuxCutBin] = static_cast<uint32_t>(b);
                aux[kAuxEqBudget] = target - above;
                return;
            }
            above += c;
        }
    } else if (tid == 255 && end_above < target) {
        aux[kAuxCutBin] = 0u;
        aux[kAuxEqBudget] = target;
    }
}

__global__ void proxy_collect_kernel(const float* __restrict__ scores,
                                     uint32_t* __restrict__ aux,
                                     int* __restrict__ cand_ids,
                                     int vocab, int k_cand) {
    const float hi = ord_to_f32(aux[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(aux[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;
    const int cut_bin = static_cast<int>(aux[kAuxCutBin]);
    const uint32_t eq_budget = aux[kAuxEqBudget];

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = scores[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        bool take = (bin > cut_bin);
        if (!take && bin == cut_bin) {
            take = (atomicAdd(&aux[kAuxEqTaken], 1u) < eq_budget);
        }
        if (take) {
            const uint32_t pos = atomicAdd(&aux[kAuxOutCount], 1u);
            if (pos < static_cast<uint32_t>(k_cand)) {
                cand_ids[pos] = row;
            }
        }
    }
}

__global__ void proxy_fill_all_kernel(int* __restrict__ cand_ids, uint32_t* __restrict__ aux, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) cand_ids[i] = i;
    if (i == 0) {
        aux[kAuxOutCount] = static_cast<uint32_t>(vocab);
        aux[kAuxNonFinite] = 0u;
    }
}

__global__ void proxy_argmax_candidates_kernel(const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               int k_cap,
                                               int* __restrict__ out_id) {
    const int n_cand = min(static_cast<int>(aux[kAuxOutCount]), k_cap);
    float best_v = -INFINITY;
    int best_id = 0x7fffffff;
    for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
        const float v = cand_scores[i];
        const int id = cand_ids[i];
        if (v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_id;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float ov = sv[threadIdx.x + stride];
            const int oi = si[threadIdx.x + stride];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *out_id = (si[0] == 0x7fffffff) ? 0 : si[0];
    }
}

__global__ void reduce_top20_candidates_stage1(const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               int k_cap,
                                               uint64_t* __restrict__ out) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
    __shared__ typename Sort::TempStorage storage;
    const int n_cand = min(static_cast<int>(aux[kAuxOutCount]), k_cap);
    uint64_t items[8];
    for (int i = 0; i < 8; ++i) {
        const int idx = blockIdx.x * top_tile + threadIdx.x + 128 * i;
        items[i] = (idx < n_cand) ? rank_logit(cand_scores[idx], static_cast<unsigned>(cand_ids[idx])) : 0ull;
    }
    Sort(storage).SortDescendingBlockedToStriped(items);
    if (threadIdx.x < shortlist) {
        out[size_t(blockIdx.x) * shortlist + threadIdx.x] = items[0];
    }
}

__global__ void unpack_top20_candidates_kernel(const uint64_t* __restrict__ keys,
                                               const int* __restrict__ cand_ids,
                                               const float* __restrict__ cand_scores,
                                               const uint32_t* __restrict__ aux,
                                               int k_cap,
                                               RankedLogit* __restrict__ out) {
    const int i = threadIdx.x;
    if (i >= shortlist) return;
    const uint64_t key = keys[i];
    if (aux[kAuxNonFinite] || !key || key == UINT64_MAX) {
        out[i] = {-1, 0.0f};
        return;
    }
    const int id = static_cast<int>(~static_cast<unsigned>(key));
    const uint32_t ord = static_cast<uint32_t>(key >> 32);
    const float score = ord_to_f32(ord);
    (void)cand_ids;
    (void)cand_scores;
    (void)aux;
    (void)k_cap;
    out[i] = {id, score};
}

// ---- Multi-row batched (B = 1..8) Q8_1 x 1-bit/2-bit __dp4a HeadProxy kernels ----
// Reads the compact proxy weights ONCE from VRAM for all B rows simultaneously.

__global__ void proxy_reset_aux_multi_kernel(uint32_t* __restrict__ aux,
                                             uint32_t* __restrict__ hist,
                                             int B) {
    const int r = blockIdx.x;
    if (r >= B) return;
    uint32_t* a = aux + size_t(r) * kAuxInts;
    uint32_t* h = hist + size_t(r) * kHistBins;
    const int tid = threadIdx.x;
    if (tid == 0) {
        a[kAuxMaxOrd] = 0u;
        a[kAuxMinOrd] = 0xFFFFFFFFu;
        a[kAuxCutBin] = 0u;
        a[kAuxEqBudget] = 0u;
        a[kAuxOutCount] = 0u;
        a[kAuxEqTaken] = 0u;
        a[kAuxNonFinite] = 0u;
    }
    for (int i = tid; i < kHistBins; i += blockDim.x) h[i] = 0u;
}

__global__ void proxy_fill_all_multi_kernel(int* __restrict__ cand_ids,
                                            uint32_t* __restrict__ aux,
                                            int vocab, int k_cap, int B) {
    const int r = blockIdx.y;
    if (r >= B) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) cand_ids[size_t(r) * k_cap + i] = i;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        uint32_t* a = aux + size_t(r) * kAuxInts;
        a[kAuxOutCount] = static_cast<uint32_t>(vocab);
        a[kAuxNonFinite] = 0u;
    }
}

__device__ __forceinline__ int expand_nibble_pm1(uint32_t nib) {
    // Branchless 4-bit mask -> 4 packed signed int8 bytes in {-1 (0xFF), +1 (0x01)} with zero SMEM conflicts.
    const uint32_t v = (nib * 0x00204081u) & 0x01010101u;
    return static_cast<int>(((0x01010101u - v) * 0xFEu) | 0x01010101u);
}

template <int BITS, int NT>
__global__ void proxy_gemv_dp4a_multi_kernel(const void* __restrict__ codes_v,
                                             const __half* __restrict__ scales,
                                             const int8_t* __restrict__ xq,
                                             const __half2* __restrict__ xds,
                                             float* __restrict__ scores,
                                             uint32_t* __restrict__ aux,
                                             int K, int vocab) {
    extern __shared__ uint8_t smem_raw[];
    const int n_groups = K >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Layout: s_xq [NT * K bytes, 16-byte aligned] | s_dx [NT * n_groups floats]
    int4* s_xq4 = reinterpret_cast<int4*>(smem_raw);
    const size_t xq_bytes = size_t(NT) * K;
    float* s_dx = reinterpret_cast<float*>(smem_raw + ((xq_bytes + 15u) & ~size_t(15u)));

    const int n_int4 = (NT * K) >> 4;
    const int4* g_xq4 = reinterpret_cast<const int4*>(xq);
    for (int i = tid; i < n_int4; i += blockDim.x) {
        s_xq4[i] = g_xq4[i];
    }
    const int n_ds = NT * n_groups;
    for (int i = tid; i < n_ds; i += blockDim.x) {
        s_dx[i] = __low2float(xds[i]);
    }
    __syncthreads();

    float local_max[NT];
    float local_min[NT];
    uint32_t local_nf_mask = 0u;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        local_max[t] = -INFINITY;
        local_min[t] = INFINITY;
    }

    const int row_step = gridDim.x * 4;
    const int g_int4_stride = n_groups << 1; // 2 int4 (32 bytes) per group of 32
    for (int row = blockIdx.x * 4 + warp; row < vocab; row += row_step) {
        float acc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

        const size_t base = size_t(row) * n_groups;
        for (int g = lane; g < n_groups; g += 32) {
            const float sc = __half2float(scales[base + g]);
            if constexpr (BITS == 1) {
                const uint32_t m0 = static_cast<const uint32_t*>(codes_v)[base + g];
                const int w0 = expand_nibble_pm1(m0 & 15u);
                const int w1 = expand_nibble_pm1((m0 >> 4) & 15u);
                const int w2 = expand_nibble_pm1((m0 >> 8) & 15u);
                const int w3 = expand_nibble_pm1((m0 >> 12) & 15u);
                const int w4 = expand_nibble_pm1((m0 >> 16) & 15u);
                const int w5 = expand_nibble_pm1((m0 >> 20) & 15u);
                const int w6 = expand_nibble_pm1((m0 >> 24) & 15u);
                const int w7 = expand_nibble_pm1(m0 >> 28);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int4 xv0 = s_xq4[t * g_int4_stride + (g << 1)];
                    const int4 xv1 = s_xq4[t * g_int4_stride + (g << 1) + 1];
                    int dot = __dp4a(w0, xv0.x, 0);
                    dot = __dp4a(w1, xv0.y, dot);
                    dot = __dp4a(w2, xv0.z, dot);
                    dot = __dp4a(w3, xv0.w, dot);
                    dot = __dp4a(w4, xv1.x, dot);
                    dot = __dp4a(w5, xv1.y, dot);
                    dot = __dp4a(w6, xv1.z, dot);
                    dot = __dp4a(w7, xv1.w, dot);
                    acc[t] = fmaf(sc * s_dx[t * n_groups + g], static_cast<float>(dot), acc[t]);
                }
            } else {
                const uint2 m = static_cast<const uint2*>(codes_v)[base + g];
                const uint32_t m0 = m.x, m1 = m.y;
                // Unpack 4 nibbles (16 weights) per half-group to keep register pressure low -> 2x occupancy.
                int d_tot[NT];
                {
                    const int a0 = expand_nibble_pm1(m0 & 15u),        b0 = expand_nibble_pm1(m1 & 15u);
                    const int a1 = expand_nibble_pm1((m0 >> 4) & 15u), b1 = expand_nibble_pm1((m1 >> 4) & 15u);
                    const int a2 = expand_nibble_pm1((m0 >> 8) & 15u), b2 = expand_nibble_pm1((m1 >> 8) & 15u);
                    const int a3 = expand_nibble_pm1((m0 >> 12) & 15u), b3 = expand_nibble_pm1((m1 >> 12) & 15u);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int4 xv0 = s_xq4[t * g_int4_stride + (g << 1)];
                        int d0 = __dp4a(a0, xv0.x, 0);
                        d0 = __dp4a(a1, xv0.y, d0);
                        d0 = __dp4a(a2, xv0.z, d0);
                        d0 = __dp4a(a3, xv0.w, d0);
                        int d1 = __dp4a(b0, xv0.x, 0);
                        d1 = __dp4a(b1, xv0.y, d1);
                        d1 = __dp4a(b2, xv0.z, d1);
                        d1 = __dp4a(b3, xv0.w, d1);
                        d_tot[t] = d0 + (d1 << 1);
                    }
                }
                {
                    const int a4 = expand_nibble_pm1((m0 >> 16) & 15u), b4 = expand_nibble_pm1((m1 >> 16) & 15u);
                    const int a5 = expand_nibble_pm1((m0 >> 20) & 15u), b5 = expand_nibble_pm1((m1 >> 20) & 15u);
                    const int a6 = expand_nibble_pm1((m0 >> 24) & 15u), b6 = expand_nibble_pm1((m1 >> 24) & 15u);
                    const int a7 = expand_nibble_pm1(m0 >> 28),         b7 = expand_nibble_pm1(m1 >> 28);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const int4 xv1 = s_xq4[t * g_int4_stride + (g << 1) + 1];
                        int d0 = __dp4a(a4, xv1.x, 0);
                        d0 = __dp4a(a5, xv1.y, d0);
                        d0 = __dp4a(a6, xv1.z, d0);
                        d0 = __dp4a(a7, xv1.w, d0);
                        int d1 = __dp4a(b4, xv1.x, 0);
                        d1 = __dp4a(b5, xv1.y, d1);
                        d1 = __dp4a(b6, xv1.z, d1);
                        d1 = __dp4a(b7, xv1.w, d1);
                        acc[t] = fmaf(sc * s_dx[t * n_groups + g], static_cast<float>(d_tot[t] + d0 + (d1 << 1)), acc[t]);
                    }
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = wp_sum(acc[t]);
            if (lane == 0) {
                scores[size_t(t) * vocab + row] = v;
                if (isfinite(v)) {
                    local_max[t] = fmaxf(local_max[t], v);
                    local_min[t] = fminf(local_min[t], v);
                } else {
                    local_nf_mask |= (1u << t);
                }
            }
        }
    }

    __shared__ float sm_max[4][NT];
    __shared__ float sm_min[4][NT];
    __shared__ uint32_t sm_nf[4];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            sm_max[warp][t] = local_max[t];
            sm_min[warp][t] = local_min[t];
        }
        sm_nf[warp] = local_nf_mask;
    }
    __syncthreads();
    if (tid < NT) {
        float bmax = -INFINITY, bmin = INFINITY;
        uint32_t nf_all = 0u;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            bmax = fmaxf(bmax, sm_max[w][tid]);
            bmin = fminf(bmin, sm_min[w][tid]);
            nf_all |= sm_nf[w];
        }
        uint32_t* a = aux + size_t(tid) * kAuxInts;
        if (isfinite(bmax)) atomicMax(&a[kAuxMaxOrd], f32_to_ord(bmax));
        if (isfinite(bmin)) atomicMin(&a[kAuxMinOrd], f32_to_ord(bmin));
        if ((nf_all >> tid) & 1u) atomicOr(&a[kAuxNonFinite], 1u);
    }
}

__global__ void proxy_hist_multi_kernel(const float* __restrict__ scores,
                                        const uint32_t* __restrict__ aux,
                                        uint32_t* __restrict__ hist,
                                        int vocab) {
    const int r = blockIdx.y;
    const float* sc = scores + size_t(r) * vocab;
    const uint32_t* a = aux + size_t(r) * kAuxInts;
    uint32_t* h = hist + size_t(r) * kHistBins;

    __shared__ uint32_t sh[kHistBins];
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    const float hi = ord_to_f32(a[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(a[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = sc[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) {
        if (sh[i]) atomicAdd(&h[i], sh[i]);
    }
}

__global__ void proxy_find_cut_multi_kernel(const uint32_t* __restrict__ hist,
                                            uint32_t* __restrict__ aux,
                                            int k_cand) {
    static_assert(kHistBins % 256 == 0, "kHistBins must be a multiple of 256");
    constexpr int kPerThread = kHistBins / 256;
    const int r = blockIdx.x;
    const uint32_t* h = hist + size_t(r) * kHistBins;
    uint32_t* a = aux + size_t(r) * kAuxInts;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    uint32_t csum = 0u;
    #pragma unroll
    for (int i = 0; i < kPerThread; ++i) {
        csum += h[(kHistBins - 1) - (tid * kPerThread + i)];
    }
    uint32_t wsum = csum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up_sync(0xffffffffu, wsum, off);
        if (lane >= off) wsum += up;
    }
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[8];
    if (lane == 31) sm_w[warp] = wsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t run = 0u;
        for (int w = 0; w < 8; ++w) {
            sm_woff[w] = run;
            run += sm_w[w];
        }
    }
    __syncthreads();
    const uint32_t end_above = sm_woff[warp] + wsum;
    const uint32_t start_above = end_above - csum;
    const uint32_t target = static_cast<uint32_t>(k_cand);
    if (target == 0u) {
        if (tid == 0) {
            a[kAuxCutBin] = kHistBins - 1;
            a[kAuxEqBudget] = 0u;
        }
        return;
    }
    if (start_above < target && end_above >= target) {
        uint32_t above = start_above;
        for (int i = 0; i < kPerThread; ++i) {
            const int b = (kHistBins - 1) - (tid * kPerThread + i);
            const uint32_t c = h[b];
            if (above + c >= target) {
                a[kAuxCutBin] = static_cast<uint32_t>(b);
                a[kAuxEqBudget] = target - above;
                return;
            }
            above += c;
        }
    } else if (tid == 255 && end_above < target) {
        a[kAuxCutBin] = 0u;
        a[kAuxEqBudget] = target;
    }
}

__global__ void proxy_collect_multi_kernel(const float* __restrict__ scores,
                                           uint32_t* __restrict__ aux,
                                           int* __restrict__ cand_ids,
                                           int vocab, int k_cand, int k_cap) {
    const int r = blockIdx.y;
    const float* sc = scores + size_t(r) * vocab;
    uint32_t* a = aux + size_t(r) * kAuxInts;
    int* cids = cand_ids + size_t(r) * k_cap;

    const float hi = ord_to_f32(a[kAuxMaxOrd]);
    const float raw_lo = ord_to_f32(a[kAuxMinOrd]);
    const float lo = fmaxf(raw_lo, hi - 64.0f);
    const float inv_span = (hi > lo) ? (float(kHistBins - 1) / (hi - lo)) : 0.0f;
    const int cut_bin = static_cast<int>(a[kAuxCutBin]);
    const uint32_t eq_budget = a[kAuxEqBudget];

    const int stride = gridDim.x * blockDim.x;
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < vocab; row += stride) {
        const float v = sc[row];
        int bin = kHistBins - 1;
        if (isfinite(v) && inv_span > 0.0f) {
            bin = __float2int_rd((v - lo) * inv_span);
            bin = max(0, min(kHistBins - 1, bin));
        }
        bool take = (bin > cut_bin);
        if (!take && bin == cut_bin) {
            take = (atomicAdd(&a[kAuxEqTaken], 1u) < eq_budget);
        }
        if (take) {
            const uint32_t pos = atomicAdd(&a[kAuxOutCount], 1u);
            if (pos < static_cast<uint32_t>(k_cand)) {
                cids[pos] = row;
            }
        }
    }
}

__global__ void reduce_top20_candidates_multi_stage1(const int* __restrict__ cand_ids,
                                                     const float* __restrict__ cand_scores,
                                                     const uint32_t* __restrict__ aux,
                                                     int k_cap, int k_eff,
                                                     uint64_t* __restrict__ out) {
    using Sort = cub::BlockRadixSort<uint64_t, 128, 8>;
    __shared__ typename Sort::TempStorage storage;
    const int r = blockIdx.y;
    const uint32_t* a = aux + size_t(r) * kAuxInts;
    const int* cids = cand_ids + size_t(r) * k_cap;
    const float* csc = cand_scores + size_t(r) * k_cap;
    const int n_cand = min(static_cast<int>(a[kAuxOutCount]), k_eff);
    uint64_t items[8];
    for (int i = 0; i < 8; ++i) {
        const int idx = blockIdx.x * top_tile + threadIdx.x + 128 * i;
        items[i] = (idx < n_cand) ? rank_logit(csc[idx], static_cast<unsigned>(cids[idx])) : 0ull;
    }
    Sort(storage).SortDescendingBlockedToStriped(items);
    if (threadIdx.x < shortlist) {
        out[(size_t(r) * gridDim.x + blockIdx.x) * shortlist + threadIdx.x] = items[0];
    }
}

__global__ void unpack_top20_candidates_multi_kernel(const uint64_t* __restrict__ keys,
                                                     const uint32_t* __restrict__ aux,
                                                     RankedLogit* __restrict__ out) {
    const int r = blockIdx.x;
    const int i = threadIdx.x;
    if (i >= shortlist) return;
    const uint32_t* a = aux + size_t(r) * kAuxInts;
    const uint64_t key = keys[size_t(r) * shortlist + i];
    if (a[kAuxNonFinite] || !key || key == UINT64_MAX) {
        out[size_t(r) * shortlist + i] = {-1, 0.0f};
        return;
    }
    const int id = static_cast<int>(~static_cast<unsigned>(key));
    const uint32_t ord = static_cast<uint32_t>(key >> 32);
    out[size_t(r) * shortlist + i] = {id, ord_to_f32(ord)};
}

} // namespace head_proxy_detail

struct HeadProxy {
    int bits = 0;      // 1 or 2
    int width = 0;     // K (multiple of 32, <= 4096 for smem fast path)
    int vocab = 0;
    int k_cand = 0;
    int max_batch = 1;
    int sm_count = 0;
    void* d_codes = nullptr;
    __half* d_scales = nullptr;
    float* d_proxy_scores = nullptr;
    uint32_t* d_aux = nullptr;
    uint32_t* d_hist = nullptr;
    int* d_cand_ids = nullptr;
    float* d_cand_scores = nullptr;
    size_t bytes = 0;

    HeadProxy() = default;
    HeadProxy(const HeadProxy&) = delete;
    HeadProxy& operator=(const HeadProxy&) = delete;
    ~HeadProxy() { release(); }

    bool ready() const { return d_codes != nullptr && bits > 0; }

    static size_t estimate_bytes(int bits_, int width_, int vocab_, int k_cand_,
                                 int max_batch_ = 1, bool own_scores = true) {
        const size_t n_groups = static_cast<size_t>(width_ >> 5);
        const size_t code_bytes = size_t(vocab_) * n_groups * (bits_ == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scale_bytes = size_t(vocab_) * n_groups * sizeof(__half);
        const size_t score_bytes = own_scores ? (size_t(vocab_) * sizeof(float)) : 0;
        const size_t work_bytes = score_bytes +
                                  size_t(max_batch_) * size_t(k_cand_) * (sizeof(int) + sizeof(float)) +
                                  size_t(max_batch_) * size_t(head_proxy_detail::kHistBins + head_proxy_detail::kAuxInts) * sizeof(uint32_t);
        return code_bytes + scale_bytes + work_bytes;
    }

    void release() {
        auto fr = [](auto*& p) {
            if (p) { cudaFree(p); p = nullptr; }
        };
        fr(d_codes);
        fr(d_scales);
        fr(d_proxy_scores);
        fr(d_aux);
        fr(d_hist);
        fr(d_cand_ids);
        fr(d_cand_scores);
        bits = width = vocab = k_cand = 0;
        max_batch = 1;
        bytes = 0;
    }

    // Build proxy in slices using caller-supplied dequant callback:
    //   dequant_slice(int row0, int rn, float* d_tmp_f32, cudaStream_t s)
    template <typename DequantFn>
    void init(int bits_, int width_, int vocab_, int k_cand_, cudaStream_t stream, DequantFn&& dequant_slice,
              int max_batch_ = 1, bool own_scores = true) {
        release();
        if ((bits_ != 1 && bits_ != 2) || width_ <= 0 || (width_ % 32) != 0 || width_ > 4096 || vocab_ <= 0) {
            return;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return;
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        if (sm_count <= 0) sm_count = 32;

        bits = bits_;
        width = width_;
        vocab = vocab_;
        k_cand = std::clamp(k_cand_, 64, vocab_);
        max_batch = std::clamp(max_batch_, 1, 8);

#ifndef STRATA_USE_HIP
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        if (head_proxy_detail::proxy_carveout_enabled(cc_maj, cc_min)) {
            // 33 KB SMEM/CTA fits 3 CTAs/SM on SM89 with 100 KB carveout vs 1 CTA/SM at default 64 KB (bit-exact).
            if (bits == 1) {
                (void)cudaFuncSetAttribute(head_proxy_detail::proxy_gemv_smem_kernel<1>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            } else {
                (void)cudaFuncSetAttribute(head_proxy_detail::proxy_gemv_smem_kernel<2>,
                                           cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared);
            }
            (void)cudaGetLastError();
        }
#endif
        const size_t n_groups = static_cast<size_t>(width >> 5);
        const size_t code_bytes = size_t(vocab) * n_groups * (bits == 1 ? sizeof(uint32_t) : sizeof(uint2));
        const size_t scale_bytes = size_t(vocab) * n_groups * sizeof(__half);
        auto alloc = [](auto** p, size_t n, const char* what) {
            cudaError_t err = cudaMalloc(reinterpret_cast<void**>(p), n);
            if (err != cudaSuccess) throw std::runtime_error(std::string("Qwen4 head proxy ") + what + ": " + cudaGetErrorString(err));
        };
        try {
            alloc(&d_codes, code_bytes, "codes");
            alloc(&d_scales, scale_bytes, "scales");
            if (own_scores) {
                alloc(&d_proxy_scores, size_t(vocab) * sizeof(float), "scores");
            }
            alloc(&d_aux, size_t(max_batch) * head_proxy_detail::kAuxInts * sizeof(uint32_t), "aux");
            alloc(&d_hist, size_t(max_batch) * head_proxy_detail::kHistBins * sizeof(uint32_t), "hist");
            alloc(&d_cand_ids, size_t(max_batch) * size_t(k_cand) * sizeof(int), "cand_ids");
            alloc(&d_cand_scores, size_t(max_batch) * size_t(k_cand) * sizeof(float), "cand_scores");
            bytes = estimate_bytes(bits, width, vocab, k_cand, max_batch, own_scores);

            constexpr int kSlice = 4096;
            const int slice_rows = std::min(kSlice, vocab);
            float* d_tmp = nullptr;
            alloc(&d_tmp, size_t(slice_rows) * width * sizeof(float), "tmp");
            try {
                for (int r0 = 0; r0 < vocab; r0 += slice_rows) {
                    const int rn = std::min(slice_rows, vocab - r0);
                    dequant_slice(r0, rn, d_tmp, stream);
                    if (bits == 1) {
                        head_proxy_detail::build_proxy_kernel<1><<<dim3(static_cast<unsigned>(n_groups), rn), 32, 0, stream>>>(
                            d_tmp, d_codes, d_scales, width, r0, rn);
                    } else {
                        head_proxy_detail::build_proxy_kernel<2><<<dim3(static_cast<unsigned>(n_groups), rn), 32, 0, stream>>>(
                            d_tmp, d_codes, d_scales, width, r0, rn);
                    }
                }
                cudaError_t err = cudaStreamSynchronize(stream);
                if (err != cudaSuccess) throw std::runtime_error(std::string("Qwen4 head proxy sync: ") + cudaGetErrorString(err));
            } catch (...) {
                cudaFree(d_tmp);
                throw;
            }
            cudaFree(d_tmp);
        } catch (...) {
            release();
            throw;
        }
    }

    // Populate d_cand_ids[0..n_cand) with the top k_cand candidate row indices.
    void shortlist_candidates(const float* d_x, cudaStream_t stream, float* external_scores = nullptr) const {
        float* scores_buf = external_scores ? external_scores : d_proxy_scores;
        if (vocab <= k_cand) {
            head_proxy_detail::proxy_fill_all_kernel<<<(vocab + 255) / 256, 256, 0, stream>>>(
                d_cand_ids, d_aux, vocab);
            return;
        }
        head_proxy_detail::proxy_reset_aux_kernel<<<1, 256, 0, stream>>>(d_aux, d_hist);
        const int n_groups = width >> 5;
        const size_t smem_bytes = (width <= 2048)
            ? (size_t(n_groups) * 129 * sizeof(float))
            : ((size_t(n_groups) * 33 + size_t(n_groups)) * sizeof(float));
        const int grid = std::min((vocab + 3) / 4, sm_count * 12);
        if (bits == 1) {
            head_proxy_detail::proxy_gemv_smem_kernel<1><<<grid, 128, smem_bytes, stream>>>(
                d_codes, d_scales, d_x, scores_buf, d_aux, width, vocab);
        } else {
            head_proxy_detail::proxy_gemv_smem_kernel<2><<<grid, 128, smem_bytes, stream>>>(
                d_codes, d_scales, d_x, scores_buf, d_aux, width, vocab);
        }
        const int hgrid = std::min((vocab + 255) / 256, sm_count * 4);
        head_proxy_detail::proxy_hist_kernel<<<hgrid, 256, 0, stream>>>(scores_buf, d_aux, d_hist, vocab);
        if (head_proxy_detail::proxy_opt_enabled()) {
            head_proxy_detail::proxy_find_cut_parallel_kernel<<<1, 256, 0, stream>>>(d_hist, d_aux, k_cand);
        } else {
            head_proxy_detail::proxy_find_cut_kernel<<<1, 1, 0, stream>>>(d_hist, d_aux, k_cand);
        }
        head_proxy_detail::proxy_collect_kernel<<<hgrid, 256, 0, stream>>>(scores_buf, d_aux, d_cand_ids, vocab, k_cand);
    }

    // Batched multi-row (B = 1..max_batch <= 8) shortlist using Q8_1 x 1-bit/2-bit __dp4a GEMV.
    // Reuses caller's `scores_buf` (size >= B * vocab floats, e.g. d_logits) for zero extra VRAM.
    void shortlist_candidates_multi(const int8_t* d_xq, const __half2* d_xds, int B, int k_eff,
                                    float* scores_buf, cudaStream_t stream) const {
        const int k_use = std::clamp(k_eff, 64, k_cand);
        if (vocab <= k_use) {
            head_proxy_detail::proxy_fill_all_multi_kernel<<<dim3((vocab + 255) / 256, B), 256, 0, stream>>>(
                d_cand_ids, d_aux, vocab, k_cand, B);
            return;
        }
        head_proxy_detail::proxy_reset_aux_multi_kernel<<<B, 256, 0, stream>>>(d_aux, d_hist, B);
        const int n_groups = width >> 5;
        const size_t xq_bytes = (size_t(B) * width + 15u) & ~size_t(15u);
        const size_t smem_bytes = xq_bytes + size_t(B) * n_groups * sizeof(float);
        const int grid = std::min((vocab + 3) / 4, sm_count * 12);
        auto launch_gemv = [&](auto bits_tag) {
            constexpr int BT = decltype(bits_tag)::value;
            switch (B) {
                case 1: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 1><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 2: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 2><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 3: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 3><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 4: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 4><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 5: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 5><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 6: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 6><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 7: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 7><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                case 8: head_proxy_detail::proxy_gemv_dp4a_multi_kernel<BT, 8><<<grid, 128, smem_bytes, stream>>>(d_codes, d_scales, d_xq, d_xds, scores_buf, d_aux, width, vocab); break;
                default: break;
            }
        };
        if (bits == 1) launch_gemv(std::integral_constant<int, 1>{});
        else launch_gemv(std::integral_constant<int, 2>{});

        const int hgrid = std::min((vocab + 255) / 256, sm_count * 4);
        head_proxy_detail::proxy_hist_multi_kernel<<<dim3(hgrid, B), 256, 0, stream>>>(scores_buf, d_aux, d_hist, vocab);
        head_proxy_detail::proxy_find_cut_multi_kernel<<<B, 256, 0, stream>>>(d_hist, d_aux, k_use);
        head_proxy_detail::proxy_collect_multi_kernel<<<dim3(hgrid, B), 256, 0, stream>>>(
            scores_buf, d_aux, d_cand_ids, vocab, k_use, k_cand);
    }

    void argmax_candidates(int* d_out_id, cudaStream_t stream) const {
        head_proxy_detail::proxy_argmax_candidates_kernel<<<1, 256, 0, stream>>>(
            d_cand_ids, d_cand_scores, d_aux, k_cand, d_out_id);
    }

    void top20_candidates(uint64_t* keys, uint64_t* next, RankedLogit* out, cudaStream_t stream) const {
        int tiles = (k_cand + top_tile - 1) / top_tile;
        head_proxy_detail::reduce_top20_candidates_stage1<<<tiles, 128, 0, stream>>>(
            d_cand_ids, d_cand_scores, d_aux, k_cand, keys);
        while (tiles > 1) {
            const int count = tiles * shortlist;
            tiles = (count + top_tile - 1) / top_tile;
            reduce_top20<false><<<dim3(tiles, 1), 128, 0, stream>>>(nullptr, keys, count, next);
            auto* tmp = keys;
            keys = next;
            next = tmp;
        }
        head_proxy_detail::unpack_top20_candidates_kernel<<<1, shortlist, 0, stream>>>(
            keys, d_cand_ids, d_cand_scores, d_aux, k_cand, out);
    }

    void top20_candidates_multi(int B, int k_eff, uint64_t* keys, uint64_t* next,
                                RankedLogit* out, cudaStream_t stream) const {
        const int k_use = std::clamp(k_eff, 64, k_cand);
        int tiles = (k_use + top_tile - 1) / top_tile;
        head_proxy_detail::reduce_top20_candidates_multi_stage1<<<dim3(tiles, B), 128, 0, stream>>>(
            d_cand_ids, d_cand_scores, d_aux, k_cand, k_use, keys);
        while (tiles > 1) {
            const int count = tiles * shortlist;
            tiles = (count + top_tile - 1) / top_tile;
            reduce_top20<false><<<dim3(tiles, B), 128, 0, stream>>>(nullptr, keys, count, next);
            auto* tmp = keys;
            keys = next;
            next = tmp;
        }
        head_proxy_detail::unpack_top20_candidates_multi_kernel<<<B, shortlist, 0, stream>>>(
            keys, d_aux, out);
    }
};

} // namespace qwen4
