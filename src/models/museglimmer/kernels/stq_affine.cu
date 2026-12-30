// src/models/museglimmer/kernels/stq_affine.cu - fast block-affine transcode of the STQ inner matrices.
// The STQ outer architecture (suh input Hadamard/scale, svh output Hadamard/scale) stays exact; only the inner
// PAIR1-trellis matrix is replaced by a packed 4-bit (E2M1) or 3-bit (linear symmetric) per-128-K format.
//
// Layout (direct HMMA.884, QS4):
//   rows in 8-row groups; K in 512-value chunks = four 128-K blocks (kb class qp = 0..3).
//   One warp's 32 lanes cover one 8-row group: lane = (qp << 2) | (ab & 3) | ((ab >> 2) << 4), where ab = row % 8
//   is the mma884 A/B index and qp = (lane >> 2) & 3 is the K-block class of the four products.
//   Each lane's K128 block is split into four 32-value subchunks (16 bytes at 4 bits, 12 bytes at 3 bits):
//   codes[group][chunk][sub][lane][subbytes], so a warp's load of a subchunk is contiguous (512/384 bytes).
//   Scales are fp16 [K/128][rows] (one per K128 block/row).
#include "basalt/models/museglimmer/stq_dense.hpp"

#include "stq_pair_common.cuh"
#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/weight_load.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

constexpr uint64_t kAlign = 256;
inline uint64_t align_up(uint64_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

// Per 32-value subchunk bytes (each lane holds one row's K128 block).
__host__ __device__ inline int sub_bytes(int bits) { return bits == 4 ? 16 : 12; }

__device__ __forceinline__ int direct_lane(int qp, int ab) {
    return (qp << 2) | (ab & 3) | ((ab >> 2) << 4);
}
__device__ __forceinline__ int direct_qp(int lane) { return (lane >> 2) & 3; }
__device__ __forceinline__ int direct_ab(int lane) { return (lane & 3) + 4 * (lane >> 4); }

__device__ __forceinline__ uint32_t e2m1_pair_bits(uint32_t byte) {
    const uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    const uint32_t bits = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    return bits | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
}

__device__ __forceinline__ uint32_t pair3_bits(uint32_t p, __half2 sc2) {
    const uint32_t sel = (p & 7u) | (((p >> 3) & 7u) << 4);
    const uint32_t qb = __byte_perm(0xB8BEC1C3u, 0x43413E38u, sel);
    const uint32_t packed = __byte_perm(qb, 0u, 0x1404u);
    const __half2 h = *reinterpret_cast<const __half2*>(&packed);
    const __half2 o = __hmul2(h, sc2);
    return *reinterpret_cast<const uint32_t*>(&o);
}

__device__ __forceinline__ uint32_t e2m1_scaled_pair(uint32_t byte, __half2 sc2) {
    const uint32_t hb = e2m1_pair_bits(byte);
    const __half2 h = *reinterpret_cast<const __half2*>(&hb);
    const __half2 o = __hmul2(h, sc2);
    return *reinterpret_cast<const uint32_t*>(&o);
}

__device__ __forceinline__ int q_code(float x, int bits, float& lv) {
    const bool neg = x < 0.f;
    const float a = fabsf(x);
    if (bits == 4) {
        int idx = 0;
        if (a >= 0.25f) idx = 1;
        if (a >= 0.75f) idx = 2;
        if (a >= 1.25f) idx = 3;
        if (a >= 1.75f) idx = 4;
        if (a >= 2.5f) idx = 5;
        if (a >= 3.5f) idx = 6;
        if (a >= 5.0f) idx = 7;
        constexpr float lev[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        lv = neg ? -lev[idx] : lev[idx];
        return (neg ? 8 : 0) | idx;
    }
    int idx = (a >= 1.0f ? 1 : 0) + (a >= 2.0f ? 1 : 0) + (a >= 3.0f ? 1 : 0);
    const float mag = 0.5f + (float) idx;
    lv = neg ? -mag : mag;
    return neg ? (3 - idx) : (4 + idx);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// One block (128 threads) per (strip row, K/128 block). Threads own natural k within the K128 block; one shared
// reduction fits a 128-value group. Codes are written into the direct-HMMA lane layout.
template<int BITS>
__global__ void __launch_bounds__(128) affine_encode_kernel(const __half* __restrict__ src, int row0, int rows_strip,
                                                             int rows_total, int K, uint8_t* __restrict__ codes,
                                                             uint16_t* __restrict__ scales) {
    __shared__ float red[4];
    __shared__ uint16_t sh_scale;
    __shared__ uint8_t sh_code[128];
    const int tid = (int) threadIdx.x;
    const int rloc = (int) blockIdx.x, kb = (int) blockIdx.y;
    if (rloc >= rows_strip) return;
    const float x = __half2float(src[(size_t) rloc * (size_t) K + (size_t) kb * 128u + (size_t) tid]);
    const int lane = tid & 31, warp = tid >> 5;
    auto group_max = [&](float v) {
        v = warp_max(v);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        const float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        __syncthreads();
        return r;
    };
    auto group_sum = [&](float v) {
        v = warp_sum(v);
        if (lane == 0) red[warp] = v;
        __syncthreads();
        const float r = (red[0] + red[1]) + (red[2] + red[3]);
        __syncthreads();
        return r;
    };
    constexpr float kLevelMax = BITS == 4 ? 6.0f : 3.5f;
    const float amax = group_max(fabsf(x));
    float s = amax > 1e-20f ? amax / kLevelMax : 1.0f;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        float lv;
        (void) q_code(x / s, BITS, lv);
        const float dot = group_sum(x * lv);
        const float nrm = group_sum(lv * lv);
        if (nrm > 1e-30f) s = dot / nrm;
        if (!(s > 1e-20f) || !isfinite(s)) s = 1.0f;
    }
    const uint16_t sh = __half_as_ushort(__float2half_rn(s));
    const float sf = __half2float(__ushort_as_half(sh));
    float lv;
    const int code = q_code(x / sf, BITS, lv);
    if (tid == 0) sh_scale = sh;
    sh_code[tid] = (uint8_t) code;
    __syncthreads();

    const int row = row0 + rloc;
    const int group = row >> 3, ab = row & 7;
    const int nchunks = K / 512;
    const int chunk = kb >> 2, qp = kb & 3;
    const int dlane = direct_lane(qp, ab);
    if constexpr (BITS == 4) {
        if (tid < 64) {
            const int sub = tid >> 4, j = tid & 15;
            const uint8_t b = (uint8_t) ((sh_code[sub * 32 + 2 * j] & 15u) |
                                         ((sh_code[sub * 32 + 2 * j + 1] & 15u) << 4));
            const size_t off = ((((size_t) group * (size_t) nchunks + (size_t) chunk) * 4u + (size_t) sub) * 32u +
                                (size_t) dlane) *
                                   16u +
                               (size_t) j;
            codes[off] = b;
        }
    } else {
        if (tid < 16) {
            const int sub = tid >> 2, g8 = tid & 3;
            uint32_t v = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) v |= ((uint32_t) (sh_code[sub * 32 + g8 * 8 + j] & 7u)) << (3 * j);
            const size_t off = ((((size_t) group * (size_t) nchunks + (size_t) chunk) * 4u + (size_t) sub) * 32u +
                                (size_t) dlane) *
                                   12u +
                               (size_t) g8 * 3u;
            codes[off + 0] = (uint8_t) (v & 0xffu);
            codes[off + 1] = (uint8_t) ((v >> 8) & 0xffu);
            codes[off + 2] = (uint8_t) ((v >> 16) & 0xffu);
        }
    }
    if (tid == 0) scales[(size_t) kb * (size_t) rows_total + (size_t) row] = sh_scale;
}

// Prompt path: decode one (8-row group, K512 chunk) per warp into natural-K row-major FP16 using an 8 KiB shared
// staging buffer per warp, then copy the eight 1 KiB rows out coalesced.
template<int BITS>
__global__ void __launch_bounds__(128) affine_dequant_strip_kernel(const uint8_t* __restrict__ codes,
                                                                   const uint16_t* __restrict__ scales,
                                                                   int64_t rows_total, int64_t K, int row0, int rows,
                                                                   __half* __restrict__ out) {
    __shared__ __align__(16) __half sh[4][8][512];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group_local = (int) blockIdx.x * 4 + warp;   // task = (group_local * nchunks + chunk)
    const int nchunks = (int) (K / 512);
    const int ngroups = rows / 8;
    const int task = group_local;
    const int total_tasks = ngroups * nchunks;
    if (task >= total_tasks) return;
    const int group_local_i = task / nchunks, chunk = task - group_local_i * nchunks;
    const int group = (row0 >> 3) + group_local_i;
    const int qp = direct_qp(lane), ab = direct_ab(lane);
    const int kb = chunk * 4 + qp;
    const int row_global = group * 8 + ab;
    const size_t scoff = (size_t) kb * (size_t) rows_total + (size_t) row_global;
    (void) scoff;
    const uint16_t scb = scales[(size_t) kb * (size_t) rows_total + (size_t) row_global];
    const __half hs = __ushort_as_half(scb);
    const __half2 sc2 = __halves2half2(hs, hs);
    const int sbytes = sub_bytes(BITS);
    const size_t base = (((size_t) group * (size_t) nchunks + (size_t) chunk) * 4u * 32u + (size_t) lane) * (size_t) sbytes;
    __half* dstrow = &sh[warp][ab][qp * 128];
    if constexpr (BITS == 4) {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint4 w = basalt::volta::ldg_weight(reinterpret_cast<const uint4*>(codes + base + (size_t) sub * 32u * 16u));
            const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
            uint32_t o[16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = ws[i];
                o[4 * i + 0] = e2m1_scaled_pair(v & 0xffu, sc2);
                o[4 * i + 1] = e2m1_scaled_pair((v >> 8) & 0xffu, sc2);
                o[4 * i + 2] = e2m1_scaled_pair((v >> 16) & 0xffu, sc2);
                o[4 * i + 3] = e2m1_scaled_pair((v >> 24) & 0xffu, sc2);
            }
            uint4* dp = reinterpret_cast<uint4*>(dstrow + sub * 32);
            dp[0] = make_uint4(o[0], o[1], o[2], o[3]);
            dp[1] = make_uint4(o[4], o[5], o[6], o[7]);
            dp[2] = make_uint4(o[8], o[9], o[10], o[11]);
            dp[3] = make_uint4(o[12], o[13], o[14], o[15]);
        }
    } else {
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(codes + base + (size_t) sub * 32u * 12u);
            const uint32_t w0 = basalt::volta::ldg_weight(p), w1 = basalt::volta::ldg_weight(p + 1),
                           w2 = basalt::volta::ldg_weight(p + 2);
            uint32_t o[16];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t v12;
                switch (q) {
                    case 0: v12 = w0 & 0xfffu; break;
                    case 1: v12 = (w0 >> 12) & 0xfffu; break;
                    case 2: v12 = ((w0 >> 24) | (w1 << 8)) & 0xfffu; break;
                    case 3: v12 = (w1 >> 4) & 0xfffu; break;
                    case 4: v12 = (w1 >> 16) & 0xfffu; break;
                    case 5: v12 = ((w1 >> 28) | (w2 << 4)) & 0xfffu; break;
                    case 6: v12 = (w2 >> 8) & 0xfffu; break;
                    default: v12 = (w2 >> 20) & 0xfffu; break;
                }
                o[2 * q + 0] = pair3_bits(v12 & 63u, sc2);
                o[2 * q + 1] = pair3_bits((v12 >> 6) & 63u, sc2);
            }
            uint4* dp = reinterpret_cast<uint4*>(dstrow + sub * 32);
            dp[0] = make_uint4(o[0], o[1], o[2], o[3]);
            dp[1] = make_uint4(o[4], o[5], o[6], o[7]);
            dp[2] = make_uint4(o[8], o[9], o[10], o[11]);
            dp[3] = make_uint4(o[12], o[13], o[14], o[15]);
        }
    }
    __syncwarp();
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        __half* dst = out + ((size_t) group_local_i * 8u + (size_t) r) * (size_t) K + (size_t) chunk * 512u;
        const __half* src = &sh[warp][r][0];
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        d4[lane] = s4[lane];
        d4[lane + 32] = s4[lane + 32];
    }
}

struct AffineRowsArgs {
    const uint8_t* codes;
    const uint16_t* scales;
    const __half* hi;
    const float* inv;
    float* out;
    int rows, K, T;
    int ksplit;
    size_t split_stride;   ///< T * rows floats
};

// Direct HMMA.884 decode: 4 warps per block, each warp one 8-row group and four K-block products (QS4). Each lane
// owns one weight row's K128 block per chunk, split into four 32-value subchunks (one coalesced warp load each).
template<int BITS, int NT, int TFULL>
__global__ void __launch_bounds__(128, 6) affine_rows_hmma884_kernel(AffineRowsArgs a) {
    using namespace basalt::kernels;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = (int) blockIdx.x * 4 + warp;
    const int rowbase = group * 8;
    const int qp = direct_qp(lane), ab = direct_ab(lane);
    const int row = rowbase + ab;
    const int sp = (int) blockIdx.y;
    const int nchunks = a.K / 512;
    const int chunk_lo = nchunks * sp / a.ksplit;
    const int chunk_hi = nchunks * (sp + 1) / a.ksplit;
    const int sbytes = sub_bytes(BITS);
    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;
    const __half* hi = a.hi;
    const int TT = TFULL > 0 ? TFULL : a.T;
    auto load_b_tile = [&](int k16, uint4 (&B0)[NT], uint4 (&B1)[NT]) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = t * 8 + ab;
            if (TFULL > 0 || tok < TT) {
                const uint4* bp = reinterpret_cast<const uint4*>(hi + ((size_t) k16 * (size_t) TT + (size_t) tok) * 16u);
                B0[t] = __ldg(bp);
                B1[t] = __ldg(bp + 1);
            } else {
                B0[t] = make_uint4(0u, 0u, 0u, 0u);
                B1[t] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    bk::pdl_wait();
    uint16_t scb = 0;
    if (chunk_lo < chunk_hi)
        scb = __ldg(a.scales + (size_t) (chunk_lo * 4 + qp) * (size_t) a.rows + (size_t) row);
    for (int chunk = chunk_lo; chunk < chunk_hi; ++chunk) {
        uint16_t next_scb = 0;
        if (chunk + 1 < chunk_hi)
            next_scb = __ldg(a.scales + (size_t) ((chunk + 1) * 4 + qp) * (size_t) a.rows + (size_t) row);
        const int kb = chunk * 4 + qp;
        const __half hs = __ushort_as_half(scb);
        const __half2 sc2 = __halves2half2(hs, hs);
        const size_t base =
            (((size_t) group * (size_t) nchunks + (size_t) chunk) * 4u * 32u + (size_t) lane) * (size_t) sbytes;
        if constexpr (BITS == 4) {
            const uint8_t* cbase = a.codes + base;
            uint4 cw = basalt::volta::ldg_weight(reinterpret_cast<const uint4*>(cbase));
#pragma unroll 2
            for (int sub = 0; sub < 4; ++sub) {
                uint4 cw_next;
                if (sub < 3)
                    cw_next = basalt::volta::ldg_weight(
                        reinterpret_cast<const uint4*>(cbase + (size_t) (sub + 1) * 32u * 16u));
                const uint32_t ws[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint4 B0[NT], B1[NT];
                    load_b_tile(kb * 8 + sub * 2 + g, B0, B1);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const uint32_t wv = ws[2 * g + (q4 >> 1)];
                        const uint32_t two = (wv >> ((q4 & 1) * 16)) & 0xffffu;
                        const uint32_t a0 = e2m1_scaled_pair(two & 0xffu, sc2);
                        const uint32_t a1 = e2m1_scaled_pair((two >> 8) & 0xffu, sc2);
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            uint32_t b0, b1;
                            if (q4 == 0) { b0 = B0[t].x; b1 = B0[t].y; }
                            else if (q4 == 1) { b0 = B0[t].z; b1 = B0[t].w; }
                            else if (q4 == 2) { b0 = B1[t].x; b1 = B1[t].y; }
                            else { b0 = B1[t].z; b1 = B1[t].w; }
                            mma884(acc[t], a0, a1, b0, b1);
                        }
                    }
                }
                if (sub < 3) cw = cw_next;
            }
        } else {
            const uint8_t* cbase = a.codes + base;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(cbase);
            uint32_t w0 = basalt::volta::ldg_weight(p0), w1 = basalt::volta::ldg_weight(p0 + 1),
                     w2 = basalt::volta::ldg_weight(p0 + 2);
#pragma unroll 2
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t n0 = 0, n1 = 0, n2 = 0;
                if (sub < 3) {
                    const uint32_t* pn = reinterpret_cast<const uint32_t*>(cbase + (size_t) (sub + 1) * 32u * 12u);
                    n0 = basalt::volta::ldg_weight(pn);
                    n1 = basalt::volta::ldg_weight(pn + 1);
                    n2 = basalt::volta::ldg_weight(pn + 2);
                }
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint4 B0[NT], B1[NT];
                    load_b_tile(kb * 8 + sub * 2 + g, B0, B1);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const int q = 4 * g + q4;
                        uint32_t v12;
                        switch (q) {
                            case 0: v12 = w0 & 0xfffu; break;
                            case 1: v12 = (w0 >> 12) & 0xfffu; break;
                            case 2: v12 = ((w0 >> 24) | (w1 << 8)) & 0xfffu; break;
                            case 3: v12 = (w1 >> 4) & 0xfffu; break;
                            case 4: v12 = (w1 >> 16) & 0xfffu; break;
                            case 5: v12 = ((w1 >> 28) | (w2 << 4)) & 0xfffu; break;
                            case 6: v12 = (w2 >> 8) & 0xfffu; break;
                            default: v12 = (w2 >> 20) & 0xfffu; break;
                        }
                        const uint32_t a0 = pair3_bits(v12 & 63u, sc2);
                        const uint32_t a1 = pair3_bits((v12 >> 6) & 63u, sc2);
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            uint32_t b0, b1;
                            if (q4 == 0) { b0 = B0[t].x; b1 = B0[t].y; }
                            else if (q4 == 1) { b0 = B0[t].z; b1 = B0[t].w; }
                            else if (q4 == 2) { b0 = B1[t].x; b1 = B1[t].y; }
                            else { b0 = B1[t].z; b1 = B1[t].w; }
                            mma884(acc[t], a0, a1, b0, b1);
                        }
                    }
                }
                if (sub < 3) { w0 = n0; w1 = n1; w2 = n2; }
            }
        }
        scb = next_scb;
    }
    // QS4: the four products hold partial sums of the same 8x8 tile; fixed xor order combines them.
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 4);
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 8);
        }
    if (qp != 0) return;
    float* om = a.out + (size_t) sp * a.split_stride;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int orow = rowbase + mma884_c_row(lane, e);
            const int tok = t * 8 + mma884_c_col(lane, e);
            if (TFULL > 0 || tok < TT)
                om[(size_t) tok * (size_t) a.rows + (size_t) orow] = acc[t][e] * a.inv[tok];
        }
}

}  // namespace

StqAffineLayout stq_affine_layout(int64_t rows, int64_t K, int bits) {
    StqAffineLayout l;
    if (rows % 8 || K % 512) throw std::invalid_argument("stq_affine_layout: rows must be a multiple of 8, K of 512");
    const uint64_t groups = (uint64_t) rows / 8u;
    const uint64_t nchunks = (uint64_t) K / 512u;
    const uint64_t codes = groups * nchunks * 4u * 32u * (uint64_t) sub_bytes(bits);
    const uint64_t scales = (uint64_t) rows * (uint64_t) (K / 128) * 2u;
    l.codes = 0;
    l.scales = align_up(codes);
    l.suh = align_up(l.scales + scales);
    l.svh = align_up(l.suh + (uint64_t) K * 2u);
    l.bytes = align_up(l.svh + (uint64_t) rows * 2u);
    return l;
}

uint64_t stq_affine_bytes(int64_t rows, int64_t K, int bits) { return stq_affine_layout(rows, K, bits).bytes; }

void stq_affine_encode_strip(const void* src_fp16, int row0, int rows_strip, int K, int bits, int rows_total,
                             void* codes, void* scales, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (bits != 3 && bits != 4) throw std::invalid_argument("stq_affine_encode_strip: bits must be 3 or 4");
    if (K % 512 || rows_strip < 1 || row0 < 0 || row0 + rows_strip > rows_total || row0 % 8)
        throw std::invalid_argument("stq_affine_encode_strip: shape mismatch");
    const dim3 grid((unsigned) rows_strip, (unsigned) (K / 128));
    if (bits == 4)
        affine_encode_kernel<4><<<grid, 128, 0, st>>>(static_cast<const __half*>(src_fp16), row0, rows_strip, rows_total, K,
                                                      static_cast<uint8_t*>(codes), static_cast<uint16_t*>(scales));
    else
        affine_encode_kernel<3><<<grid, 128, 0, st>>>(static_cast<const __half*>(src_fp16), row0, rows_strip, rows_total, K,
                                                      static_cast<uint8_t*>(codes), static_cast<uint16_t*>(scales));
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("stq_affine_encode_strip: ") + cudaGetErrorString(e));
}

void stq_affine_dequant_strip(const uint8_t* codes, const uint16_t* scales, int64_t rows_total, int64_t K, int bits,
                              int row0, int rows, void* out_fp16, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (rows_total % 8 || K % 512 || row0 % 8 || rows % 8)
        throw std::invalid_argument("stq_affine_dequant_strip: shape mismatch");
    const int nchunks = (int) (K / 512);
    const int tasks = (rows / 8) * nchunks;
    const dim3 grid((unsigned) ((tasks + 3) / 4));
    if (bits == 4)
        affine_dequant_strip_kernel<4><<<grid, 128, 0, st>>>(codes, scales, rows_total, K, row0, rows,
                                                             static_cast<__half*>(out_fp16));
    else if (bits == 3)
        affine_dequant_strip_kernel<3><<<grid, 128, 0, st>>>(codes, scales, rows_total, K, row0, rows,
                                                             static_cast<__half*>(out_fp16));
    else
        throw std::invalid_argument("stq_affine_dequant_strip: bits must be 3 or 4");
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("stq_affine_dequant_strip: ") + cudaGetErrorString(e));
}

void stq_affine_rows(const StqDenseMat& m, int T, const StqDecodeScratch& sc, float* out, const void* hi, const float* inv,
                     int ksplit, void* stream) {
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!m.fast_codes || (m.fast_bits != 3 && m.fast_bits != 4))
        throw std::invalid_argument("stq_affine_rows: not a fast-affine matrix");
    if (T < 1 || T > 16) throw std::invalid_argument("stq_affine_rows: T outside 1..16");
    if (m.rows % 32 || m.K % 512) throw std::invalid_argument("stq_affine_rows: unsupported shape");
    if (ksplit < 1 || ksplit > 4) throw std::invalid_argument("stq_affine_rows: ksplit outside 1..4");
    const int nchunks = (int) (m.K / 512);
    if (ksplit > nchunks) ksplit = nchunks;
    AffineRowsArgs a{};
    a.codes = m.fast_codes;
    a.scales = m.fast_scales;
    a.hi = static_cast<const __half*>(hi);
    a.inv = inv;
    a.out = out;
    a.rows = (int) m.rows;
    a.K = (int) m.K;
    a.T = T;
    a.ksplit = ksplit;
    a.split_stride = (size_t) T * (size_t) m.rows;
    const dim3 grid((unsigned) (m.rows / 32), (unsigned) ksplit);
    if (m.fast_bits == 4) {
        if (T <= 8) {
            if (T == 8) affine_rows_hmma884_kernel<4, 1, 8><<<grid, 128, 0, st>>>(a);
            else affine_rows_hmma884_kernel<4, 1, 0><<<grid, 128, 0, st>>>(a);
        } else {
            if (T == 16) affine_rows_hmma884_kernel<4, 2, 16><<<grid, 128, 0, st>>>(a);
            else affine_rows_hmma884_kernel<4, 2, 0><<<grid, 128, 0, st>>>(a);
        }
    } else {
        if (T <= 8) {
            if (T == 8) affine_rows_hmma884_kernel<3, 1, 8><<<grid, 128, 0, st>>>(a);
            else affine_rows_hmma884_kernel<3, 1, 0><<<grid, 128, 0, st>>>(a);
        } else {
            if (T == 16) affine_rows_hmma884_kernel<3, 2, 16><<<grid, 128, 0, st>>>(a);
            else affine_rows_hmma884_kernel<3, 2, 0><<<grid, 128, 0, st>>>(a);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("stq_affine_rows: ") + cudaGetErrorString(e));
    (void) sc;
}

}  // namespace basalt::models::museglimmer
