// src/models/museglimmer/kernels/stq_pair_common.cuh - header-only device helpers shared by Muse Glimmer's dense
// STQ-Trellis (PAIR1) decode and prompt kernels (no __global__ definitions).
// Codebook constants (PAIR1_ROWS, pair1-w16-v1, digest c089b4eb) match tools/convert/stq.py and exl3_common.cuh.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_compat.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer::stq_detail {

constexpr int kHad = 128;

struct PairRow {
    uint32_t mult, rot, mask0, mask1;
};

__host__ __device__ constexpr PairRow pair_row(int n) {
    constexpr PairRow kRows[21] = {
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n24
        {0x58F41BF3u, 3, 0x8ED78C13u, 0x8EEE8C03u},    // n26
        {0x7AA2BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n28
        {0x7B229E11u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n30
        {0x3B22BE15u, 3, 0x8ED78C13u, 0x8ECE8C03u},    // n32
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n34
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n36
        {0x46C63E17u, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n38
        {0x46C63E17u, 19, 0x8F9A8E6Eu, 0x8E258FFEu},   // n40
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n42
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n44
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n46
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n48
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n50
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n52
        {0xF75D60FFu, 19, 0x8E6E8F9Au, 0x8E258FFEu},   // n54
        {0x82439F67u, 19, 0x8E6E8F9Au, 0x8E258FAEu},   // n56
        {0xE2C7FC0Du, 19, 0x8F408FB0u, 0x8F918F89u},   // n58
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n60
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n62
        {0xE2C7FC0Du, 19, 0x8F408FA0u, 0x8F118FC9u},   // n64
    };
    return kRows[(n - 24) / 2];
}
__host__ __device__ constexpr uint32_t pair_mask1_rot3(const PairRow& p) {
    return p.rot == 19 ? ((p.mask1 >> 16) | (p.mask1 << 16)) : p.mask1;
}
__host__ __device__ constexpr int pair_step_end(int n, int t) { return ((t + 1) * n) >> 4; }

template<bool SCALE = true>
__device__ __forceinline__ uint32_t pair_bits_rot3_t(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    const uint32_t product = cw * mult;
    const uint32_t h0 = product & mask0;
    const uint32_t h1 = __funnelshift_l(product, product, 3) & mask1_rot3;
    const uint32_t lo = __byte_perm(h0, h1, 0x5410);
    const uint32_t hi = __byte_perm(h0, h1, 0x7632);
    const __half2 sum = __hadd2(*(const __half2*) &lo, *(const __half2*) &hi);
    if constexpr (!SCALE) return *(const uint32_t*) &sum;
    const __half2 scale = __halves2half2(__ushort_as_half(0x6c00u), __ushort_as_half(0x6c00u));
    const __half2 w = __hmul2(sum, scale);
    return *(const uint32_t*) &w;
}

__device__ __forceinline__ uint32_t pair_bits_rot3(uint32_t cw, uint32_t mult, uint32_t mask0, uint32_t mask1_rot3) {
    return pair_bits_rot3_t<true>(cw, mult, mask0, mask1_rot3);
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef BASALT_VOLTA_ASM
    const uint32_t b[2] = {b0, b1};
    const float c[4] = {d[0], d[1], d[2], d[3]};
    basalt::volta::mma_m16n8k16_f32<false>(d, a, b, c);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// 2x GeForce sm_120 rate FP16-accumulate MMA (used for per-128-K-block partial sums folded into FP32 outer accum).
__device__ __forceinline__ void mma16816_f16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef BASALT_VOLTA_ASM
    const uint32_t b[2] = {b0, b1};
    const uint32_t c[2] = {d[0], d[1]};
    basalt::volta::mma_m16n8k16_f16(d, a, b, c);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// (Lapilli, V100) mma16816_f16 for a single-token window (T == 1): computes only output column 0, which is all the T = 1
// caller stores. m16n8k16's A fragment is already one row group per gid = lane/4 and 4 K positions per tig = lane%4;
// B's column 0 lives in lanes 0..3, so two shuffles per register bring it to every gid, and two xor reductions over tig
// complete the K sum. About an order of magnitude fewer instructions than the generic Volta FMA emulation.
__device__ __forceinline__ void mma16816_f16_t1(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#ifdef BASALT_VOLTA_ASM
    const int lane = (int) (threadIdx.x & 31u), tig = lane & 3;
    const uint32_t bw0 = __shfl_sync(0xffffffffu, b0, tig);
    const uint32_t bw1 = __shfl_sync(0xffffffffu, b1, tig);
    const float b0l = __half2float(__ushort_as_half((unsigned short) (bw0 & 0xffffu)));
    const float b0h = __half2float(__ushort_as_half((unsigned short) (bw0 >> 16)));
    const float b1l = __half2float(__ushort_as_half((unsigned short) (bw1 & 0xffffu)));
    const float b1h = __half2float(__ushort_as_half((unsigned short) (bw1 >> 16)));
    const auto dot = [&](uint32_t x0, uint32_t x1) {
        const float w0 = __half2float(__ushort_as_half((unsigned short) (x0 & 0xffffu)));
        const float w1 = __half2float(__ushort_as_half((unsigned short) (x0 >> 16)));
        const float w2 = __half2float(__ushort_as_half((unsigned short) (x1 & 0xffffu)));
        const float w3 = __half2float(__ushort_as_half((unsigned short) (x1 >> 16)));
        return w0 * b0l + w1 * b0h + w2 * b1l + w3 * b1h;
    };
    float r0 = __half2float(__ushort_as_half((unsigned short) (d[0] & 0xffffu)));
    float r1 = __half2float(__ushort_as_half((unsigned short) (d[1] & 0xffffu)));
    const float p0 = dot(a[0], a[2]);
    const float p1 = dot(a[1], a[3]);
    const int base = lane & ~3;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        r0 += __shfl_sync(0xffffffffu, p0, base + t);
        r1 += __shfl_sync(0xffffffffu, p1, base + t);
    }
    const __half2 h0 = __floats2half2_rn(r0, r0);
    const __half2 h1 = __floats2half2_rn(r1, r1);
    d[0] = *reinterpret_cast<const uint32_t*>(&h0);
    d[1] = *reinterpret_cast<const uint32_t*>(&h1);
#else
    mma16816_f16(d, a, b0, b1);
#endif
}

// Fold one FP16 pair-accumulated 16x8 block into FP32 outer accumulators with identical rounding order in every
// decode kernel, so all T = 1..64 produce bit-identical rows.
__device__ __forceinline__ void fold_f16_block(float (&rh0)[4], float (&rh1)[4],
                                               const uint32_t (&dh0)[2], const uint32_t (&dh1)[2],
                                               float s0, float s1) {
    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[0]));
    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[1]));
    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[0]));
    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[1]));
    rh0[0] = fmaf(p0a.x, s0, rh0[0]);
    rh0[1] = fmaf(p0a.y, s1, rh0[1]);
    rh0[2] = fmaf(p0b.x, s0, rh0[2]);
    rh0[3] = fmaf(p0b.y, s1, rh0[3]);
    rh1[0] = fmaf(p1a.x, s0, rh1[0]);
    rh1[1] = fmaf(p1a.y, s1, rh1[1]);
    rh1[2] = fmaf(p1b.x, s0, rh1[2]);
    rh1[3] = fmaf(p1b.y, s1, rh1[3]);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* glob_ptr) {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async<16>((unsigned) __cvta_generic_to_shared(smem_ptr), glob_ptr);
#else
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async_commit();
#else
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async_wait<N_WAIT>();
#else
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Compile-time PAIR1 bit-window extractor for hot rates (n = 40, 48, 56, 64). Compact W16 windows (Sushi OPT1/OPT2,
// upstream PR #5185): N=48 reads 2 words instead of 4, N=64 uses its two shared words (w[2]/w[3] duplicate w[0]/w[1]),
// other kind-2 rates read 3 words.
template<int N>
struct StaticPairWin {
    static constexpr int W = N >> 1;
    static constexpr int kind = (pair_step_end(N, 7) - pair_step_end(N, 1) + 16 <= 32) ? 1 : 2;
    static constexpr bool kPair64 = (N == 64);
    static constexpr bool kPair48 = (N == 48);
    static constexpr bool kPair3 = kind == 2 && !kPair64 && !kPair48;
    static constexpr int NW = (kind == 1 || kPair64 || kPair48) ? 2 : 3;
    int idx[NW];
    int sh[2];
    bool same;
    __device__ __forceinline__ explicit StaticPairWin(int lane) {
        if constexpr (kPair64) {
            idx[0] = lane;
            idx[1] = (lane + 31) & 31;
            sh[0] = 16;
            sh[1] = 0;
            same = true;
        } else if constexpr (kPair48) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi1;
            idx[1] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        } else if constexpr (kind == 1) {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int e = e0 + pair_step_end(N, 7);
            const int hi = (e - 1) >> 5, m1 = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            sh[1] = 0;
            idx[0] = hi;
            idx[1] = m1;
            same = true;
        } else {
            const int e0 = pair_step_end(N, 8 * lane - 1);
            const int ea = e0 + pair_step_end(N, 3), eb = e0 + pair_step_end(N, 7);
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            same = hi1 == hi0;
        }
    }
    static __device__ __forceinline__ uint32_t ext16(uint32_t v, int o) {
        if (o == 0) return v & 0xffffu;
        if (o == 8) return __byte_perm(v, 0u, 0x4421);
        if (o == 16) return v >> 16;
        return (v >> o) & 0xffffu;
    }
    template<bool SCALE = true>
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t (&a)[4]) const {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        uint32_t st1, st3, st5, st7;
        if constexpr (kind == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            st1 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 1));
            st3 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 3));
            st5 = ext16(v, pair_step_end(N, 7) - pair_step_end(N, 5));
            st7 = v & 0xffffu;
        } else {
            uint32_t v0, v1;
            if constexpr (kPair48) {
                v0 = __funnelshift_r(same ? w[0] : w[1], w[1], sh[0]);
                v1 = __funnelshift_r(w[0], w[1], sh[1]);
            } else if constexpr (kPair64) {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                v1 = w[0];
            } else {
                v0 = __funnelshift_r(w[0], w[1], sh[0]);
                v1 = __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
            }
            st1 = ext16(v0, pair_step_end(N, 3) - pair_step_end(N, 1));
            st3 = v0 & 0xffffu;
            st5 = ext16(v1, pair_step_end(N, 7) - pair_step_end(N, 5));
            st7 = v1 & 0xffffu;
        }
        a[0] = pair_bits_rot3_t<SCALE>(st1, p.mult, p.mask0, m1);
        a[1] = pair_bits_rot3_t<SCALE>(st5, p.mult, p.mask0, m1);
        a[2] = pair_bits_rot3_t<SCALE>(st3, p.mult, p.mask0, m1);
        a[3] = pair_bits_rot3_t<SCALE>(st7, p.mult, p.mask0, m1);
    }
};

// Runtime PAIR1 bit-window extractor covering all 21 even rates: KIND = 1 for n <= 42, KIND = 2 for n >= 44.
template<int KIND>
struct DynPairWin {
    static constexpr int NW = KIND == 1 ? 2 : 4;
    int idx[NW];
    int sh[KIND];
    uint32_t d[KIND == 1 ? 3 : 2];
    __device__ __forceinline__ DynPairWin(int lane, int n) {
        const int W = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        if constexpr (KIND == 1) {
            const int e = e0 + e7;
            const int hi = (e - 1) >> 5;
            idx[0] = hi;
            idx[1] = hi == 0 ? W - 1 : hi - 1;
            sh[0] = ((hi + 1) << 5) - e;
            d[0] = (uint32_t) (e7 - e1);
            d[1] = (uint32_t) (e7 - e3);
            d[2] = (uint32_t) (e7 - e5);
        } else {
            const int ea = e0 + e3, eb = e0 + e7;
            const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
            idx[0] = hi0;
            idx[1] = hi0 == 0 ? W - 1 : hi0 - 1;
            idx[2] = hi1;
            idx[3] = hi1 == 0 ? W - 1 : hi1 - 1;
            sh[0] = ((hi0 + 1) << 5) - ea;
            sh[1] = ((hi1 + 1) << 5) - eb;
            d[0] = (uint32_t) (e3 - e1);
            d[1] = (uint32_t) (e7 - e5);
        }
    }
    template<bool SCALE = true>
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        if constexpr (KIND == 1) {
            const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
            a[0] = pair_bits_rot3_t<SCALE>((v >> d[0]) & 0xffffu, mult, mask0, mask1);
            a[1] = pair_bits_rot3_t<SCALE>((v >> d[2]) & 0xffffu, mult, mask0, mask1);
            a[2] = pair_bits_rot3_t<SCALE>((v >> d[1]) & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3_t<SCALE>(v & 0xffffu, mult, mask0, mask1);
        } else {
            const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
            const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
            a[0] = pair_bits_rot3_t<SCALE>((v0 >> d[0]) & 0xffffu, mult, mask0, mask1);
            a[1] = pair_bits_rot3_t<SCALE>((v1 >> d[1]) & 0xffffu, mult, mask0, mask1);
            a[2] = pair_bits_rot3_t<SCALE>(v0 & 0xffffu, mult, mask0, mask1);
            a[3] = pair_bits_rot3_t<SCALE>(v1 & 0xffffu, mult, mask0, mask1);
        }
    }
};

// Normalized 128-point Sylvester-Hadamard transform over a 128-thread block (matches exl3_common.cuh bit-for-bit).
__device__ __forceinline__ float fwht128(float v, float* sm, int i) {
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (i & len) ? o - v : v + o;
    }
#pragma unroll
    for (int len = 32; len < kHad; len <<= 1) {
        sm[i] = v;
        __syncthreads();
        const float o = sm[i ^ len];
        v = (i & len) ? o - v : v + o;
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

// Position of input i (0..127) inside a 128-value block stored in mma B-fragment order per 16-input tile.
__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15, t = (r & 7) >> 1, j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; decode path), stored in coalesced tile-major
// layout hi[((m * (n/16) + kt) * T + t) * 16 + frag_pos16] and inv[(m * (n/128) + blk) * T + t] so every warp's
// 8-token LDG.E.64 reads 2 contiguous 128-byte cache lines instead of 8 scattered rows.
__device__ __forceinline__ void split128_hi(float v, float* smax, __half* hi, float* inv,
                                            int m, int t, int T, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float mx = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) smax[warp] = mx;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const size_t kt = (size_t) blk * 8u + (size_t) (tx >> 4);
    const size_t p = (((size_t) m * (size_t) (n >> 4) + kt) * (size_t) T + (size_t) t) * 16u +
                     (size_t) frag_pos((int) (tx & 15u));
    hi[p] = __float2half_rn(v * s);
    if (tx == 0) {
        inv[((size_t) m * (size_t) (n / kHad) + (size_t) blk) * (size_t) T + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

// Power-of-two per-128-block scaling into single FP16 (11-bit mantissa; prompt path), stored in mma B-fragment order.
// Writes `inv` in coalesced K-block-major layout inv[(mat * nb + blk) * M + t] so every CTA's 128-token block reads
// 4 contiguous cache lines per K-block instead of 128 strided lines.
__device__ __forceinline__ void split128_hi_t(float v, float* smax, __half* hi, float* inv,
                                              int mat, int t, int M, int n, int blk, unsigned tx) {
    const int warp = tx >> 5, lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    // Scale amax to <= 2^6 = 64 so a 128-element partial dot product with PAIR1 weights (|w| <= 4) is bounded by
    // 32768 < 65504 (overflow-proof for FP16-accumulate MMA) while retaining 20 binary orders of normal FP16 range.
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const __half h = __float2half_rn(v * s);
    const size_t row = (size_t) mat * (size_t) M + (size_t) t;
    const size_t p = row * (size_t) n + (size_t) blk * kHad + frag_pos((int) tx);
    hi[p] = h;
    if (tx == 0) {
        const size_t nb = (size_t) (n / kHad);
        inv[((size_t) mat * nb + (size_t) blk) * (size_t) M + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    }
}

__device__ __forceinline__ float load_act(const void* x, bool x_bf16, size_t idx) {
    if (x_bf16) return __bfloat162float(__ushort_as_bfloat16(static_cast<const uint16_t*>(x)[idx]));
    return static_cast<const float*>(x)[idx];
}

}  // namespace basalt::models::museglimmer::stq_detail
