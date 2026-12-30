// src/models/museglimmer/kernels/stq_dense.cu - dense STQ-Trellis (PAIR1) decode kernels for Muse Glimmer:
// scratch carving, input/output/SwiGLU stages, unified T = 1..8 band-pair kernel, and public API.
// Weight-stationary T = 9..64 kernels live in stq_dense_ws.cu so every TU stays compact and compiles quickly.
// All T in 1..64 execute the exact same per-warp K-block partition (NWARP = 4), the exact same mma.m16n8k16
// accumulation order, and the exact same warp reduction order, guaranteeing bit-identical rows across T and position.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_card.hpp"
#include "basalt/kernels/weight_load.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void carve_decode(Carve& c, StqDecodeScratch& s, int rows, int64_t max_k, int64_t max_out) {
    s.max_rows = rows;
    s.max_k = max_k;
    s.max_out = max_out;
    s.act_hi = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_inv = c.take<float>((size_t) rows * (size_t) (max_k / kHad));
    s.act_gscale = c.take<float>(2u * (size_t) rows);
    s.inner_u = c.take<float>(8u * (size_t) rows * (size_t) max_out);
}

void carve_prompt(Carve& c, StqPromptScratch& s, int rows, int64_t max_e, int64_t max_f) {
    s.max_rows = rows;
    s.max_e = max_e;
    s.max_f = max_f;
    const auto al256 = [](size_t n) { return (n + 255u) & ~(size_t) 255u; };
    const size_t hi_in_bytes = 2u * (size_t) rows * (size_t) max_e * sizeof(uint16_t);
    const size_t hi_down_off = al256(hi_in_bytes);
    const size_t hi_down_bytes = (size_t) rows * (size_t) max_f * sizeof(uint16_t);
    const size_t fp16_pool = hi_down_off + hi_down_bytes;
    // Ensure standalone scratch (unit tests with small rows) also fits MXFP8 activations + >= 128-row weight strip.
    const size_t min_mx_attn = al256((size_t) rows * (size_t) max_e) + al256((size_t) rows * (size_t) (max_e >> 5)) +
                               al256(128u * (size_t) max_e) + al256(128u * (size_t) (max_e >> 5)) + 1024u;
    const size_t min_strip_k = std::max(2u * (size_t) max_e, (size_t) max_f);
    const size_t min_mx_mlp = al256(2u * (size_t) rows * (size_t) max_e) + al256(2u * (size_t) rows * (size_t) (max_e >> 5)) +
                              al256((size_t) rows * (size_t) max_f) + al256((size_t) rows * (size_t) (max_f >> 5)) +
                              al256(128u * min_strip_k) + al256(128u * (min_strip_k >> 5)) + 1024u;
    const size_t pool_bytes = std::max({fp16_pool, min_mx_attn, min_mx_mlp});
    uint8_t* pool = c.take<uint8_t>(pool_bytes);
    s.hi_in = pool ? reinterpret_cast<uint16_t*>(pool) : nullptr;
    s.hi_down = pool ? reinterpret_cast<uint16_t*>(pool + hi_down_off) : nullptr;
    s.attn_pool_bytes = pool_bytes;
    s.mlp_pool_bytes = pool_bytes;
    s.inv_in = c.take<float>(2u * (size_t) rows * (size_t) (max_e / kHad));
    s.inv_down = c.take<float>((size_t) rows * (size_t) (max_f / kHad));
    s.u_gu = c.take<float>(2u * (size_t) rows * (size_t) StqPromptScratch::kStripRows);
}

// Compile-time vs runtime PAIR1 decoder policies so one stage body serves static (hot rates) and dynamic rates; the
// dynamic policy resolves the rate and decode parameters per matrix (m = 0: w0, m = 1: w1) of a dual launch.
template<int N>
struct StaticDecodePolicy {
    using LW = StaticPairWin<N>;
    static constexpr bool kStatic = true;
    static constexpr int kN = N;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs&, int) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
    static __device__ __forceinline__ void frag_raw(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                    uint32_t (&af)[4]) {
        lw.template frag<false>(w, af);
    }
};

template<int KIND>
struct DynDecodePolicy {
    using LW = DynPairWin<KIND>;
    static constexpr bool kStatic = false;
    static constexpr int kN = 0;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DenseRowsArgs& a, int m) { return m == 0 ? a.n : a.n1; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, af);
    }
    static __device__ __forceinline__ void frag_raw(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                    uint32_t (&af)[4]) {
        lw.template frag<false>(w, pp.mult, pp.mask0, pp.mask1, af);
    }
};

// ---- Stage 1: input Hadamard-128 + per-128-block FP16 scaling (single matrix or dual gate+up) ------------------------

__device__ __forceinline__ void dense_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                               __half* hi, float* inv, int K, int T) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int nb = K / kHad;
    const int m = (int) bx / nb, b = (int) bx % nb;
    const int t = (int) by, i = b * kHad + (int) tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, (int) tx);
    split128_hi(v, smax, hi, inv, m, t, T, K, b, tx);
}

__global__ void __launch_bounds__(kHad) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                            const uint16_t* suh1, __half* hi, float* inv,
                                                            int K, int T) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, x_bf16, suh0, suh1, hi, inv, K, T);
}

// (Lapilli, V100) Per-token global-scale activation path for the T<=16 WMMA decode kernel: pass 1 writes each
// 128-block's amax into act_inv (the old per-block layout), pass 2 reduces them, picks one power-of-two scale per
// (matrix, token) and writes `hi` (tile-major frag_pos layout) plus act_gscale. The global scale lets the WMMA kernel
// accumulate the whole K in one FP32 WMMA fragment (no outer FP32 arrays, no per-block fold), raising occupancy.
__global__ void __launch_bounds__(kHad) stq_dense_in_amax_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                               const uint16_t* suh1, float* raw, float* amax, int K, int T) {
    __shared__ float sm[kHad];
    __shared__ float red[4];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int nb = K / kHad, m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb, t = (int) blockIdx.y;
    const int tx = (int) threadIdx.x, i = b * kHad + tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, tx);
    raw[((size_t) m * (size_t) T + (size_t) t) * (size_t) K + (size_t) i] = v;
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((tx & 31) == 0) red[tx >> 5] = a;
    __syncthreads();
    if (tx == 0) {
        const float am = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        amax[((size_t) m * (size_t) nb + (size_t) b) * (size_t) T + (size_t) t] = am;
    }
}

__global__ void __launch_bounds__(kHad) stq_dense_in_global_kernel(const float* raw, const float* amax, __half* hi,
                                                                  float* gscale, int K, int T, int natural) {
    __shared__ float red[4];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int nb = K / kHad, m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb, t = (int) blockIdx.y;
    const int tx = (int) threadIdx.x, i = b * kHad + tx;
    float am = 0.f;
    for (int bb = tx; bb < nb; bb += kHad)
        am = fmaxf(am, amax[((size_t) m * (size_t) nb + (size_t) bb) * (size_t) T + (size_t) t]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if ((tx & 31) == 0) red[tx >> 5] = am;
    __syncthreads();
    const float amaxG = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const bool live = amaxG >= 0x1p-100f;
    const int ex = live ? (int) (((__float_as_uint(amaxG) >> 23) & 0xffu)) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 14 - ex) << 23) : 0.f;
    if (tx == 0 && b == 0)
        gscale[(size_t) m * (size_t) T + (size_t) t] =
            live ? __uint_as_float((uint32_t) (127 + ex - 14) << 23) : 0.f;
    const float v = raw[((size_t) m * (size_t) T + (size_t) t) * (size_t) K + (size_t) i];
    const size_t kt = (size_t) b * 8u + (size_t) (tx >> 4);
    const size_t p = (((size_t) m * (size_t) (K / 16) + kt) * (size_t) T + (size_t) t) * 16u +
                     (size_t) (natural ? (tx & 15) : frag_pos(tx & 15));
    hi[p] = __float2half_rn(v * s);
}

// ---- Stage 2a: unified T = 1..8 band-pair (32 outputs/block, 2-stage cp.async.cg, 1 mma/band/tile, all-reg accum) ----

template<class Policy>
__device__ __forceinline__ void t8_stage(const DenseRowsArgs& a, unsigned bx, int warp, int lane,
                                         float (*part)[kDecodeWarps][8][16], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int pbands = a.rows / 32, m = (int) bx / pbands, pb = (int) bx % pbands;
    const int n = Policy::rate_n(a, m);
    const int W = n >> 1;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = warp * nb / kDecodeWarps, b1 = (warp + 1) * nb / kDecodeWarps;
    const uint32_t* pair_tiles = (m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) n;

    auto issue_half = [&](int stage, int hidx) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) cp_async_cg_16(dst4 + lane, src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) cp_async_cg_16(dst4 + lane + 32, src4 + lane + 32);
        }
        cp_async_commit();
    };
    if (b0 < b1) issue_half(0, 2 * b0);
    bk::pdl_wait();

    const int gid = lane >> 2, tig = lane & 3;
    const int eb = gid, ec0 = 2 * tig, ec1 = ec0 + 1;
    const int t_act = min(eb, a.T - 1), c0 = min(ec0, a.T - 1), c1 = min(ec1, a.T - 1);
    const int kt_stride = a.T * 4;
    const uint2* __restrict__ xh =
        (const uint2*) a.hi + ((size_t) m * (size_t) kt_n * (size_t) a.T + (size_t) t_act) * 4u + tig;
    const float* __restrict__ inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;

    float rh0[4] = {0.f, 0.f, 0.f, 0.f};
    float rh1[4] = {0.f, 0.f, 0.f, 0.f};

    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            uint32_t dh0[2] = {0u, 0u};
            uint32_t dh1[2] = {0u, 0u};
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(stage ^ 1, 2 * b + half + 1);
                const uint2* xh_h = xh + (size_t) (8 * b + 4 * half) * (size_t) kt_stride;
                uint2 h[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) h[i] = __ldg(xh_h + i * kt_stride);
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncwarp();
                const uint32_t* cur = wsmem[warp][stage];
                const bool t1 = a.T == 1;
                auto body = [&](int i, uint2 hv) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1p = t0 + W;
                    uint32_t w0[LW::NW], af[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    if (t1) mma16816_f16_t1(dh0, af, hv.x, hv.y);
                    else mma16816_f16(dh0, af, hv.x, hv.y);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1p[lw.idx[j]];
                    Policy::frag(lw, w0, pp, af);
                    if (t1) mma16816_f16_t1(dh1, af, hv.x, hv.y);
                    else mma16816_f16(dh1, af, hv.x, hv.y);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) body(i, h[i]);
                __syncwarp();
                stage ^= 1;
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
            fold_f16_block(rh0, rh1, dh0, dh1, __ldg(inv_b + c0), __ldg(inv_b + c1));
        }
    }
    // Signal dependents only after the K-loop: launching them earlier parks their blocks on SM slots while they wait.
    bk::pdl_launch_dependents();
    if (ec0 < a.T) {
        part[0][warp][ec0][gid] = rh0[0];
        part[0][warp][ec0][gid + 8] = rh0[2];
        part[1][warp][ec0][gid] = rh1[0];
        part[1][warp][ec0][gid + 8] = rh1[2];
    }
    if (ec1 < a.T) {
        part[0][warp][ec1][gid] = rh0[1];
        part[0][warp][ec1][gid + 8] = rh0[3];
        part[1][warp][ec1][gid] = rh1[1];
        part[1][warp][ec1][gid + 8] = rh1[3];
    }
    __syncthreads();
    float* om = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<class Policy>
__global__ void __launch_bounds__(32 * kDecodeWarps, 6) stq_dense_t8_kernel(DenseRowsArgs a) {
    __shared__ float part[2][kDecodeWarps][8][16];        // 4 KiB
    alignas(16) __shared__ uint32_t wsmem[kDecodeWarps][2][256];   // 8 KiB
    t8_stage<Policy>(a, blockIdx.x, threadIdx.x >> 5, threadIdx.x & 31, part, wsmem);
}

// ---- (Lapilli, V100) Volta tensor-core path for T = 1..16: nvcuda::wmma 16x16x16 fp16 in, fp32 accumulate --------
// Same 32-row band / 4-warp K partition / 128-K block scaling as t8_stage, but the products run on the V100's HMMA.
// A: trellis fragment -> one full 16-value row per lane (Volta WMMA matrix_a layout); B: activations -> Kx16 tokens;
// output: WMMA accumulator layout -> per-warp partials in shared memory -> fixed order sum -> a.out.

__device__ __forceinline__ int wmma_a_row(int lane) {
    return 4 * ((lane >> 4) & 1) + 8 * ((lane >> 2) & 1) + (lane & 3);
}
__device__ __forceinline__ int wmma_c_row(int lane, int e) {
    return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + (e & 2);
}
__device__ __forceinline__ int wmma_c_col(int lane, int e) {
    return 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1);
}

__device__ __forceinline__ void wmma_store_af(__half* sm, int ld, int g, int t, const uint32_t (&af)[4]) {
    // frag_pos(2t) and frag_pos(8+2t) are adjacent uint32 columns 2t and 2t+1 of the permuted row.
    reinterpret_cast<uint2*>(sm + (size_t) g * (size_t) ld)[t] = make_uint2(af[0], af[2]);
    reinterpret_cast<uint2*>(sm + (size_t) (g + 8) * (size_t) ld)[t] = make_uint2(af[1], af[3]);
}

template<class Policy, bool kGlobal>
__global__ void __launch_bounds__(32 * kDecodeWarps, kGlobal ? 4 : 5) stq_dense_wmma_kernel(DenseRowsArgs a) {
    using namespace nvcuda;
    // wsmem is dead once the K loop ends; part is written only after it, so both share the same 8 KiB.
    constexpr int kAsLd = 16;
    __shared__ uint32_t sbuf[2 * kDecodeWarps * 256];
    float (*part)[kDecodeWarps][16][16] = reinterpret_cast<float (*)[kDecodeWarps][16][16]>(sbuf);
    alignas(32) __shared__ __half asmem[kDecodeWarps][2][16][kAsLd]; // WMMA A fragments after decode
    uint32_t (*wsmem)[2][256] = reinterpret_cast<uint32_t (*)[2][256]>(sbuf);
    using LW = typename Policy::LW;
    const int lane = (int) (threadIdx.x & 31u), warp = (int) (threadIdx.x >> 5);
    const int ksplit = a.ksplit > 0 ? a.ksplit : 1;
    const int pbands = a.rows / 32, per_mat = pbands * ksplit;
    const int m = (int) blockIdx.x / per_mat, rem = (int) blockIdx.x % per_mat;
    const int pb = rem / ksplit, sp = rem % ksplit;
    const int n = Policy::rate_n(a, m), W = n >> 1;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int gw = warp + sp * kDecodeWarps, ngw = kDecodeWarps * ksplit;
    const int b0 = gw * nb / ngw, b1 = (gw + 1) * nb / ngw;
    const uint32_t* pair_tiles = a.w0 + (size_t) pb * (size_t) kt_n * (size_t) n;
    const LW lw = Policy::make(lane, n);
    const PairParams pp{(m == 0) ? a.mult : a.mult1, (m == 0) ? a.mask0 : a.mask0_1, (m == 0) ? a.mask1 : a.mask1_1};
    const __half* hi = reinterpret_cast<const __half*>(a.hi);
    const float* inv_m = kGlobal ? a.inv + (size_t) m * (size_t) a.T : a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    auto load_half = [&](int hidx, uint4& r0, uint4& r1) {
        const uint4* src4 = (const uint4*) (pair_tiles + (size_t) (4 * hidx) * (size_t) n);
        if (lane < n) r0 = basalt::volta::ldg_weight(src4 + lane);
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) r1 = basalt::volta::ldg_weight(src4 + lane + 32);
        }
    };
    auto store_half = [&](int stage, const uint4& r0, const uint4& r1) {
        uint4* dst4 = (uint4*) wsmem[warp][stage];
        if (lane < n) dst4[lane] = r0;
        if constexpr (!Policy::kStatic || Policy::kN > 32) {
            if (lane + 32 < n) dst4[lane + 32] = r1;
        }
    };
    uint4 nxt0{}, nxt1{};
    if (b0 < b1) {
        load_half(2 * b0, nxt0, nxt1);
        store_half(0, nxt0, nxt1);
        __syncwarp();
    }
    bk::pdl_wait();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    if constexpr (kGlobal) {
        wmma::fill_fragment(acc0, 0.0f);
        wmma::fill_fragment(acc1, 0.0f);
    }
    float outer0[8] = {}, outer1[8] = {};
    if (b0 < b1) {
        int stage = 0;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            if constexpr (!kGlobal) {
                wmma::fill_fragment(acc0, 0.0f);
                wmma::fill_fragment(acc1, 0.0f);
            }
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) load_half(2 * b + half + 1, nxt0, nxt1);
                const uint32_t* cur = wsmem[warp][stage];
                const int kb0 = 8 * b + 4 * half;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_cur, fb_next;
                wmma::load_matrix_sync(fb_cur, hi + ((size_t) m * (size_t) kt_n + (size_t) kb0) * (size_t) a.T * 16u, 16);
                auto decode_i = [&](int i, uint32_t (&x0)[4], uint32_t (&x1)[4]) {
                    const uint32_t* t0 = cur + i * n;
                    const uint32_t* t1p = t0 + W;
                    uint32_t w0[LW::NW];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag_raw(lw, w0, pp, x0);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1p[lw.idx[j]];
                    Policy::frag_raw(lw, w0, pp, x1);
                };
                auto store_frag = [&](const uint32_t (&x0)[4], const uint32_t (&x1)[4]) {
                    wmma_store_af(&asmem[warp][0][0][0], kAsLd, lane >> 2, lane & 3, x0);
                    wmma_store_af(&asmem[warp][1][0][0], kAsLd, lane >> 2, lane & 3, x1);
                };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (i < 3)
                        wmma::load_matrix_sync(fb_next,
                                               hi + ((size_t) m * (size_t) kt_n + (size_t) (kb0 + i + 1)) * (size_t) a.T * 16u, 16);
                    uint32_t af0[4], af1[4];
                    decode_i(i, af0, af1);
                    store_frag(af0, af1);
                    __syncwarp();
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                    wmma::load_matrix_sync(fa0, &asmem[warp][0][0][0], kAsLd);
                    wmma::load_matrix_sync(fa1, &asmem[warp][1][0][0], kAsLd);
                    wmma::mma_sync(acc0, fa0, fb_cur, acc0);
                    wmma::mma_sync(acc1, fa1, fb_cur, acc1);
                    if (i < 3) fb_cur = fb_next;
                }
                __syncwarp();
                if (has_next) {
                    store_half(stage ^ 1, nxt0, nxt1);
                    __syncwarp();
                }
                stage ^= 1;
            }
            if constexpr (!kGlobal) {
                const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok = wmma_c_col(lane, e);
                    const float sc = tok < a.T ? __ldg(inv_b + tok) : 0.0f;
                    outer0[e] = fmaf(acc0.x[e], sc, outer0[e]);
                    outer1[e] = fmaf(acc1.x[e], sc, outer1[e]);
                }
            }
        }
    }
    bk::pdl_launch_dependents();
    __syncthreads();   // all warps must finish reading wsmem before part reuses the same storage
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int row = wmma_c_row(lane, e), tok = wmma_c_col(lane, e);
        if (tok < 16) {
            if constexpr (kGlobal) {
                const float sc = tok < a.T ? __ldg(inv_m + tok) : 0.0f;
                part[0][warp][tok][row] = acc0.x[e] * sc;
                part[1][warp][tok][row] = acc1.x[e] * sc;
            } else {
                part[0][warp][tok][row] = outer0[e];
                part[1][warp][tok][row] = outer1[e];
            }
        }
    }
    __syncthreads();
    float* om = sp == 0 ? a.out + (size_t) m * (size_t) a.T * (size_t) a.rows
                        : sp == 1 ? a.out1
                        : sp == 2 ? a.out2
                                  : a.out3;
    for (int idx = (int) threadIdx.x; idx < 32 * a.T; idx += 32 * kDecodeWarps) {
        const int c = idx >> 5, o = idx & 31, s2 = o >> 4, o16 = o & 15;
        float v = part[s2][0][c][o16];
#pragma unroll
        for (int w = 1; w < kDecodeWarps; ++w) v += part[s2][w][c][o16];
        om[(size_t) c * (size_t) a.rows + 32 * pb + o] = v * 4096.0f;
    }
}

// ---- Stage 3: output Hadamard-128 * svh (Store, SwiGLU, or fused SwiGLU + down input Hadamard/scale) -----------------

__device__ __forceinline__ void dense_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                const float* u, const float* part1, const float* part2,
                                                const float* part3, const uint16_t* svh, float* y, int rows, int64_t ld_y) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const size_t idx = (size_t) t * (size_t) rows + (size_t) i;
    float v = u[idx];
    if (part1) v += part1[idx];
    if (part2) v += part2[idx];
    if (part3) v += part3[idx];
    v = fwht128(v, sm, (int) tx);
    y[(size_t) t * (size_t) ld_y + (size_t) i] = v * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_dense_out_kernel(const float* u, const float* part1, const float* part2,
                                                             const float* part3, const uint16_t* svh, float* y,
                                                             int rows, int64_t ld_y) {
    __shared__ float sm[kHad];
    dense_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, u, part1, part2, part3, svh, y, rows, ld_y);
}

__device__ __forceinline__ void dense_swiglu_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                                   const float* ug, const float* ug1, const float* ug2, const float* ug3,
                                                   const float* uu, const float* uu1, const float* uu2, const float* uu3,
                                                   const uint16_t* svh_g, const uint16_t* svh_u, uint16_t* act_h,
                                                   float* y_f32, const uint16_t* down_suh, __half* down_hi,
                                                   float* down_inv, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const size_t idx = (size_t) t * (size_t) rows + (size_t) i;
    float g0 = ug[idx], u0 = uu[idx];
    if (ug1) g0 += ug1[idx];
    if (ug2) g0 += ug2[idx];
    if (ug3) g0 += ug3[idx];
    if (uu1) u0 += uu1[idx];
    if (uu2) u0 += uu2[idx];
    if (uu3) u0 += uu3[idx];
    const float gv = fwht128(g0, sm, (int) tx) * __half2float(__ushort_as_half(svh_g[i]));
    const float uv = fwht128(u0, sm, (int) tx) * __half2float(__ushort_as_half(svh_u[i]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (act_h) act_h[(size_t) t * (size_t) rows + (size_t) i] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (y_f32) y_f32[(size_t) t * (size_t) rows + (size_t) i] = h;
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[i])), sm, (int) tx);
        split128_hi(dv, smax, down_hi, down_inv, 0, t, (int) gridDim.y, rows, (int) bx, tx);
    }
}

__global__ void __launch_bounds__(kHad) stq_dense_swiglu_kernel(const float* ug, const float* ug1, const float* ug2,
                                                                const float* ug3, const float* uu, const float* uu1,
                                                                const float* uu2, const float* uu3, const uint16_t* svh_g,
                                                                const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                                const uint16_t* down_suh, __half* down_hi,
                                                                float* down_inv, int rows) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_swiglu_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, ug, ug1, ug2, ug3, uu, uu1, uu2, uu3, svh_g, svh_u,
                       act_h, y_f32, down_suh, down_hi, down_inv, rows);
}

// (Lapilli, V100) Fast-affine MLP: fuse SwiGLU with the down projection's input Hadamard and per-128-block amax.
// Replaces the separate SwiGLU kernel (FP32 h write) + stq_dense_in_amax_kernel (FP32 h read), keeping the exact
// FP32 SwiGLU value and the same block reduction order so the following stq_dense_in_global_kernel sees identical
// raw values and amax bits.
__global__ void __launch_bounds__(kHad) stq_dense_swiglu_down_amax_kernel(
    const float* ug, const float* ug1, const float* ug2, const float* ug3, const float* uu, const float* uu1,
    const float* uu2, const float* uu3, const uint16_t* svh_g, const uint16_t* svh_u, const uint16_t* down_suh,
    float* down_raw, float* down_amax, int rows) {
    __shared__ float sm[kHad];
    __shared__ float red[4];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = (int) blockIdx.y, b = (int) blockIdx.x, tx = (int) threadIdx.x;
    const int i = b * kHad + tx;
    const size_t idx = (size_t) t * (size_t) rows + (size_t) i;
    float g0 = ug[idx], u0 = uu[idx];
    if (ug1) g0 += ug1[idx];
    if (ug2) g0 += ug2[idx];
    if (ug3) g0 += ug3[idx];
    if (uu1) u0 += uu1[idx];
    if (uu2) u0 += uu2[idx];
    if (uu3) u0 += uu3[idx];
    const float gv = fwht128(g0, sm, tx) * __half2float(__ushort_as_half(svh_g[i]));
    const float uv = fwht128(u0, sm, tx) * __half2float(__ushort_as_half(svh_u[i]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[i])), sm, tx);
    down_raw[idx] = dv;
    float a = fabsf(dv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    if ((tx & 31) == 0) red[tx >> 5] = a;
    __syncthreads();
    if (tx == 0) {
        const float am = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
        down_amax[(size_t) b * (size_t) gridDim.y + (size_t) t] = am;
    }
}

template<class Kernel>
void launch_t8_grid(Kernel kernel, dim3 grd, dim3 blk, cudaStream_t st, const DenseRowsArgs& a) {
    // Sub-wave grids (< 1 full wave = sm_count * 6 blk/SM, e.g. ffn_down/attn_o = 208, attn_qgkv = 272 on 70 SMs)
    // suffer severe CTA load imbalance under PDL when scheduled onto SMs still draining the preceding kernel
    // (+50 us/layer on ffn_down). Plain launches distribute sub-wave CTAs evenly across all SMs while preserving
    // post-K-loop pdl_launch_dependents() for the following stage.
    const unsigned wave = (unsigned) current_device_sm_count() * 6u;
    if (grd.x < wave) {
        (void) bk::pdl_consume_plain();
        kernel<<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(kernel, grd, blk, 0, st, a);
    }
}

// (Lapilli, V100) WMMA path dispatch for one matrix, T <= 16. Same policy buckets as the emulated path.
template<class Policy, bool kGlobal>
void launch_wmma_kernel(const DenseRowsArgs& a, cudaStream_t st) {
    const int ksplit = a.ksplit > 0 ? a.ksplit : 1;
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32) * ksplit)), blk(32 * kDecodeWarps);
    const unsigned wave = (unsigned) current_device_sm_count() * 6u;
    if (grd.x < wave) {
        (void) bk::pdl_consume_plain();
        stq_dense_wmma_kernel<Policy, kGlobal><<<grd, blk, 0, st>>>(a);
    } else {
        bk::launch_pdl(stq_dense_wmma_kernel<Policy, kGlobal>, grd, blk, 0, st, a);
    }
}

template<bool kGlobal>
void launch_rows_wmma_one(const DenseRowsArgs& a, cudaStream_t st) {
    switch (a.n) {
        case 40: launch_wmma_kernel<StaticDecodePolicy<40>, kGlobal>(a, st); break;
        case 42: launch_wmma_kernel<StaticDecodePolicy<42>, kGlobal>(a, st); break;
        case 44: launch_wmma_kernel<StaticDecodePolicy<44>, kGlobal>(a, st); break;
        case 46: launch_wmma_kernel<StaticDecodePolicy<46>, kGlobal>(a, st); break;
        case 48: launch_wmma_kernel<StaticDecodePolicy<48>, kGlobal>(a, st); break;
        case 50: launch_wmma_kernel<StaticDecodePolicy<50>, kGlobal>(a, st); break;
        case 52: launch_wmma_kernel<StaticDecodePolicy<52>, kGlobal>(a, st); break;
        case 54: launch_wmma_kernel<StaticDecodePolicy<54>, kGlobal>(a, st); break;
        case 56: launch_wmma_kernel<StaticDecodePolicy<56>, kGlobal>(a, st); break;
        case 58: launch_wmma_kernel<StaticDecodePolicy<58>, kGlobal>(a, st); break;
        case 60: launch_wmma_kernel<StaticDecodePolicy<60>, kGlobal>(a, st); break;
        case 62: launch_wmma_kernel<StaticDecodePolicy<62>, kGlobal>(a, st); break;
        case 64: launch_wmma_kernel<StaticDecodePolicy<64>, kGlobal>(a, st); break;
        default:
            if (a.n <= 42) launch_wmma_kernel<DynDecodePolicy<1>, kGlobal>(a, st);
            else launch_wmma_kernel<DynDecodePolicy<2>, kGlobal>(a, st);
            break;
    }
}
void launch_rows_wmma_one(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.global_scale) launch_rows_wmma_one<true>(a, st);
    else launch_rows_wmma_one<false>(a, st);
}
void launch_rows_wmma(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.n_mat == 2) {
        DenseRowsArgs a0 = a;
        a0.n_mat = 1;
        a0.w1 = nullptr;
        launch_rows_wmma_one(a0, st);
        DenseRowsArgs a1 = a;
        a1.w0 = a.w1;
        a1.n = a.n1;
        a1.mult = a.mult1;
        a1.mask0 = a.mask0_1;
        a1.mask1 = a.mask1_1;
        a1.n_mat = 1;
        a1.w1 = nullptr;
        a1.out = a.out + (size_t) a.T * (size_t) a.rows;
        a1.hi = a.hi + (size_t) a.T * (size_t) a.K;            // halves per matrix: K*T
        a1.inv = a.global_scale ? a.inv + (size_t) a.T : a.inv + (size_t) a.T * (size_t) (a.K / kHad);
        launch_rows_wmma_one(a1, st);
    } else {
        launch_rows_wmma_one(a, st);
    }
}

void launch_rows(const DenseRowsArgs& a, cudaStream_t st) {
    if (basalt::volta::card() && a.T <= 16) {
        launch_rows_wmma(a, st);
        check_cuda("stq_dense_rows_wmma");
        return;
    }
    if (a.T >= 9) {
        launch_dense_ws(a, st);
        check_cuda("stq_dense_ws");
        return;
    }
    const dim3 grd((unsigned) (a.n_mat * (a.rows / 32)));
    const dim3 blk(32 * kDecodeWarps);
    if (a.n_mat == 2 && a.n != a.n1) {
        // Mixed-rate dual: stq_dense_swiglu / stq_dense_mlp keep both rates within one Dyn bucket.
        if (a.n <= 42 && a.n1 <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
        else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
    } else {
        // Static rates: the hot 40..64 (the -v2 packs' 46..62 among them); every other rate runs dynamic.
        switch (a.n) {
            case 40: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<40>>, grd, blk, st, a); break;
            case 46: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<46>>, grd, blk, st, a); break;
            case 48: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<48>>, grd, blk, st, a); break;
            case 50: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<50>>, grd, blk, st, a); break;
            case 52: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<52>>, grd, blk, st, a); break;
            case 54: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<54>>, grd, blk, st, a); break;
            case 56: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<56>>, grd, blk, st, a); break;
            case 58: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<58>>, grd, blk, st, a); break;
            case 60: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<60>>, grd, blk, st, a); break;
            case 62: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<62>>, grd, blk, st, a); break;
            case 64: launch_t8_grid(stq_dense_t8_kernel<StaticDecodePolicy<64>>, grd, blk, st, a); break;
            default:
                if (a.n <= 42) launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<1>>, grd, blk, st, a);
                else launch_t8_grid(stq_dense_t8_kernel<DynDecodePolicy<2>>, grd, blk, st, a);
                break;
        }
    }
    check_cuda("stq_dense_rows");
}

void validate_mat(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_dense: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_dense: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_dense: invalid PAIR1 rate_n");
    if (T < 1 || T > 64 || T > sc.max_rows) throw std::invalid_argument("stq_dense: T outside 1..max_rows");
    if (m.K > sc.max_k || m.rows > sc.max_out) throw std::invalid_argument("stq_dense: scratch too small");
}

DenseRowsArgs make_rows_args(const StqDenseMat& m0, const StqDenseMat* m1, int T, const StqDecodeScratch&,
                             float* out_u, const __half* hi, const float* inv, bool global_scale = false) {
    const PairRow pr = pair_row(m0.rate_n);
    const PairRow pr1 = pair_row(m1 ? m1->rate_n : m0.rate_n);
    DenseRowsArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out_u;
    a.K = (int) m0.K;
    a.rows = (int) m0.rows;
    a.T = T;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    a.n1 = m1 ? m1->rate_n : m0.rate_n;
    a.mult1 = pr1.mult;
    a.mask0_1 = pr1.mask0;
    a.mask1_1 = pair_mask1_rot3(pr1);
    a.global_scale = global_scale;
    return a;
}

// Two-kernel per-token global-scale activation prep (pass 1 amax into act_inv old-layout slots, pass 2 reduce + write hi
// and act_gscale). `mats` is 1 or 2 (dual gate/up share x).
void launch_in_global(const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1, int mats, int K, int T,
                      const StqDecodeScratch& sc, cudaStream_t st, bool natural = false) {
    const int nb = K / kHad;
    float* raw = sc.inner_u;   // temporary [mats][T][K] FP32; for down it is overwritten in place from the FP32 SwiGLU rows
    bk::launch_pdl(stq_dense_in_amax_kernel, dim3((unsigned) (mats * nb), (unsigned) T), dim3(kHad), 0, st, x, x_bf16,
                   suh0, suh1, raw, sc.act_inv, K, T);
    check_cuda("stq_dense_in_amax");
    bk::launch_pdl(stq_dense_in_global_kernel, dim3((unsigned) (mats * nb), (unsigned) T), dim3(kHad), 0, st, raw,
                   sc.act_inv, reinterpret_cast<__half*>(sc.act_hi), sc.act_gscale, K, T, natural ? 1 : 0);
    check_cuda("stq_dense_in_global");
}

// Pick the split-K factor (1..4). Splitting does not change total work, but balances the ceil(pbands/SM) band
// assignment across SMs; the long-K down projection (K=19968, nb=156) benefits from k=3, while the other 30B shapes
// measured best (or within noise, with less scratch traffic) at k=2. Small synthetic shapes stay unsplit.
int choose_ksplit(int rows, int K, int T, const StqDecodeScratch& sc, int max_k) {
    const int pbands = rows / 32, nb = K / kHad;
    const int sm = (int) current_device_sm_count();
    if (pbands < 64 || nb < 16 || T <= 0 || sm <= 0) return 1;
    const int64_t arr = (int64_t) T * (int64_t) rows;
    const int64_t cap_arrays = (sc.max_rows > 0 && sc.max_out > 0 && sc.inner_u)
                                   ? (4LL * (int64_t) sc.max_rows * sc.max_out) / arr
                                   : 1;
    const int lim = (int) std::min<int64_t>(std::min(max_k, 4), std::max<int64_t>(1, cap_arrays));
    if (lim < 2) return 1;
    if (lim < 3 || nb < 96) return 2;
    int best = 1;
    double best_cost = (double) ((pbands + sm - 1) / sm) * (double) nb;
    for (int k = 2; k <= lim; ++k) {
        const double cost = (double) ((pbands * k + sm - 1) / sm) * ((double) nb / (double) k);
        if (cost + 1e-6 < best_cost) {
            best_cost = cost;
            best = k;
        }
    }
    return best;
}

// Split-K for the direct-HMMA affine kernel (up to 4 partial buffers in inner_u).
int affine_ksplit(int rows, int K, int, const StqDecodeScratch&, int max_k) {
    const char* e = std::getenv("MUSE_AFFINE_KSPLIT");
    const char* es = rows >= 12000                 ? std::getenv("MUSE_AFFINE_KSPLIT_GATE")
                     : rows == 8704               ? std::getenv("MUSE_AFFINE_KSPLIT_ATTN")
                     : K >= 16000                 ? std::getenv("MUSE_AFFINE_KSPLIT_DOWN")
                                                  : nullptr;
    if (es && es[0]) e = es;
    // Tuned defaults: 2 for the wide gate/up shapes (already many row blocks), 4 for attention/output/down.
    int k = rows >= 12000 ? 2 : 4;
    if (e && e[0] == '1') k = 1;
    else if (e && e[0] == '2') k = 2;
    else if (e && e[0] == '3') k = 3;
    else if (e && e[0] == '4') k = 4;
    if (k > max_k) k = max_k;
    const int nchunks = K / 512;
    if (k > nchunks) k = nchunks;
    (void) rows;
    return k;
}

// Attach up to 4 partial output buffers starting at `base` (stride T*rows floats each).
void set_partials(DenseRowsArgs& a, float* base, int T, int rows, int k) {
    const int64_t stride = (int64_t) T * (int64_t) rows;
    a.ksplit = k;
    a.out = base;
    a.out1 = k > 1 ? base + stride : nullptr;
    a.out2 = k > 2 ? base + 2 * stride : nullptr;
    a.out3 = k > 3 ? base + 3 * stride : nullptr;
}

}  // namespace

size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out) {
    Carve c;
    StqDecodeScratch s;
    carve_decode(c, s, rows, max_k, max_out);
    return c.at;
}

void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_decode(c, s, rows, max_k, max_out);
}

size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    Carve c;
    StqPromptScratch s;
    carve_prompt(c, s, rows, max_e, max_f);
    return c.at;
}

void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_prompt(c, s, rows, max_e, max_f);
}

void stq_dense_prepare_device() {
    // Decode kernels use <= 17 KiB static SMEM; cache current device SM count and configure MXFP8 prompt SMEM before capture.
    (void) current_device_sm_count();
    stq_prompt_mxfp8_prepare_device();
}

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    const bool global = basalt::volta::card() && T <= 16;
    if (m.fast_codes) {
        if (!global) throw std::invalid_argument("stq_dense_gemm: fast-affine needs the global-scale Volta path (T<=16)");
        launch_in_global(x, x_bf16, m.suh, m.suh, 1, (int) m.K, T, sc, st, true);
        const int ks = affine_ksplit((int) m.rows, (int) m.K, T, sc, 4);
        stq_affine_rows(m, T, sc, sc.inner_u, hi, sc.act_gscale, ks, st);
        const size_t stride = (size_t) T * (size_t) m.rows;
        float* p1 = ks > 1 ? sc.inner_u + stride : nullptr;
        float* p2 = ks > 2 ? sc.inner_u + 2 * stride : nullptr;
        float* p3 = ks > 3 ? sc.inner_u + 3 * stride : nullptr;
        bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                       p1, p2, p3, m.svh, y, (int) m.rows, ld_y);
        check_cuda("stq_dense_gemm_affine");
        return;
    }
    float *part1 = nullptr, *part2 = nullptr, *part3 = nullptr;
    if (global) {
        launch_in_global(x, x_bf16, m.suh, m.suh, 1, (int) m.K, T, sc, st);
        DenseRowsArgs a = make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_gscale, true);
        const int k = choose_ksplit((int) m.rows, (int) m.K, T, sc, 4);
        set_partials(a, sc.inner_u, T, (int) m.rows, k);
        part1 = a.out1;
        part2 = a.out2;
        part3 = a.out3;
        launch_rows(a, st);
    } else {
        bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) T), dim3(kHad), 0, st, x, x_bf16,
                       m.suh, m.suh, hi, sc.act_inv, (int) m.K, T);
        check_cuda("stq_dense_in");
        launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    }
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   part1, part2, part3, m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out");
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    const bool global = basalt::volta::card() && T <= 16;
    if (gate.fast_codes || up.fast_codes) {
        if (!global || !gate.fast_codes || !up.fast_codes)
            throw std::invalid_argument("stq_dense_swiglu: fast-affine needs global-scale and fast matrices");
        launch_in_global(x, x_bf16, gate.suh, up.suh, 2, (int) gate.K, T, sc, st, true);
        const int ks = affine_ksplit((int) gate.rows, (int) gate.K, T, sc, 4);
        const size_t stride = (size_t) T * (size_t) gate.rows;
        float* ug = sc.inner_u;
        float* uu = sc.inner_u + 4 * stride;
        stq_affine_rows(gate, T, sc, ug, hi, sc.act_gscale, ks, st);
        stq_affine_rows(up, T, sc, uu, hi + (size_t) T * (size_t) gate.K, sc.act_gscale + T, ks, st);
        bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                       ks > 1 ? ug + stride : nullptr, ks > 2 ? ug + 2 * stride : nullptr,
                       ks > 3 ? ug + 3 * stride : nullptr, uu, ks > 1 ? uu + stride : nullptr,
                       ks > 2 ? uu + 2 * stride : nullptr, ks > 3 ? uu + 3 * stride : nullptr, gate.svh, up.svh,
                       act_h, y_f32, nullptr, nullptr, nullptr, (int) gate.rows);
        check_cuda("stq_dense_swiglu_affine");
        return;
    }
    if (global) {
        launch_in_global(x, x_bf16, gate.suh, up.suh, 2, (int) gate.K, T, sc, st);
    } else {
        bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                       x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
        check_cuda("stq_dense_in_gu");
    }
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
    // across buckets, one launch per matrix.
    if (global) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_gscale, true), st);
    } else if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42))) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
    } else {
        launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
        launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                   sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                    st);
    }
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                   nullptr, nullptr, nullptr, uu, nullptr, nullptr, nullptr, gate.svh, up.svh, act_h, y_f32, nullptr,
                   nullptr, nullptr, (int) gate.rows);
    check_cuda("stq_dense_swiglu");
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    const bool global = basalt::volta::card() && T <= 16;
    if (gate.fast_codes || up.fast_codes || down.fast_codes) {
        if (!global || !gate.fast_codes || !up.fast_codes || !down.fast_codes)
            throw std::invalid_argument("stq_dense_mlp: fast-affine needs global-scale and fast matrices");
        launch_in_global(x, x_bf16, gate.suh, up.suh, 2, (int) gate.K, T, sc, st, true);
        const int ks = affine_ksplit((int) gate.rows, (int) gate.K, T, sc, 4);
        const size_t stride = (size_t) T * (size_t) gate.rows;
        float* ug = sc.inner_u;
        float* uu = sc.inner_u + 4 * stride;
        stq_affine_rows(gate, T, sc, ug, hi, sc.act_gscale, ks, st);
        stq_affine_rows(up, T, sc, uu, hi + (size_t) T * (size_t) gate.K, sc.act_gscale + T, ks, st);
        bk::launch_pdl(stq_dense_swiglu_down_amax_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T),
                       dim3(kHad), 0, st, ug, ks > 1 ? ug + stride : nullptr,
                       ks > 2 ? ug + 2 * stride : nullptr, ks > 3 ? ug + 3 * stride : nullptr, uu,
                       ks > 1 ? uu + stride : nullptr, ks > 2 ? uu + 2 * stride : nullptr,
                       ks > 3 ? uu + 3 * stride : nullptr, gate.svh, up.svh, down.suh, sc.inner_u, sc.act_inv,
                       (int) gate.rows);
        check_cuda("stq_dense_swiglu_down_amax");
        bk::launch_pdl(stq_dense_in_global_kernel, dim3((unsigned) (down.K / kHad), (unsigned) T), dim3(kHad), 0, st,
                       sc.inner_u, sc.act_inv, hi, sc.act_gscale, (int) down.K, T, 1);
        check_cuda("stq_dense_in_global_down");
        const int kd = affine_ksplit((int) down.rows, (int) down.K, T, sc, 4);
        stq_affine_rows(down, T, sc, sc.inner_u, hi, sc.act_gscale, kd, st);
        const size_t dstride = (size_t) T * (size_t) down.rows;
        bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) T), dim3(kHad), 0, st,
                       sc.inner_u, kd > 1 ? sc.inner_u + dstride : nullptr,
                       kd > 2 ? sc.inner_u + 2 * dstride : nullptr, kd > 3 ? sc.inner_u + 3 * dstride : nullptr,
                       down.svh, y, (int) down.rows, ld_y);
        check_cuda("stq_dense_mlp_affine");
        return;
    }
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    float *part1 = nullptr, *part2 = nullptr, *part3 = nullptr;
    if (global) {
        launch_in_global(x, x_bf16, gate.suh, up.suh, 2, (int) gate.K, T, sc, st);
        const int k_gu = choose_ksplit((int) gate.rows, (int) gate.K, T, sc, 2);
        const int64_t stride_gu = (int64_t) T * (int64_t) gate.rows;
        DenseRowsArgs ag = make_rows_args(gate, nullptr, T, sc, sc.inner_u, hi, sc.act_gscale, true);
        set_partials(ag, sc.inner_u, T, (int) gate.rows, k_gu);
        launch_rows(ag, st);
        float* ubase = sc.inner_u + (size_t) k_gu * (size_t) stride_gu;
        DenseRowsArgs au = make_rows_args(up, nullptr, T, sc, ubase, hi + (size_t) T * (size_t) gate.K,
                                          sc.act_gscale + T, true);
        set_partials(au, ubase, T, (int) gate.rows, k_gu);
        launch_rows(au, st);
        float* ug1 = k_gu > 1 ? sc.inner_u + (size_t) stride_gu : nullptr;
        float* uu1 = k_gu > 1 ? ubase + (size_t) stride_gu : nullptr;
        // SwiGLU straight into FP32 gate rows (same layout [T][F]), then the down product reads it as FP32 input.
        bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st,
                       ug, ug1, nullptr, nullptr, ubase, uu1, nullptr, nullptr, gate.svh, up.svh, nullptr, ug, nullptr,
                       nullptr, nullptr, (int) gate.rows);
        check_cuda("stq_dense_swiglu_global");
        launch_in_global(ug, false, down.suh, down.suh, 1, (int) down.K, T, sc, st);
        {
            DenseRowsArgs a = make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_gscale, true);
            const int kd = choose_ksplit((int) down.rows, (int) down.K, T, sc, 4);
            set_partials(a, sc.inner_u, T, (int) down.rows, kd);
            part1 = a.out1;
            part2 = a.out2;
            part3 = a.out3;
            launch_rows(a, st);
        }
    } else {
        bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                       x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
        check_cuda("stq_dense_in_mlp");
        // Dual gate+up when the rates match or sit in one Dyn bucket (launch_rows dispatches a mixed-rate dual);
        // across buckets, one launch per matrix.
        if (gate.rate_n == up.rate_n || ((gate.rate_n <= 42) == (up.rate_n <= 42))) {
            launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
        } else {
            launch_rows(make_rows_args(gate, nullptr, T, sc, ug, hi, sc.act_inv), st);
            launch_rows(make_rows_args(up, nullptr, T, sc, uu, hi + (size_t) T * (size_t) gate.K,
                                       sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                        st);
        }
        bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                       nullptr, nullptr, nullptr, uu, nullptr, nullptr, nullptr, gate.svh, up.svh, nullptr, nullptr,
                       down.suh, hi, sc.act_inv, (int) gate.rows);
        check_cuda("stq_dense_swiglu_down_in");
        launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    }
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) T), dim3(kHad), 0, st,
                   sc.inner_u, part1, part2, part3, down.svh, y, (int) down.rows, ld_y);
    check_cuda("stq_dense_down_out");
}

void stq_dense_gemm_prepped_affine(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                                   void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    if (!m.fast_codes) throw std::invalid_argument("stq_dense_gemm_prepped_affine: not a fast-affine matrix");
    if (!(basalt::volta::card() && T <= 16))
        throw std::invalid_argument("stq_dense_gemm_prepped_affine: fast-affine needs the Volta global-scale path (T<=16)");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_global_kernel, dim3((unsigned) (m.K / kHad), (unsigned) T), dim3(kHad), 0, st,
                   sc.inner_u, sc.act_inv, hi, sc.act_gscale, (int) m.K, T, 1);
    check_cuda("stq_dense_in_global_prepped");
    const int ks = affine_ksplit((int) m.rows, (int) m.K, T, sc, 4);
    stq_affine_rows(m, T, sc, sc.inner_u, hi, sc.act_gscale, ks, st);
    const size_t stride = (size_t) T * (size_t) m.rows;
    float* p1 = ks > 1 ? sc.inner_u + stride : nullptr;
    float* p2 = ks > 2 ? sc.inner_u + 2 * stride : nullptr;
    float* p3 = ks > 3 ? sc.inner_u + 3 * stride : nullptr;
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   p1, p2, p3, m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out_prepped_affine");
}

void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    if (m.fast_codes) throw std::invalid_argument("stq_dense_gemm_prepped: fast-affine is not wired for the prepped path");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   nullptr, nullptr, nullptr, m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out_prepped");
}

}  // namespace basalt::models::museglimmer
