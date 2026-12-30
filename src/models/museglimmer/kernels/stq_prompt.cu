// src/models/museglimmer/kernels/stq_prompt.cu - dense STQ-Trellis (PAIR1) prompt path for Muse Glimmer (M = 1..kChunk):
//   - Default prompt mode Mxfp8All: block-scaled MXFP8 (mxf8f6f4) for both Attention and MLP;
//     Hybrid (FP16 Attention + MXFP8 MLP) and Fp16 (FP16->FP32 reference) are retained for parity tests.
//   - Fused FP32 RMS norm + gate/up Hadamard-128 + FP16 block scaling (Fp16 path).
//   - Row-invariant across M, chunk splits, and multi-GPU splits with zero persistent weight dequantization buffer.
#include "basalt/models/museglimmer/stq_dense.hpp"
#include "stq_prompt_internal.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_card.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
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

std::atomic<int> g_prompt_mode{static_cast<int>(StqPromptMode::Mxfp8All)};

// ---- FP32 RMS norm (same 1024-thread reduction order as glue.cu's ffn_end) -------------------------------------------

constexpr int kNormThreads = 1024;
constexpr int kNormHeld = 8;

__device__ __forceinline__ float block_sum_1024(float v) {
    __shared__ float part[kNormThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kNormThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kNormThreads) stq_rms_norm_f32_kernel(const float* x, const float* w, float eps,
                                                                        int width, float* out) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int tid = (int) threadIdx.x, n = (width - tid + kNormThreads - 1) / kNormThreads;
    const float* xr = x + (size_t) blockIdx.x * (size_t) width;
    float* yr = out + (size_t) blockIdx.x * (size_t) width;
    float xv[kNormHeld], wv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        wv[j] = j < n ? w[tid + j * kNormThreads] : 0.f;
        xv[j] = j < n ? xr[tid + j * kNormThreads] : 0.f;
        if (j < n) ss += xv[j] * xv[j];
    }
    const float inv = 1.0f / sqrtf(block_sum_1024(ss) / (float) width + eps);
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j)
        if (j < n) yr[tid + j * kNormThreads] = xv[j] * inv * wv[j];
}

// ---- Stage 1: prompt input Hadamard-128 + per-128-block FP16 scaling (coalesced K-block-major inv) -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                             const uint16_t* suh1, __half* hi, float* inv, int K,
                                                             int M) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int nb = K / kHad;
    const int m = (int) blockIdx.x / nb, b = (int) blockIdx.x % nb;
    const int t = (int) blockIdx.y, i128 = (int) threadIdx.x;
    const int i = b * kHad + i128;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, i128);
    split128_hi_t(v, smax, hi, inv, m, t, M, K, b, (unsigned) i128);
}

// Fused FP32 RMS norm + gate/up input Hadamard-128 + FP16 block scaling (Fp16 mode Stage-3 fusion).
__global__ void __launch_bounds__(kNormThreads) stq_prompt_norm_fp16_in_kernel(
    const float* x, const float* norm_w, float eps, const uint16_t* suh0, const uint16_t* suh1,
    __half* hi, float* inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float smax[8][4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 7, i128 = tid & 127;
    const int nb = K / kHad;
    const int n_iter = (nb + 7) >> 3;
    const float* xr = x + (size_t) t * (size_t) K;
    float xv[kNormHeld];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kNormHeld; ++j) {
        const int blk = j * 8 + grp;
        if (blk < nb) {
            const float v = xr[(size_t) blk * kHad + (size_t) i128];
            xv[j] = v;
            ss += v * v;
        } else {
            xv[j] = 0.f;
        }
    }
    const float inv_rms = 1.0f / sqrtf(block_sum_1024(ss) / (float) K + eps);
    const int n_mat = suh1 ? 2 : 1;
    for (int j = 0; j < n_iter; ++j) {
        const int blk = j * 8 + grp;
        const bool live = blk < nb;
        const int idx = live ? (blk * kHad + i128) : 0;
        const float xn = live ? (xv[j] * inv_rms * norm_w[idx]) : 0.f;
        for (int m = 0; m < n_mat; ++m) {
            const uint16_t* suh = m == 0 ? suh0 : suh1;
            const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
            const float vh = fwht128(xn * sv, sm[grp], i128);
            const int w = i128 >> 5, lane = i128 & 31;
            float mx = fabsf(vh);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) smax[grp][w] = mx;
            __syncthreads();
            if (live) {
                const float amax = fmaxf(fmaxf(smax[grp][0], smax[grp][1]), fmaxf(smax[grp][2], smax[grp][3]));
                const bool nz = amax >= 0x1p-100f;
                const int ex = nz ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
                const float s = nz ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
                const size_t row = (size_t) m * (size_t) M + (size_t) t;
                hi[row * (size_t) K + (size_t) blk * kHad + frag_pos(i128)] = __float2half_rn(vh * s);
                if (i128 == 0) {
                    inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) M + (size_t) t] =
                        nz ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
                }
            }
            __syncthreads();
        }
    }
}

// ---- Stage 2: fused on-the-fly PAIR1 decode + row-invariant FP16 tensor-core GEMM (64 rows x 128 tokens/CTA) ---------
// ACC_F16 = false: FP16->FP32 exact block accum; ACC_F16 = true: 2x GeForce sm_120 rate FP16->FP16 per-128-K-block
// partial accum folded into FP32 outer accum (overflow-proof because split128_hi_t scales amax <= 64).

struct PromptGemmArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

constexpr int kPromptWarps = 8;

template<int N>
struct StaticPromptPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynPromptPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const PromptGemmArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PromptGemmArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

template<class Policy, bool ACC_F16>
__device__ __forceinline__ void prompt_gemm_stage(const PromptGemmArgs& a, unsigned bx, unsigned by, unsigned tx,
                                                  uint2 (*bsmem)[4][128][4], uint32_t (*wsmem)[2][256]) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tid = (int) tx, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2;   // 0..1 (band-pair within the 64-row CTA tile)
    const int warp_m = warp & 3;    // 0..3 (32-token quarter within the 128-token CTA tile)
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int n_tiles = a.strip_rows / 64;
    const int m = (int) bx / n_tiles;
    const int block_n = (int) bx % n_tiles;
    const int block_m = (int) by;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };

    // Preload stage-0 static weights via cp.async.cg before pdl_wait(); signal dependents only after the K-loop.
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;

    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    float rh0[4][4] = {};
    float rh1[4][4] = {};
    const int tok_base = 128 * block_m + 32 * warp_m;

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            if constexpr (ACC_F16) {
                uint32_t dh0[4][2] = {};
                uint32_t dh1[4][2] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816_f16(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
                    const float2 p0a = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][0]));
                    const float2 p0b = __half22float2(*reinterpret_cast<const __half2*>(&dh0[g][1]));
                    const float2 p1a = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][0]));
                    const float2 p1b = __half22float2(*reinterpret_cast<const __half2*>(&dh1[g][1]));
                    rh0[g][0] = fmaf(p0a.x, s0, rh0[g][0]);
                    rh0[g][1] = fmaf(p0a.y, s1, rh0[g][1]);
                    rh0[g][2] = fmaf(p0b.x, s0, rh0[g][2]);
                    rh0[g][3] = fmaf(p0b.y, s1, rh0[g][3]);
                    rh1[g][0] = fmaf(p1a.x, s0, rh1[g][0]);
                    rh1[g][1] = fmaf(p1a.y, s1, rh1[g][1]);
                    rh1[g][2] = fmaf(p1b.x, s0, rh1[g][2]);
                    rh1[g][3] = fmaf(p1b.y, s1, rh1[g][3]);
                }
            } else {
                float dh0[4][4] = {};
                float dh1[4][4] = {};
#pragma unroll 1
                for (int half = 0; half < 2; ++half) {
                    const bool has_next = (half == 0) || (b + 1 < nb);
                    if (has_next) {
                        issue_b(stage ^ 1, 2 * b + half + 1);
                        issue_w(stage ^ 1, 2 * b + half + 1);
                        cp_async_commit();
                    }
                    if (has_next) cp_async_wait<1>();
                    else cp_async_wait<0>();
                    __syncthreads();
                    const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                    for (int i = 0; i < 4; ++i) {
                        uint2 bv[4];
#pragma unroll
                        for (int g = 0; g < 4; ++g) bv[g] = bsmem[stage][i][32 * warp_m + 8 * g + gid][tig];
                        const uint32_t* t0 = wcur + i * n;
                        const uint32_t* t1 = t0 + W;
                        uint32_t w0[LW::NW], af[4];
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh0[g], af, bv[g].x, bv[g].y);
#pragma unroll
                        for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                        Policy::frag(lw, w0, a, af);
#pragma unroll
                        for (int g = 0; g < 4; ++g) mma16816(dh1[g], af, bv[g].x, bv[g].y);
                    }
                    __syncthreads();
                    stage ^= 1;
                }
                const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int c0 = min(tok_base + 8 * g + 2 * tig, a.M - 1);
                    const int c1 = min(tok_base + 8 * g + 2 * tig + 1, a.M - 1);
                    const float s0 = __ldg(inv_b + c0);
                    const float s1 = __ldg(inv_b + c1);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sc = (j & 1) ? s1 : s0;
                        rh0[g][j] = fmaf(dh0[g][j], sc, rh0[g][j]);
                        rh1[g][j] = fmaf(dh1[g][j], sc, rh1[g][j]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
    const int r0_0 = 64 * block_n + 32 * warp_n + gid;
    const int r1_0 = r0_0 + 8;
    const int r0_1 = r0_0 + 16;
    const int r1_1 = r0_1 + 8;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int c0 = tok_base + 8 * g + 2 * tig;
        const int c1 = c0 + 1;
        if (c0 < a.M) {
            om[(size_t) c0 * (size_t) a.ld_y + r0_0] = rh0[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_0] = rh0[g][2];
            om[(size_t) c0 * (size_t) a.ld_y + r0_1] = rh1[g][0];
            om[(size_t) c0 * (size_t) a.ld_y + r1_1] = rh1[g][2];
        }
        if (c1 < a.M) {
            om[(size_t) c1 * (size_t) a.ld_y + r0_0] = rh0[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_0] = rh0[g][3];
            om[(size_t) c1 * (size_t) a.ld_y + r0_1] = rh1[g][1];
            om[(size_t) c1 * (size_t) a.ld_y + r1_1] = rh1[g][3];
        }
    }
}

template<class Policy, bool ACC_F16>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_kernel(PromptGemmArgs a) {
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    prompt_gemm_stage<Policy, ACC_F16>(a, blockIdx.x, blockIdx.y, threadIdx.x, bsmem, wsmem);
}

// ---- Stage 3: in-place output Hadamard-128 * svh, and stripped SwiGLU + fused down input transform -------------------

__global__ void __launch_bounds__(kHad) stq_prompt_out_inplace_kernel(float* y, const uint16_t* svh, int64_t ld_y,
                                                                       const float* row_scale) {
    __shared__ float sm[kHad];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y, i = (int) blockIdx.x * kHad + (int) threadIdx.x;
    float* p = y + (size_t) t * (size_t) ld_y + (size_t) i;
    float v = fwht128(*p, sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh[i]));
    if (row_scale) v *= row_scale[t];
    *p = v;
}

__global__ void __launch_bounds__(kHad) stq_prompt_swiglu_strip_kernel(const float* ug, const float* uu,
                                                                       const uint16_t* svh_g, const uint16_t* svh_u,
                                                                       int row0, int strip_rows, int total_rows, int M,
                                                                       float* y_f32, uint16_t* act_h,
                                                                       const uint16_t* down_suh, __half* down_hi,
                                                                       float* down_inv, const float* scale_g,
                                                                       const float* scale_u) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = (int) blockIdx.y;
    const int r_local = (int) blockIdx.x * kHad + (int) threadIdx.x;
    const int r = row0 + r_local;
    const size_t idx_s = (size_t) t * (size_t) strip_rows + (size_t) r_local;
    float gv = fwht128(ug[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_g[r]));
    float uv = fwht128(uu[idx_s], sm, (int) threadIdx.x) * __half2float(__ushort_as_half(svh_u[r]));
    if (scale_g) gv *= scale_g[t];
    if (scale_u) uv *= scale_u[t];
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (y_f32) y_f32[(size_t) t * (size_t) total_rows + (size_t) r] = h;
    if (act_h) act_h[(size_t) t * (size_t) total_rows + (size_t) r] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[r])), sm, (int) threadIdx.x);
        split128_hi_t(dv, smax, down_hi, down_inv, 0, t, M, total_rows, (row0 / kHad) + (int) blockIdx.x, threadIdx.x);
    }
}

void validate_prompt_mat(const StqDenseMat& m, int M, const StqPromptScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_prompt: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_prompt: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_prompt: invalid PAIR1 rate_n");
    if (M < 1 || M > sc.max_rows) throw std::invalid_argument("stq_prompt: M outside 1..max_rows");
}

// (Lapilli, V100) native tensor-core prompt GEMM: same 64-row x 128-token CTA tile and K-loop partition as the
// emulated m16n8k16 path, but each warp uses 16x16x16 WMMA (HMMA.884 on sm_70). A warp owns 32 rows x 32 tokens:
// two 16-row halves decoded from the same band-pair, against two 16-token B tiles.
__device__ __forceinline__ int prompt_wmma_a_row(int lane) {
    return 4 * ((lane >> 4) & 1) + 8 * ((lane >> 2) & 1) + (lane & 3);
}
__device__ __forceinline__ void prompt_wmma_a_set(
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major>& fa,
    const uint32_t (&af)[4], int lane) {
    const int r = prompt_wmma_a_row(lane), g = r & 7, base = g * 4;
    uint32_t w[8];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const uint32_t a0 = __shfl_sync(0xffffffffu, af[0], base + tt);
        const uint32_t a1 = __shfl_sync(0xffffffffu, af[1], base + tt);
        const uint32_t a2 = __shfl_sync(0xffffffffu, af[2], base + tt);
        const uint32_t a3 = __shfl_sync(0xffffffffu, af[3], base + tt);
        w[tt] = r < 8 ? a0 : a1;
        w[4 + tt] = r < 8 ? a2 : a3;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        fa.x[2 * j] = __ushort_as_half((unsigned short) (w[j] & 0xffffu));
        fa.x[2 * j + 1] = __ushort_as_half((unsigned short) (w[j] >> 16));
    }
}
__device__ __forceinline__ int prompt_wmma_c_row(int lane, int e) {
    return (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + (e & 2);
}
__device__ __forceinline__ int prompt_wmma_c_col(int lane, int e) {
    return 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1);
}

template<class Policy>
__global__ void __launch_bounds__(32 * kPromptWarps, 2) stq_prompt_gemm_wmma_kernel(PromptGemmArgs a) {
    using namespace nvcuda;
    alignas(16) __shared__ uint2 bsmem[2][4][128][4];   // 32 KiB
    alignas(16) __shared__ uint32_t wsmem[2][2][256];   // 4 KiB
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a), W = n >> 1;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp >> 2, warp_m = warp & 3;
    const int n_tiles = a.strip_rows / 64;
    const int m = (int) blockIdx.x / n_tiles, block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb_base = (a.row0 >> 5) + 2 * block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const int w_grp = tid < n ? 0 : 1;
    const int w_idx = tid < n ? tid : (tid - n);
    const bool w_active = tid < 2 * n;
    const uint32_t* pt_my = wbase + (size_t) (pb_base + w_grp) * (size_t) kt_n * (size_t) n;
    const LW lw = Policy::make(lane, n);

    auto issue_w = [&](int stage, int hidx) {
        if (w_active) {
            const uint4* src_w = reinterpret_cast<const uint4*>(pt_my + (size_t) (4 * hidx) * (size_t) n);
            cp_async_cg_16(reinterpret_cast<uint4*>(wsmem[stage][w_grp]) + w_idx, src_w + w_idx);
        }
    };
    if (nb > 0) issue_w(0, 0);
    bk::pdl_wait();

    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const int load_tok_local = tid >> 1;
    const int load_half = tid & 1;
    const int load_tok_global = min(128 * block_m + load_tok_local, a.M - 1);
    const __half* load_hi_row = hi_m + (size_t) load_tok_global * (size_t) a.K;
    auto issue_b = [&](int stage, int hidx) {
        const uint4* src_b = reinterpret_cast<const uint4*>(load_hi_row + (size_t) (64 * hidx)) + load_half;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint4* dst_b = reinterpret_cast<uint4*>(bsmem[stage][i][load_tok_local]) + load_half;
            cp_async_cg_16(dst_b, src_b + 2 * i);
        }
    };

    const int tok_base = 128 * block_m + 32 * warp_m;
    float rh[2][2][8] = {};
    const int kbase = lane & 3;
    const int cblock = 8 * ((lane >> 3) & 1) + 4 * ((lane >> 4) & 1);
    int slot[4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) slot[jj] = frag_pos(kbase + 4 * jj);

    if (nb > 0) {
        issue_b(0, 0);
        cp_async_commit();
        int stage = 0;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int t = 0; t < 2; ++t) wmma::fill_fragment(acc[r][t], 0.0f);
#pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const bool has_next = (half == 0) || (b + 1 < nb);
                if (has_next) {
                    issue_b(stage ^ 1, 2 * b + half + 1);
                    issue_w(stage ^ 1, 2 * b + half + 1);
                    cp_async_commit();
                }
                if (has_next) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();
                const uint32_t* wcur = wsmem[stage][warp_n];
#pragma unroll 1
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* t0 = wcur + i * n;
                    const uint32_t* t1 = t0 + W;
                    uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                    Policy::frag(lw, w0, a, af0);
#pragma unroll
                    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                    Policy::frag(lw, w0, a, af1);
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                    prompt_wmma_a_set(fa0, af0, lane);
                    prompt_wmma_a_set(fa1, af1, lane);
#pragma unroll
                    for (int th = 0; th < 2; ++th) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                        const int tbase = 32 * warp_m + 16 * th;
#pragma unroll
                        for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
                            for (int ii = 0; ii < 4; ++ii) {
                                const int tok = tbase + cblock + ii;
                                const __half* bh = reinterpret_cast<const __half*>(&bsmem[stage][i][tok][0]);
                                fb.x[4 * jj + ii] = bh[slot[jj]];
                            }
                        }
                        wmma::mma_sync(acc[0][th], fa0, fb, acc[0][th]);
                        wmma::mma_sync(acc[1][th], fa1, fb, acc[1][th]);
                    }
                }
                __syncthreads();
                stage ^= 1;
            }
            const float* inv_b = a.inv + ((size_t) m * (size_t) nb + (size_t) b) * (size_t) a.M;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int th = 0; th < 2; ++th) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int col = tok_base + 16 * th + prompt_wmma_c_col(lane, e);
                        const float sc = col < a.M ? __ldg(inv_b + col) : 0.0f;
                        rh[r][th][e] = fmaf(acc[r][th].x[e], sc, rh[r][th][e]);
                    }
                }
            }
        }
    }

    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int th = 0; th < 2; ++th) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int col = tok_base + 16 * th + prompt_wmma_c_col(lane, e);
                if (col < a.M) {
                    const int row = 64 * block_n + 32 * warp_n + 16 * r + prompt_wmma_c_row(lane, e);
                    om[(size_t) col * (size_t) a.ld_y + (size_t) row] = rh[r][th][e];
                }
            }
        }
    }
}

template<class Policy>
__global__ void stq_prompt_gemm_fused_kernel(PromptGemmArgs a);

template<bool ACC_F16>
void launch_prompt_gemm_t(const PromptGemmArgs& a, cudaStream_t st) {
    if constexpr (!ACC_F16) {
        if (basalt::volta::card()) {
            const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 32)), (unsigned) ((a.M + 127) / 128));
            const dim3 blk(128);
            switch (a.n) {
                case 40: bk::launch_pdl(stq_prompt_gemm_fused_kernel<StaticPromptPolicy<40>>, grd, blk, 0, st, a); break;
                case 48: bk::launch_pdl(stq_prompt_gemm_fused_kernel<StaticPromptPolicy<48>>, grd, blk, 0, st, a); break;
                case 56: bk::launch_pdl(stq_prompt_gemm_fused_kernel<StaticPromptPolicy<56>>, grd, blk, 0, st, a); break;
                case 64: bk::launch_pdl(stq_prompt_gemm_fused_kernel<StaticPromptPolicy<64>>, grd, blk, 0, st, a); break;
                default:
                    if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_fused_kernel<DynPromptPolicy<1>>, grd, blk, 0, st, a);
                    else bk::launch_pdl(stq_prompt_gemm_fused_kernel<DynPromptPolicy<2>>, grd, blk, 0, st, a);
                    break;
            }
            check_cuda("stq_prompt_gemm_fused");
            return;
        }
    }
    const dim3 grd((unsigned) (a.n_mat * (a.strip_rows / 64)), (unsigned) ((a.M + 127) / 128));
    const dim3 blk(32 * kPromptWarps);
    switch (a.n) {
        case 40: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<40>, ACC_F16>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<48>, ACC_F16>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<56>, ACC_F16>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_prompt_gemm_kernel<StaticPromptPolicy<64>, ACC_F16>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<1>, ACC_F16>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_prompt_gemm_kernel<DynPromptPolicy<2>, ACC_F16>, grd, blk, 0, st, a);
            break;
    }
    check_cuda("stq_prompt_gemm");
}

// ---- (Lapilli, V100) cuBLAS prompt path: dequantize PAIR1 weight strips to FP16 once, run one big FP16->FP32
// tensor-core GEMM per strip, with a single power-of-two scale per token on the activation.
size_t volta_env_mib(const char* name, size_t def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def << 20;
    char* end = nullptr;
    const unsigned long v = std::strtoul(e, &end, 10);
    if (end == e || v == 0) return def << 20;
    return (size_t) v << 20;
}

size_t volta_wbuf_bytes() {
    static const size_t n = volta_env_mib("MUSE_VOLTA_WBUF_MIB", 64);   // two 32 MiB pipeline buffers
    return n;
}

size_t volta_out_bytes() {
    static const size_t n = volta_env_mib("MUSE_VOLTA_OUT_MIB", 32);    // gate+up strip outputs (VRAM-tight server)
    return n;
}

uint16_t* volta_wbuf() {
    static uint16_t* p = nullptr;
    if (!p) {
        if (cudaMalloc((void**) &p, volta_wbuf_bytes()) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: cudaMalloc weight strip buffer");
    }
    return p;
}

float* volta_outbuf(size_t need) {
    static float* p = nullptr;
    static size_t cap = 0;
    if (need > cap) {
        if (p) { cudaDeviceSynchronize(); cudaFree(p); p = nullptr; cap = 0; }
        size_t bytes = (need + (1u << 20) - 1) & ~((size_t) (1u << 20) - 1);
        if (cudaMalloc((void**) &p, bytes) != cudaSuccess) {
            p = nullptr; cap = 0;
            return nullptr;
        }
        cap = bytes;
    }
    return p;
}

struct VoltaPipe {
    cudaStream_t side = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_deq[16] = {};
    cudaEvent_t ev_gemm[16] = {};
};
VoltaPipe& volta_pipe() {
    static VoltaPipe p;
    if (!p.side) {
        if (cudaStreamCreateWithFlags(&p.side, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&p.ev_start, cudaEventDisableTiming) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: create pipeline stream/events");
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreateWithFlags(&p.ev_deq[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&p.ev_gemm[i], cudaEventDisableTiming) != cudaSuccess)
                throw std::runtime_error("stq_prompt_volta: create pipeline event");
    }
    return p;
}

cublasHandle_t volta_blas() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("stq_prompt_volta: cublasCreate");
    }
    return h;
}

__device__ __forceinline__ float block_max_1024(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = (int) (threadIdx.x & 31u), warp = (int) (threadIdx.x >> 5);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.f;
        for (int i = 0; i < 32; ++i) m = fmaxf(m, red[i]);
        red[0] = m;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}

// One CTA (1024 threads) per token: Hadamard-128 * suh, optional RMS norm, one power-of-two scale per token,
// output as standard K-order FP16 [M][K] plus row_inv[M] (1 / scale). The transform is recomputed twice so no f32 scratch is needed.
__global__ void __launch_bounds__(1024) stq_prompt_volta_act_kernel(const void* x, bool x_bf16, const float* norm_w,
                                                                    float eps, const uint16_t* suh, __half* act,
                                                                    float* row_inv, int K, int M) {
    __shared__ float sm[8][kHad];
    __shared__ float red[32];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int nb = K / kHad, grp = tid >> 7, i128 = tid & 127;
    const size_t base = (size_t) t * (size_t) K;
    float inv_rms = 1.f;
    if (norm_w) {
        float ss = 0.f;
        for (int b = grp; b < nb; b += 8) {
            const int idx = b * kHad + i128;
            const float xv = load_act(x, x_bf16, base + (size_t) idx);
            ss += xv * xv;
        }
        const float total = block_sum_1024(ss);
        inv_rms = 1.f / sqrtf(total / (float) K + eps);
    }
    const int n_iter = (nb + 7) >> 3;
    float amax = 0.f;
    for (int j = 0; j < n_iter; ++j) {
        const int b = j * 8 + grp;
        const bool live = b < nb;
        const int idx = live ? (b * kHad + i128) : 0;
        float xv = live ? load_act(x, x_bf16, base + (size_t) idx) : 0.f;
        if (norm_w && live) xv *= inv_rms * norm_w[idx];
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
        const float v = fwht128(xv * sv, sm[grp], i128);
        if (live) amax = fmaxf(amax, fabsf(v));
    }
    amax = block_max_1024(amax, red);
    const bool live_m = amax >= 0x1p-100f;
    const int ex = live_m ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live_m ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const float inv = live_m ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    if (tid == 0) row_inv[t] = inv;
    for (int j = 0; j < n_iter; ++j) {
        const int b = j * 8 + grp;
        const bool live = b < nb;
        const int idx = live ? (b * kHad + i128) : 0;
        float xv = live ? load_act(x, x_bf16, base + (size_t) idx) : 0.f;
        if (norm_w && live) xv *= inv_rms * norm_w[idx];
        const float sv = live ? __half2float(__ushort_as_half(suh[idx])) : 0.f;
        const float v = fwht128(xv * sv, sm[grp], i128);
        if (live) act[base + (size_t) idx] = __float2half_rn(v * s);
    }
}

// Convert SwiGLU's per-128-block scaled hi_down (frag_pos order, block_inv) in place to standard K-order FP16 with one
// power-of-two scale per token, writing row_inv[M]. The permutation is inside each 16-half block, so each thread reads
// all 16 halves into registers before writing them back.
__device__ __forceinline__ float block_max_128(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = (int) (threadIdx.x & 31u), warp = (int) (threadIdx.x >> 5);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    const float r = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(128) stq_prompt_volta_rescale_kernel(__half* hi, const float* block_inv, float* row_inv,
                                                                        int K, int M) {
    __shared__ float red[4];
    const int t = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int kt_n = K / 16;
    __half* row = hi + (size_t) t * (size_t) K;
    float amax = 0.f;
    for (int id = tid; id < kt_n; id += 128) {
        const float sc = block_inv[(size_t) (id >> 3) * (size_t) M + (size_t) t];
        const int base = id * 16;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const float v = __half2float(row[base + frag_pos(kk)]) * sc;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = block_max_128(amax, red);
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? (int) ((__float_as_uint(amax) >> 23) & 0xff) - 126 : 0;
    const float s = live ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const float inv = live ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
    if (tid == 0) row_inv[t] = inv;
    __syncthreads();
    for (int id = tid; id < kt_n; id += 128) {
        const float sc = block_inv[(size_t) (id >> 3) * (size_t) M + (size_t) t];
        const int base = id * 16;
        __half tmp[16];
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) tmp[kk] = row[base + frag_pos(kk)];
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) row[base + kk] = __float2half_rn(__half2float(tmp[kk]) * sc * s);
    }
}

// Decode one PAIR1 strip [row0 .. row0+strip_rows) x K into standard K-order FP16.
template<class Policy>
__global__ void __launch_bounds__(128) stq_prompt_volta_dequant_kernel(PromptGemmArgs a, int strip_rows, __half* wbuf) {
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a), W = n >> 1;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31u);
    const int b = (int) blockIdx.y * 4 + warp;
    if (b >= strip_rows / 32) return;
    const int kb = (int) blockIdx.x;
    const int kt_n = a.K / 16;
    const int pb = (a.row0 >> 5) + b;
    const uint32_t* pair = a.w0 + (size_t) pb * (size_t) kt_n * (size_t) n + (size_t) kb * (size_t) n;
    const LW lw = Policy::make(lane, n);
    uint32_t w0[LW::NW], af0[4], af1[4];
    const uint32_t* t0 = pair;
    const uint32_t* t1 = pair + W;
#pragma unroll
    for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
    Policy::frag(lw, w0, a, af0);
#pragma unroll
    for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
    Policy::frag(lw, w0, a, af1);
    const int g = lane >> 2, t = lane & 3;
    uint32_t* out = reinterpret_cast<uint32_t*>(wbuf);
    const int stride_u32 = a.K >> 1;
    const int kcol = kb * 8 + t;
    const int rb = b * 32;
    auto put = [&](int row_local, uint32_t v_lo, uint32_t v_hi) {
        out[(size_t) row_local * (size_t) stride_u32 + (size_t) kcol] = v_lo;
        out[(size_t) row_local * (size_t) stride_u32 + (size_t) kcol + 4] = v_hi;
    };
    put(rb + g, af0[0], af0[2]);
    put(rb + g + 8, af0[1], af0[3]);
    put(rb + 16 + g, af1[0], af1[2]);
    put(rb + 16 + g + 8, af1[1], af1[3]);
}

void volta_dequant_strip(const StqDenseMat& m, int row0, int strip_rows, __half* wbuf, cudaStream_t st) {
    if (m.fast_codes) {
        stq_affine_dequant_strip(m.fast_codes, m.fast_scales, m.rows, m.K, m.fast_bits, row0, strip_rows, wbuf, st);
        return;
    }
    const PairRow pr = pair_row(m.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m.trellis);
    a.K = (int) m.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m.rate_n;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    const dim3 grd((unsigned) (m.K / 16), (unsigned) ((strip_rows / 32 + 3) / 4));
    const dim3 blk(128);
    switch (m.rate_n) {
        case 40: bk::launch_pdl(stq_prompt_volta_dequant_kernel<StaticPromptPolicy<40>>, grd, blk, 0, st, a, strip_rows, wbuf); break;
        case 48: bk::launch_pdl(stq_prompt_volta_dequant_kernel<StaticPromptPolicy<48>>, grd, blk, 0, st, a, strip_rows, wbuf); break;
        case 56: bk::launch_pdl(stq_prompt_volta_dequant_kernel<StaticPromptPolicy<56>>, grd, blk, 0, st, a, strip_rows, wbuf); break;
        case 64: bk::launch_pdl(stq_prompt_volta_dequant_kernel<StaticPromptPolicy<64>>, grd, blk, 0, st, a, strip_rows, wbuf); break;
        default:
            if (m.rate_n <= 42)
                bk::launch_pdl(stq_prompt_volta_dequant_kernel<DynPromptPolicy<1>>, grd, blk, 0, st, a, strip_rows, wbuf);
            else
                bk::launch_pdl(stq_prompt_volta_dequant_kernel<DynPromptPolicy<2>>, grd, blk, 0, st, a, strip_rows, wbuf);
            break;
    }
    check_cuda("stq_prompt_volta_dequant");
}

void volta_activate(const StqDenseMat& m, const void* x, bool x_bf16, const float* norm_w, float eps,
                    const uint16_t* suh, __half* act, float* row_inv, int M, cudaStream_t st) {
    bk::launch_pdl(stq_prompt_volta_act_kernel, dim3((unsigned) M), dim3(1024), 0, st, x, x_bf16, norm_w, eps, suh,
                   act, row_inv, (int) m.K, M);
    check_cuda("stq_prompt_volta_act");
}

struct VoltaTask {
    const StqDenseMat* m;
    const __half* act;
    float* y;
    int64_t ld_y;
    int M, weight_row0, out_row0, rows;
};

int volta_make_tasks(const StqDenseMat& m, const __half* act, float* y, int64_t ld_y, int M, int weight_row0,
                     int out_row0, int rows, VoltaTask* out, int max_tasks) {
    int max_rows = (int) ((volta_wbuf_bytes() / 2u) / ((size_t) m.K * 2u));
    max_rows = (max_rows / 32) * 32;
    if (max_rows < 32) throw std::runtime_error("stq_prompt_volta: weight buffer too small");
    int nt = 0;
    for (int r = 0; r < rows; r += max_rows) {
        if (nt >= max_tasks) throw std::runtime_error("stq_prompt_volta: too many GEMM tasks");
        out[nt++] = VoltaTask{&m, act, y, ld_y, M, weight_row0 + r, out_row0 + r, std::min(max_rows, rows - r)};
    }
    return nt;
}

void volta_run_tasks(const VoltaTask* tasks, int ntasks, cudaStream_t st) {
    if (ntasks <= 0) return;
    const cublasHandle_t h = volta_blas();
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("stq_prompt_volta: cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    __half* base = reinterpret_cast<__half*>(volta_wbuf());
    const size_t buf_elems = volta_wbuf_bytes() / 4u;
    if (ntasks == 1) {
        const VoltaTask& t = tasks[0];
        volta_dequant_strip(*t.m, t.weight_row0, t.rows, base, st);
        const cublasStatus_t e = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, t.rows, t.M, (int) t.m->K, &alpha, base, CUDA_R_16F, (int) t.m->K, t.act,
            CUDA_R_16F, (int) t.m->K, &beta, t.y + t.out_row0, CUDA_R_32F, (int) t.ld_y, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("stq_prompt_volta: cublasGemmEx status " + std::to_string((int) e));
        check_cuda("stq_prompt_volta_gemm");
        return;
    }
    VoltaPipe& pipe = volta_pipe();
    if (cudaEventRecord(pipe.ev_start, st) != cudaSuccess ||
        cudaStreamWaitEvent(pipe.side, pipe.ev_start, 0) != cudaSuccess)
        throw std::runtime_error("stq_prompt_volta: pipeline start event");
    for (int i = 0; i < ntasks; ++i) {
        const VoltaTask& t = tasks[i];
        if (i >= 2 && cudaStreamWaitEvent(pipe.side, pipe.ev_gemm[i - 2], 0) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: pipeline buffer wait");
        __half* buf = base + (size_t) (i & 1) * buf_elems;
        volta_dequant_strip(*t.m, t.weight_row0, t.rows, buf, pipe.side);
        if (cudaEventRecord(pipe.ev_deq[i], pipe.side) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: pipeline dequant event");
        if (cudaStreamWaitEvent(st, pipe.ev_deq[i], 0) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: pipeline gemm wait");
        const cublasStatus_t e = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, t.rows, t.M, (int) t.m->K, &alpha, buf, CUDA_R_16F, (int) t.m->K, t.act,
            CUDA_R_16F, (int) t.m->K, &beta, t.y + t.out_row0, CUDA_R_32F, (int) t.ld_y, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("stq_prompt_volta: cublasGemmEx status " + std::to_string((int) e));
        if (i + 2 < ntasks && cudaEventRecord(pipe.ev_gemm[i], st) != cudaSuccess)
            throw std::runtime_error("stq_prompt_volta: pipeline gemm event");
    }
    check_cuda("stq_prompt_volta_gemm");
}

__device__ __forceinline__ void fused2_store_af(__half* sm, int g, int t, const uint32_t (&af)[4]) {
    *reinterpret_cast<uint32_t*>(sm + (size_t) g * 16u + (size_t) (2 * t)) = af[0];
    *reinterpret_cast<uint32_t*>(sm + (size_t) (g + 8) * 16u + (size_t) (2 * t)) = af[1];
    *reinterpret_cast<uint32_t*>(sm + (size_t) g * 16u + (size_t) (8 + 2 * t)) = af[2];
    *reinterpret_cast<uint32_t*>(sm + (size_t) (g + 8) * 16u + (size_t) (8 + 2 * t)) = af[3];
}

template<class Policy>
__global__ void __launch_bounds__(128, 3) stq_prompt_gemm_fused2_kernel(PromptGemmArgs a) {
    using namespace nvcuda;
    constexpr int STRIDE = 72;
    __shared__ uint32_t wsmem[2][4 * 64];
    alignas(32) __shared__ __half asmem[2][4][2][16][16];
    alignas(32) __shared__ __half bsmem[128][STRIDE];
    using LW = typename Policy::LW;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int band = warp >> 1, thalf = warp & 1;
    const int block_n = (int) blockIdx.x, block_m = (int) blockIdx.y;
    const int n = Policy::rate_n(a), W = n >> 1;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb0 = (a.row0 >> 5) + 2 * block_n;
    const LW lw = Policy::make(lane, n);
    const int tok_base = 128 * block_m;
    bk::pdl_wait();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int th = 0; th < 4; ++th) wmma::fill_fragment(acc[r][th], 0.f);

#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int hidx = 2 * b + half;
            if (tid < 2 * n) {
                const int bd = tid < n ? 0 : 1;
                const int wi = tid < n ? tid : tid - n;
                const uint32_t* pair_b = a.w0 + (size_t) (pb0 + bd) * (size_t) kt_n * (size_t) n;
                const uint4* src4 = reinterpret_cast<const uint4*>(pair_b + (size_t) (4 * hidx) * (size_t) n);
                reinterpret_cast<uint4*>(wsmem[bd])[wi] = __ldg(src4 + wi);
            }
            uint4* bd = reinterpret_cast<uint4*>(&bsmem[tid][0]);
            const int tok_g = tok_base + tid;
            if (tok_g < a.M) {
                const uint4* gsrc = reinterpret_cast<const uint4*>(
                    a.hi + (size_t) tok_g * (size_t) a.K + (size_t) hidx * 64u);
#pragma unroll
                for (int j = 0; j < 8; ++j) bd[j] = __ldg(gsrc + j);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
                for (int j = 0; j < 8; ++j) bd[j] = z;
            }
            __syncthreads();
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                const int i = thalf * 2 + ii;
                const uint32_t* t0 = wsmem[band] + i * n;
                const uint32_t* t1 = t0 + W;
                uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                Policy::frag(lw, w0, a, af0);
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                Policy::frag(lw, w0, a, af1);
                fused2_store_af(&asmem[band][i][0][0][0], lane >> 2, lane & 3, af0);
                fused2_store_af(&asmem[band][i][1][0][0], lane >> 2, lane & 3, af1);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                wmma::load_matrix_sync(fa0, &asmem[band][i][0][0][0], 16);
                wmma::load_matrix_sync(fa1, &asmem[band][i][1][0][0], 16);
#pragma unroll
                for (int th = 0; th < 4; ++th) {
                    const __half* hb = &bsmem[64 * thalf + 16 * th][i * 16];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, hb, STRIDE);
                    wmma::mma_sync(acc[0][th], fa0, fb, acc[0][th]);
                    wmma::mma_sync(acc[1][th], fa1, fb, acc[1][th]);
                }
            }
            __syncthreads();
        }
    }
    bk::pdl_launch_dependents();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int th = 0; th < 4; ++th) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = tok_base + 64 * thalf + 16 * th + prompt_wmma_c_col(lane, e);
                if (tok < a.M) {
                    const int row = 64 * block_n + 32 * band + 16 * r + prompt_wmma_c_row(lane, e);
                    a.out[(size_t) tok * (size_t) a.ld_y + (size_t) row] = acc[r][th].x[e];
                }
            }
        }
    }
}

void volta_gemm_rows(const StqDenseMat& m, const __half* act, float* y, int64_t ld_y, int M, int weight_row0,
                     int out_row0, int rows, cudaStream_t st) {
    __half* wbuf = reinterpret_cast<__half*>(volta_wbuf());
    int max_rows = (int) (volta_wbuf_bytes() / ((size_t) m.K * 2u));
    max_rows = (max_rows / 32) * 32;
    if (max_rows < 32) throw std::runtime_error("stq_prompt_volta: weight strip buffer too small");
    const cublasHandle_t h = volta_blas();
    if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("stq_prompt_volta: cublasSetStream");
    const float alpha = 1.0f, beta = 0.0f;
    for (int r = 0; r < rows; r += max_rows) {
        const int sr = std::min(max_rows, rows - r);
        volta_dequant_strip(m, weight_row0 + r, sr, wbuf, st);
        const cublasStatus_t e = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, sr, M, (int) m.K, &alpha, wbuf, CUDA_R_16F, (int) m.K, act, CUDA_R_16F,
            (int) m.K, &beta, y + out_row0 + r, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("stq_prompt_volta: cublasGemmEx status " + std::to_string((int) e));
    }
    check_cuda("stq_prompt_volta_gemm");
}

void volta_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                       const StqPromptScratch& sc, cudaStream_t st) {
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_gemm: K exceeds scratch");
    __half* act = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* row_inv = use_wide ? sc.inv_down : sc.inv_in;
    volta_activate(m, x, x_bf16, nullptr, 0.f, m.suh, act, row_inv, M, st);
    volta_gemm_rows(m, act, y, ld_y, M, 0, 0, (int) m.rows, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y, row_inv);
    check_cuda("stq_prompt_volta_out");
}

void volta_run_swiglu_strips(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                              const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                              const uint16_t* down_suh, __half* down_hi, float* down_inv,
                              const StqPromptScratch& sc, cudaStream_t st) {
    __half* act_g = reinterpret_cast<__half*>(sc.hi_in);
    __half* act_u = act_g + (size_t) M * (size_t) gate.K;
    float* scale_g = sc.inv_in;
    float* scale_u = sc.inv_in + M;
    volta_activate(gate, x, x_bf16, norm_w, eps, gate.suh, act_g, scale_g, M, st);
    volta_activate(up, x, x_bf16, norm_w, eps, up.suh, act_u, scale_u, M, st);
    const int F = (int) gate.rows;
    const size_t out_cap = volta_out_bytes();
    size_t full_need = 2u * (size_t) M * (size_t) F * sizeof(float);
    int strip_rows = F;
    if (full_need > out_cap) {
        const size_t per_row = 2u * (size_t) M * sizeof(float);
        int nstrips = (int) ((full_need + out_cap - 1) / out_cap);
        for (;; ++nstrips) {
            int sr = (F + nstrips - 1) / nstrips;
            sr = (sr + 127) / 128 * 128;
            if ((size_t) sr * per_row <= out_cap) { strip_rows = sr; break; }
        }
    }
    float* gbuf = (strip_rows >= 128) ? volta_outbuf(2u * (size_t) M * (size_t) std::min(strip_rows, F) * sizeof(float)) : nullptr;
    if (gbuf) {
        for (int f0 = 0; f0 < F; f0 += strip_rows) {
            const int strip = std::min(strip_rows, F - f0);
            float* ug = gbuf;
            float* uu = gbuf + (size_t) M * (size_t) strip;
            volta_gemm_rows(gate, act_g, ug, strip, M, f0, 0, strip, st);
            volta_gemm_rows(up, act_u, uu, strip, M, f0, 0, strip, st);
            bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                           st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv,
                           scale_g, scale_u);
            check_cuda("stq_prompt_volta_swiglu_strip");
        }
        return;
    }
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        volta_gemm_rows(gate, act_g, ug, strip, M, f0, 0, strip, st);
        volta_gemm_rows(up, act_u, uu, strip, M, f0, 0, strip, st);
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv,
                       scale_g, scale_u);
        check_cuda("stq_prompt_volta_swiglu_strip");
    }
}

void volta_rescale_down(const StqDenseMat& down, __half* hi, const float* block_inv, float* row_inv, int M,
                        cudaStream_t st) {
    bk::launch_pdl(stq_prompt_volta_rescale_kernel, dim3((unsigned) M), dim3(128), 0, st, hi, block_inv, row_inv,
                   (int) down.K, M);
    check_cuda("stq_prompt_volta_rescale");
}

void volta_down_gemm_out(const StqDenseMat& down, const float* row_inv, float* y, int64_t ld_y, int M,
                         const StqPromptScratch& sc, cudaStream_t st) {
    const __half* act = reinterpret_cast<const __half*>(sc.hi_down);
    volta_gemm_rows(down, act, y, ld_y, M, 0, 0, (int) down.rows, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0,
                   st, y, down.svh, ld_y, row_inv);
    check_cuda("stq_prompt_volta_down_out");
}

__device__ __forceinline__ void prompt_wmma_store_af(__half* sm, int g, int t, const uint32_t (&af)[4]) {
    reinterpret_cast<uint2*>(sm + (size_t) g * 16u)[t] = make_uint2(af[0], af[2]);
    reinterpret_cast<uint2*>(sm + (size_t) (g + 8) * 16u)[t] = make_uint2(af[1], af[3]);
}

template<class Policy>
__global__ void __launch_bounds__(128, 3) stq_prompt_gemm_fused_kernel(PromptGemmArgs a) {
    using namespace nvcuda;
    __shared__ uint32_t wsmem[4 * 64];                 // one hidx: 4 i-blocks x n u32
    alignas(32) __shared__ __half asmem[4][2][16][16]; // [i][row half][16][16] = 4 KiB
    alignas(32) __shared__ __half bsmem[128][64];      // 128 tokens x 4 K16 blocks = 16 KiB
    using LW = typename Policy::LW;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_tiles = a.strip_rows / 32;
    const int m = (int) blockIdx.x / n_tiles, block_n = (int) blockIdx.x % n_tiles;
    const int block_m = (int) blockIdx.y;
    const int n = Policy::rate_n(a), W = n >> 1;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int pb = (a.row0 >> 5) + block_n;
    const uint32_t* wbase = (m == 0 ? a.w0 : a.w1);
    const uint32_t* pair_tiles = wbase + (size_t) pb * (size_t) kt_n * (size_t) n;
    const LW lw = Policy::make(lane, n);
    const __half* hi_m = a.hi + (size_t) m * (size_t) a.M * (size_t) a.K;
    const float* inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.M;
    const int tok0 = 128 * block_m + 32 * warp;
    bk::pdl_wait();

    float rh[2][2][8] = {};
#pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int th = 0; th < 2; ++th) wmma::fill_fragment(acc[r][th], 0.0f);
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const int hidx = 2 * b + half;
            const uint4* src4 = reinterpret_cast<const uint4*>(pair_tiles + (size_t) (4 * hidx) * (size_t) n);
            uint4* dst4 = reinterpret_cast<uint4*>(wsmem);
            if (tid < n) dst4[tid] = __ldg(src4 + tid);
            {
                const int tok_blk = 128 * block_m + tid;
                const __half* srcb = hi_m + (size_t) tok_blk * (size_t) a.K + (size_t) (8 * b + 4 * half) * 16u;
                const uint4* gb = reinterpret_cast<const uint4*>(srcb);
                uint4* sb = reinterpret_cast<uint4*>(&bsmem[tid][0]);
#pragma unroll
                for (int j = 0; j < 8; ++j) sb[j] = __ldg(gb + j);
            }
            __syncthreads();
            {
                const int i = warp;
                const uint32_t* t0 = wsmem + i * n;
                const uint32_t* t1 = t0 + W;
                uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = t0[lw.idx[j]];
                Policy::frag(lw, w0, a, af0);
#pragma unroll
                for (int j = 0; j < LW::NW; ++j) w0[j] = t1[lw.idx[j]];
                Policy::frag(lw, w0, a, af1);
                prompt_wmma_store_af(&asmem[i][0][0][0], lane >> 2, lane & 3, af0);
                prompt_wmma_store_af(&asmem[i][1][0][0], lane >> 2, lane & 3, af1);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
                wmma::load_matrix_sync(fa0, &asmem[i][0][0][0], 16);
                wmma::load_matrix_sync(fa1, &asmem[i][1][0][0], 16);
                const int kb = 8 * b + 4 * half + i;
                (void) kb;
#pragma unroll
                for (int th = 0; th < 2; ++th) {
                    const int tcol = 32 * warp + 16 * th;
                    const __half* hb = &bsmem[tcol][i * 16];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, hb, 64);
                    wmma::mma_sync(acc[0][th], fa0, fb, acc[0][th]);
                    wmma::mma_sync(acc[1][th], fa1, fb, acc[1][th]);
                }
            }
            __syncthreads();
        }
        const float* inv_b = inv_m + (size_t) b * (size_t) a.M;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int th = 0; th < 2; ++th) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int tok = tok0 + 16 * th + prompt_wmma_c_col(lane, e);
                    const float sc = tok < a.M ? __ldg(inv_b + tok) : 0.0f;
                    rh[r][th][e] = fmaf(acc[r][th].x[e], sc, rh[r][th][e]);
                }
            }
        }
    }
    bk::pdl_launch_dependents();
    float* om = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int th = 0; th < 2; ++th) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int tok = tok0 + 16 * th + prompt_wmma_c_col(lane, e);
                if (tok < a.M) {
                    const int row = 32 * block_n + 16 * r + prompt_wmma_c_row(lane, e);
                    om[(size_t) tok * (size_t) a.ld_y + (size_t) row] = rh[r][th][e];
                }
            }
        }
    }
}

PromptGemmArgs make_prompt_args(const StqDenseMat& m0, const StqDenseMat* m1, const __half* hi, const float* inv,
                                float* out, int64_t ld_y, int M, int row0, int strip_rows) {
    const PairRow pr = pair_row(m0.rate_n);
    PromptGemmArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out;
    a.ld_y = ld_y;
    a.K = (int) m0.K;
    a.M = M;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    return a;
}

void run_swiglu_strips_fp16(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16,
                            const float* norm_w, float eps, int M, float* y_f32, uint16_t* act_h,
                            const uint16_t* down_suh, __half* down_hi, float* down_inv,
                            const StqPromptScratch& sc, cudaStream_t st) {
    if (basalt::volta::card()) {
        volta_run_swiglu_strips(gate, up, x, x_bf16, norm_w, eps, M, y_f32, act_h, down_suh, down_hi, down_inv,
                                sc, st);
        return;
    }
    __half* hi_in = reinterpret_cast<__half*>(sc.hi_in);
    if (norm_w) {
        bk::launch_pdl(stq_prompt_norm_fp16_in_kernel, dim3((unsigned) M), dim3(kNormThreads), 0, st,
                       static_cast<const float*>(x), norm_w, eps, gate.suh, up.suh, hi_in, sc.inv_in,
                       (int) gate.K, M);
        check_cuda("stq_prompt_norm_fp16_in");
    } else {
        bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) M), dim3(kHad), 0, st,
                       x, x_bf16, gate.suh, up.suh, hi_in, sc.inv_in, (int) gate.K, M);
        check_cuda("stq_prompt_in_gu");
    }
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += StqPromptScratch::kStripRows) {
        const int strip = std::min(StqPromptScratch::kStripRows, F - f0);
        float* ug = sc.u_gu;
        float* uu = sc.u_gu + (size_t) M * (size_t) strip;
        if (gate.rate_n == up.rate_n) {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, &up, hi_in, sc.inv_in, sc.u_gu, strip, M, f0, strip), st);
        } else {
            launch_prompt_gemm_t<false>(make_prompt_args(gate, nullptr, hi_in, sc.inv_in, ug, strip, M, f0, strip), st);
            launch_prompt_gemm_t<false>(make_prompt_args(up, nullptr, hi_in + (size_t) M * (size_t) gate.K,
                                                         sc.inv_in + (size_t) M * (size_t) (gate.K / kHad), uu, strip, M,
                                                         f0, strip),
                                        st);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) (strip / kHad), (unsigned) M), dim3(kHad), 0,
                       st, ug, uu, gate.svh, up.svh, f0, strip, F, M, y_f32, act_h, down_suh, down_hi, down_inv,
                       (const float*) nullptr, (const float*) nullptr);
        check_cuda("stq_prompt_swiglu_strip");
    }
}

}  // namespace

void stq_affine_transcode(const StqDenseMat& src, uint8_t* dst_base, int bits, void* stream) {
    if (!src.suh || !src.svh) throw std::invalid_argument("stq_affine_transcode: null matrix");
    if (!src.fast_codes && !src.trellis) throw std::invalid_argument("stq_affine_transcode: null trellis");
    if (bits != 3 && bits != 4) throw std::invalid_argument("stq_affine_transcode: bits must be 3 or 4");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqAffineLayout lay = stq_affine_layout(src.rows, src.K, bits);
    cudaMemcpyAsync(dst_base + lay.suh, src.suh, (size_t) src.K * 2u, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(dst_base + lay.svh, src.svh, (size_t) src.rows * 2u, cudaMemcpyDeviceToDevice, st);
    __half* wbuf = reinterpret_cast<__half*>(volta_wbuf());
    const size_t wbytes = volta_wbuf_bytes();
    int strip = (int) (wbytes / ((size_t) src.K * 2u));
    strip = (strip / 32) * 32;
    if (strip < 32) throw std::runtime_error("stq_affine_transcode: prompt weight buffer too small");
    if (strip > 1024) strip = 1024;
    for (int row0 = 0; row0 < (int) src.rows; row0 += strip) {
        const int sr = std::min(strip, (int) src.rows - row0);
        volta_dequant_strip(src, row0, sr, wbuf, st);
        stq_affine_encode_strip(wbuf, row0, sr, (int) src.K, bits, (int) src.rows,
                                dst_base + lay.codes, dst_base + lay.scales, st);
    }
    check_cuda("stq_affine_transcode");
}

bool stq_prompt_volta_preallocate() {
    if (!basalt::volta::card()) return true;
    try {
        (void) volta_wbuf();
        (void) volta_outbuf(volta_out_bytes());
        (void) volta_pipe();
        (void) volta_blas();
    } catch (const std::exception&) {
        (void) cudaGetLastError();
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

StqPromptMode stq_prompt_mode() {
    // V100 (sm_70) has no block-scaled MXFP8 tensor cores; the exact FP16->FP32 path runs there.
    if (basalt::volta::card()) return StqPromptMode::Fp16;
    return static_cast<StqPromptMode>(g_prompt_mode.load(std::memory_order_acquire));
}

void stq_set_prompt_mode(StqPromptMode mode) { g_prompt_mode.store((int) mode, std::memory_order_release); }

void stq_rms_norm_f32(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    if (width <= 0 || width > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_rms_norm_f32: width outside 1..8192");
    bk::launch_pdl(stq_rms_norm_f32_kernel, dim3((unsigned) rows), dim3(kNormThreads), 0,
                   static_cast<cudaStream_t>(stream), x, w, eps, width, out);
    check_cuda("stq_rms_norm_f32");
}

void stq_prompt_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int M,
                     const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(m, M, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const StqPromptMode mode = stq_prompt_mode();
    if (mode == StqPromptMode::Mxfp8All) {
        stq_prompt_mxfp8_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    if (basalt::volta::card() && mode == StqPromptMode::Fp16) {
        volta_prompt_gemm(m, x, x_bf16, y, ld_y, M, sc, st);
        return;
    }
    const bool use_wide = m.K > sc.max_e;
    if (use_wide && m.K > sc.max_f) throw std::invalid_argument("stq_prompt_gemm: K exceeds scratch");
    __half* hi = reinterpret_cast<__half*>(use_wide ? sc.hi_down : sc.hi_in);
    float* inv = use_wide ? sc.inv_down : sc.inv_in;
    bk::launch_pdl(stq_prompt_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) M), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, inv, (int) m.K, M);
    check_cuda("stq_prompt_in");
    const PromptGemmArgs args = make_prompt_args(m, nullptr, hi, inv, y, ld_y, M, 0, (int) m.rows);
    if (mode == StqPromptMode::Hybrid) launch_prompt_gemm_t<true>(args, st);
    else launch_prompt_gemm_t<false>(args, st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) M), dim3(kHad), 0, st, y,
                   m.svh, ld_y, (const float*) nullptr);
    check_cuda("stq_prompt_out_inplace");
}

void stq_prompt_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, float* y_f32,
                       uint16_t* act_h, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || gate.K > sc.max_e)
        throw std::invalid_argument("stq_prompt_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_swiglu(gate, up, x, x_bf16, y_f32, act_h, M, sc, st);
        return;
    }
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, y_f32, act_h, nullptr, nullptr, nullptr, sc, st);
}

void stq_prompt_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                    float* y, int64_t ld_y, int M, const StqPromptScratch& sc, void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f)
        throw std::invalid_argument("stq_prompt_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, x_bf16, nullptr, 0.f, y, ld_y, M, sc, st);
        return;
    }
    if (basalt::volta::card()) {
        run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh,
                               reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, sc, st);
        volta_rescale_down(down, reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, sc.inv_in, M, st);
        volta_down_gemm_out(down, sc.inv_in, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, x_bf16, nullptr, 0.f, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y, (const float*) nullptr);
    check_cuda("stq_prompt_down_out");
}

void stq_prompt_norm_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const float* x,
                         const float* norm_w, float eps, float* y, int64_t ld_y, int M, const StqPromptScratch& sc,
                         void* stream) {
    if (M <= 0) return;
    validate_prompt_mat(gate, M, sc);
    validate_prompt_mat(up, M, sc);
    validate_prompt_mat(down, M, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || gate.K > sc.max_e || down.K > sc.max_f ||
        gate.K > kNormHeld * kNormThreads)
        throw std::invalid_argument("stq_prompt_norm_mlp: shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (stq_prompt_mode() != StqPromptMode::Fp16) {
        stq_prompt_mxfp8_mlp(gate, up, down, x, false, norm_w, eps, y, ld_y, M, sc, st);
        return;
    }
    if (basalt::volta::card()) {
        run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh,
                               reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, sc, st);
        volta_rescale_down(down, reinterpret_cast<__half*>(sc.hi_down), sc.inv_down, sc.inv_in, M, st);
        volta_down_gemm_out(down, sc.inv_in, y, ld_y, M, sc, st);
        return;
    }
    __half* hi_down = reinterpret_cast<__half*>(sc.hi_down);
    run_swiglu_strips_fp16(gate, up, x, false, norm_w, eps, M, nullptr, nullptr, down.suh, hi_down, sc.inv_down, sc, st);
    launch_prompt_gemm_t<false>(make_prompt_args(down, nullptr, hi_down, sc.inv_down, y, ld_y, M, 0, (int) down.rows), st);
    bk::launch_pdl(stq_prompt_out_inplace_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) M), dim3(kHad), 0, st,
                   y, down.svh, ld_y, (const float*) nullptr);
    check_cuda("stq_prompt_norm_down_out");
}

}  // namespace basalt::models::museglimmer
