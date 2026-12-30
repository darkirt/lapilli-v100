// src/kernels/cuda/window_gemm_v70.cu - (Lapilli, V100) window_gemm.hpp's Format::Q8Cols: a decode window's products on a card
// without bf16 multiplies nor int8 tensor cores.  One launch takes every matrix of the call: a block its rows of one matrix, a
// lane a chain of a row (CH of them), a whole K block of 32 values a step (two 16-byte loads of codes, an fp16 scale, dp4a: the
// integer dot is exact, and needs no shuffle), four steps' weights on their way at any time.  A block rounds the window's bf16
// rows to int8 itself, each 32 values by their own scale, into its shared memory, while its first weights are on their way (a
// kernel of its own for it took five microseconds before every product).  A row's sums are its own, in an order that depends on
// the call's matrices only: the bits of a row in a window are those of the row alone.
#include "window_gemm_v70.hpp"

#include <cuda_fp8.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/weight_load.cuh"
#include "basalt/log.hpp"

namespace basalt::kernels::wgemm::v70 {
namespace {

constexpr int kCols = 8;                  // the columns of a launch, if its block's shared memory holds them
constexpr int kAhead = 4;                 // the steps whose weights are loaded ahead
constexpr size_t kSmemMost = 96 * 1024;   // a block's shared memory, opted in

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "window gemm (V100): %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
[[noreturn]] void refuse(const char* what, const Call& c) {
    basalt::log::error("basalt", "window gemm (V100): %s (%lld x %lld)", what, (long long) c.m[0].rows, (long long) c.K);
    std::exit(1);
}

__device__ __forceinline__ float bf16_of(uint32_t low16) { return __uint_as_float(low16 << 16); }

struct Seg {
    const uint8_t* w;          // int8 codes [rows][K]
    const __half* sc;          // their scales [K / 32][ld_sc]
    const float* scale;        // the matrix's scalar, or a row's
    const float* row_scales;
    float* y;
    uint16_t* y16;
    int64_t ld_y;
    int rows, ld_sc, end;      // end: the blocks of the matrices up to this one
};
struct Args {
    Seg seg[kMaxMatrices];
    const uint16_t* act;       // the group's rows [NC][K], bf16
    const __half* act_h;       // (WMMA path) the same rows as fp16, [16][K]
    int K, epi, T;
};
template <class T>
__device__ __forceinline__ T of(const Args& a, int s, T Seg::*m) {
    return s == 0 ? a.seg[0].*m : s == 1 ? a.seg[1].*m : a.seg[2].*m;
}

template <int NC, int WARPS, int CH>
__global__ void __launch_bounds__(WARPS * 32) q8_cols_kernel(const Args a) {
    extern __shared__ __align__(16) char smem[];
    constexpr int kRowsPerWarp = 32 / CH;
    const int tid = (int) threadIdx.x, lane = tid & 31, ch = lane & (CH - 1), bx = (int) blockIdx.x;
    const int K = a.K, nb = K / 32, steps = (nb + CH - 1) / CH, mine = (nb - 1 - ch) / CH + 1;   // the chain's blocks
    int4* const xs = reinterpret_cast<int4*>(smem);                                      // [steps][NC][CH chains] 32 codes
    float* const xd = reinterpret_cast<float*>(smem + (size_t) NC * steps * CH * 32);    // [steps][NC][CH chains]
    const int s = bx < a.seg[0].end ? 0 : bx < a.seg[1].end ? 1 : 2;
    const int first = s == 0 ? 0 : s == 1 ? a.seg[0].end : a.seg[1].end;
    const int rows = of(a, s, &Seg::rows), ld_sc = of(a, s, &Seg::ld_sc);
    const int row = (bx - first) * (WARPS * kRowsPerWarp) + (tid >> 5) * kRowsPerWarp + lane / CH;
    const bool valid = row < rows;
    const int r = valid ? row : rows - 1;
    const int4* wc = reinterpret_cast<const int4*>(of(a, s, &Seg::w) + (size_t) r * K) + 2 * ch;   // a step: 2 CH of them
    const __half* ws = of(a, s, &Seg::sc) + (size_t) ch * ld_sc + r;                                // a step: CH ld_sc
    const size_t sstep = (size_t) CH * ld_sc;
    int4 q0[kAhead], q1[kAhead];
    __half qd[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
        const int tj = min(j, mine - 1);
        q0[j] = basalt::volta::ldg_weight(wc + 2 * CH * tj);
        q1[j] = basalt::volta::ldg_weight(wc + 2 * CH * tj + 1);
        qd[j] = __ldg(ws + sstep * tj);
    }
    {   // the activations: 8 values of a K block a lane, four lanes a block, four blocks' loads at a time.  d = the largest / 127,
        // codes rounded to nearest (in the low bits of the value plus 1.5 2^23)
        const int q = lane & 3, blocks = NC * (K / 32);
        const unsigned four = 0xfu << (lane & ~3);
        constexpr int kStride = WARPS * 8, kAtOnce = 4;
        for (int g0 = tid >> 2; g0 < blocks; g0 += kAtOnce * kStride) {
            uint4 u[kAtOnce];
#pragma unroll
            for (int j = 0; j < kAtOnce; ++j) {
                const int g = min(g0 + j * kStride, blocks - 1);
                u[j] = __ldg(reinterpret_cast<const uint4*>(a.act + (size_t) (g % NC) * K + (size_t) (g / NC) * 32) + q);
            }
#pragma unroll
            for (int j = 0; j < kAtOnce; ++j) {
                const int g = g0 + j * kStride;
                if (g >= blocks) break;
                const float x0 = bf16_of(u[j].x & 0xffffu), x1 = bf16_of(u[j].x >> 16), x2 = bf16_of(u[j].y & 0xffffu), x3 = bf16_of(u[j].y >> 16);
                const float x4 = bf16_of(u[j].z & 0xffffu), x5 = bf16_of(u[j].z >> 16), x6 = bf16_of(u[j].w & 0xffffu), x7 = bf16_of(u[j].w >> 16);
                float amax = fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                                   fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
                amax = fmaxf(amax, __shfl_xor_sync(four, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(four, amax, 2));
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                const auto code = [&](float x) { return __float_as_uint(fmaf(x, id, 12582912.0f)); };
                const uint32_t lo = __byte_perm(__byte_perm(code(x0), code(x1), 0x0040), __byte_perm(code(x2), code(x3), 0x0040), 0x5410);
                const uint32_t hi = __byte_perm(__byte_perm(code(x4), code(x5), 0x0040), __byte_perm(code(x6), code(x7), 0x0040), 0x5410);
                const int b = g / NC, at = (b / CH * NC + g % NC) * CH + b % CH;
                reinterpret_cast<int2*>(xs + 2 * at)[q] = make_int2((int) lo, (int) hi);
                if (q == 0) xd[at] = amax * (1.0f / 127.0f);
            }
        }
    }
    __syncthreads();
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 1
    for (int t0 = 0; t0 < steps; t0 += kAhead) {
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            const int t = t0 + j;
            if (t >= mine) break;
            const int4 w0 = q0[j], w1 = q1[j];
            const float dw = __half2float(qd[j]);
            const int tn = min(t + kAhead, mine - 1);   // the last steps load the last one again: no branch
            q0[j] = basalt::volta::ldg_weight(wc + 2 * CH * tn);
            q1[j] = basalt::volta::ldg_weight(wc + 2 * CH * tn + 1);
            qd[j] = __ldg(ws + sstep * tn);
            const int4* xl = xs + (size_t) (t * NC * CH + ch) * 2;
            const float* dl = xd + t * NC * CH + ch;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 x0 = xl[2 * CH * c], x1 = xl[2 * CH * c + 1];
                int v = DP4A(w0.x, x0.x, 0);
                v = DP4A(w0.y, x0.y, v);
                v = DP4A(w0.z, x0.z, v);
                v = DP4A(w0.w, x0.w, v);
                v = DP4A(w1.x, x1.x, v);
                v = DP4A(w1.y, x1.y, v);
                v = DP4A(w1.z, x1.z, v);
                v = DP4A(w1.w, x1.w, v);
                acc[c] = fmaf(__fmul_rn(dw, dl[CH * c]), (float) v, acc[c]);
            }
        }
    }
    const float* row_scales = of(a, s, &Seg::row_scales);
    const float* scale = of(a, s, &Seg::scale);
    const float f = row_scales ? row_scales[r] : scale ? *scale : 1.0f;
    const int64_t ld_y = of(a, s, &Seg::ld_y);
    float* const y = of(a, s, &Seg::y);
    uint16_t* const y16 = of(a, s, &Seg::y16);
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // the chains by pairs, the pairs by pairs, at the row's lane 0
        float sum = acc[c];
#pragma unroll
        for (int o = 1; o < CH; o <<= 1) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, o));
        if (!valid || ch != 0) continue;
        const float v = __fmul_rn(f, sum);
        const size_t o = (size_t) c * (size_t) ld_y + (size_t) row;
        if (a.epi == (int) Epilogue::Store) y[o] = v;
        else if (a.epi == (int) Epilogue::Add) y[o] += v;
        else y16[o] = __bfloat16_as_ushort(__float2bfloat16_rn(bf16_of(y16[o]) + v));   // AddBf16: the add in fp32, rounded once
    }
}

// The plan of a call, by its rows and nothing else (the chains are the order of its sums): 64 rows a block, whose warps share the
// block's activations, four chains a row; a product of few rows, whose blocks are too few for the card, in blocks of 16 rows
// of eight chains, half as many steps a row.  On a V100, us, one column and seven, the first / the second: [2048 + 2048 + 4096 x
// 2816] 37 / 37 and 43 / 58, [2816 x 2176] 13 / 12 and 18 / 22, [1024 x 4096] 17 / 11 and 25 / 20, [1024 x 5632] 25 / 16 and
// 35 / 27.
struct Plan {
    int warps, chains;
};
constexpr int kFewRows = 2048;
constexpr Plan kMany{8, 4}, kFew{4, 8};

using Fn = void (*)(const Args);
template <int W, int CH, int... N>
Fn pick(int nc, std::integer_sequence<int, N...>) {
    static const Fn t[] = {q8_cols_kernel<N + 1, W, CH>...};
    return t[nc - 1];
}
Fn kernel_for(int nc, bool few) {
    using Cols = std::make_integer_sequence<int, kCols>;
    return few ? pick<kFew.warps, kFew.chains>(nc, Cols{}) : pick<kMany.warps, kMany.chains>(nc, Cols{});
}

// the kernels' shared-memory opt-in, once a device
void raise_smem(const Call& c) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (raised[dev & 63].load(std::memory_order_acquire)) return;
    for (int n = 1; n <= kCols; ++n)
        for (bool few : {false, true})
            if (cudaFuncSetAttribute((const void*) kernel_for(n, few), cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemMost) != cudaSuccess)
                refuse("the shared-memory opt-in", c);
    raised[dev & 63].store(true, std::memory_order_release);
}
std::atomic<int> forced{0};

__device__ __forceinline__ float nvfp4_e2m1(int c) {
    static const float t[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
    return t[c & 15];
}

__device__ __forceinline__ float nvfp4_fp8(uint8_t sb) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3)));
}

__global__ void nvfp4_planes_to_q8cols_v70_kernel(const uint8_t* __restrict__ planes, const uint8_t* __restrict__ scale_plane,
                                                  int64_t rows, int64_t K, uint8_t* __restrict__ out_codes,
                                                  __half* __restrict__ out_scales, int64_t ld) {
    __shared__ __half s_tile[8][32];
    const int64_t nb = K / 32;
    const int64_t row0 = (int64_t) blockIdx.y * 32;
    const int64_t b0 = (int64_t) blockIdx.x * 8;
    const int tid = (int) threadIdx.x;
    const int rloc = tid >> 3, bloc = tid & 7;
    const int64_t r = row0 + rloc, b = b0 + bloc;
    float d = 0.f;
    if (r < rows && b < nb) {
        const uint4 cw = __ldg(reinterpret_cast<const uint4*>(planes + (size_t) r * (size_t) (K / 2) + (size_t) b * 16));
        const uint8_t* sp = scale_plane + nvfp4p::scale_index(r, 2 * b, K);
        const float g0 = nvfp4_fp8(sp[0]), g1 = nvfp4_fp8(sp[1]);
        const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
        float vals[32];
        float amax = 0.f;
#pragma unroll
        for (int qi = 0; qi < 4; ++qi) {
            const uint32_t w = words[qi];
            const float gs = qi < 2 ? g0 : g1;
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint8_t byte = (uint8_t) (w >> (8 * bi));
                const int j = 8 * qi + 2 * bi;
                const float v0 = nvfp4_e2m1((int) (byte & 15u)) * gs;
                const float v1 = nvfp4_e2m1((int) (byte >> 4)) * gs;
                vals[j] = v0;
                vals[j + 1] = v1;
                amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        }
        d = amax / 127.f;
        const float id = d > 0.f ? 1.f / d : 0.f;
        s_tile[bloc][rloc] = __float2half(d);
        auto pack4 = [&](int j) -> uint32_t {
            const uint32_t a = (uint32_t) (uint8_t) (int8_t) roundf(vals[j] * id);
            const uint32_t c = (uint32_t) (uint8_t) (int8_t) roundf(vals[j + 1] * id);
            const uint32_t e = (uint32_t) (uint8_t) (int8_t) roundf(vals[j + 2] * id);
            const uint32_t g = (uint32_t) (uint8_t) (int8_t) roundf(vals[j + 3] * id);
            return a | (c << 8) | (e << 16) | (g << 24);
        };
        uint4* dst = reinterpret_cast<uint4*>(out_codes + (size_t) r * (size_t) K + (size_t) b * 32);
        dst[0] = make_uint4(pack4(0), pack4(4), pack4(8), pack4(12));
        dst[1] = make_uint4(pack4(16), pack4(20), pack4(24), pack4(28));
    } else {
        s_tile[bloc][rloc] = __float2half(0.f);
    }
    __syncthreads();
    const int rr = tid & 31, bb = tid >> 5;
    const int64_t rg = row0 + rr, bg = b0 + bb;
    if (rg < rows && bg < nb) out_scales[(size_t) bg * (size_t) ld + (size_t) rg] = s_tile[bb][rr];
}

uint8_t* g_nvfp4_scratch = nullptr;
size_t g_nvfp4_scratch_bytes = 0;
__half* g_act_half = nullptr;
size_t g_act_half_cap = 0;   // halves, 16 rows x K
void ensure_act_half(size_t halves) {
    if (halves <= g_act_half_cap) return;
    const size_t alloc = (halves + 1023u) & ~(size_t) 1023u;
    if (g_act_half) { cudaFree(g_act_half); g_act_half = nullptr; g_act_half_cap = 0; }
    if (cudaMalloc((void**) &g_act_half, alloc * sizeof(__half)) != cudaSuccess)
        throw std::runtime_error("window_gemm v70: cannot allocate activation scratch");
    g_act_half_cap = alloc;
}

// (Lapilli, V100) Q8Cols window products on the fp16 tensor cores: convert the bf16 rows once to fp16 (exact for normal
// values) and multiply int8 codes times fp16 scales into fp16 A tiles. Each warp keeps 16 output rows for all T <= 16
// columns, so every weight byte is read once per call (the dp4a path reread them for each 8-column group).
__global__ void __launch_bounds__(128, 6) q8_cols_wmma_kernel(const Args a) {
    using namespace nvcuda;
    constexpr int kWarps = 4, kLd = 136;
    __shared__ __align__(32) __half As[kWarps][16][kLd];
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int s = (int) blockIdx.y;
    const Seg& sg = a.seg[s];
    const int64_t row0 = ((int64_t) blockIdx.x * kWarps + warp) * 16;
    if (row0 >= sg.rows) return;
    const int K = a.K, T = a.T;
    const int lrow = lane >> 3, lcol = lane & 7;   // 4 rows x 8 x 16B = 4 full 128B lines per load
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll 1
    for (int kb = 0; kb < K; kb += 128) {
        const int64_t rbase = row0 + lrow;
        uint4 cw[4];
        __half sc[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int64_t r = rbase + 4 * g;
            if (r < sg.rows) {
                cw[g] = basalt::volta::ldg_weight(reinterpret_cast<const uint4*>(
                    sg.w + (size_t) r * (size_t) K + (size_t) kb + (size_t) lcol * 16));
                sc[g] = __ldg(sg.sc + (size_t) ((kb >> 5) + (lcol >> 1)) * (size_t) sg.ld_sc + (size_t) r);
            } else {
                cw[g] = make_uint4(0u, 0u, 0u, 0u);
                sc[g] = __float2half(0.0f);
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int rloc = lrow + 4 * g;
            const __half2 sc2 = __halves2half2(sc[g], sc[g]);
            uint32_t out[8];
            const uint32_t words[4] = {cw[g].x, cw[g].y, cw[g].z, cw[g].w};
            // Bit-exact int8 -> fp16x2 (PRMT + HSUB2 + HMUL2, zero I2F/F2F): 0x6400 | (b ^ 0x80) is 1024 + b,
            // subtract 1152.0 (0x6480) and scale by the group's fp16 scale.
            const uint32_t c1152 = 0x64806480u;
            const __half2 csub = *reinterpret_cast<const __half2*>(&c1152);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t u = words[w] ^ 0x80808080u;
                const uint32_t lo = __byte_perm(u, 0x64646464u, 0x4140);
                const uint32_t hi = __byte_perm(u, 0x64646464u, 0x4342);
                const __half2 h0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&lo), csub), sc2);
                const __half2 h1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&hi), csub), sc2);
                out[2 * w + 0] = *reinterpret_cast<const uint32_t*>(&h0);
                out[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&h1);
            }
            uint4* dst = reinterpret_cast<uint4*>(&As[warp][rloc][lcol * 16]);
            dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
            dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
        }
        __syncwarp();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &As[warp][0][kt * 16], kLd);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, a.act_h + (size_t) ((kb >> 4) + kt) * 256u, 16);
            wmma::mma_sync(acc, fa, fb, acc);
        }
    }
    auto c_row = [](int l, int e) {
        return (l & 1) + 8 * ((l >> 2) & 1) + 4 * ((l >> 4) & 1) + (e & 2);
    };
    auto c_col = [](int l, int e) { return 8 * ((l >> 3) & 1) + 4 * (e >> 2) + (l & 2) + (e & 1); };
    const float fbase = sg.row_scales ? 0.0f : sg.scale ? *sg.scale : 1.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int64_t rr = row0 + c_row(lane, e);
        const int t = c_col(lane, e);
        if (rr >= sg.rows || t >= T) continue;
        const float f = sg.row_scales ? sg.row_scales[rr] : fbase;
        const float v = acc.x[e] * f;
        const size_t o = (size_t) t * (size_t) sg.ld_y + (size_t) rr;
        if (a.epi == (int) Epilogue::Store) sg.y[o] = v;
        else if (a.epi == (int) Epilogue::Add) sg.y[o] += v;
        else if (sg.y16) {
            const float old = __uint_as_float((uint32_t) sg.y16[o] << 16);
            sg.y16[o] = __bfloat16_as_ushort(__float2bfloat16_rn(old + v));
        }
    }
}

__global__ void bf16_rows_to_half_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int T, int K) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) K * 16u) return;
    const size_t tile = idx >> 8, rem = idx & 255u;
    const int t = (int) (rem >> 4), kin = (int) (rem & 15u);
    const size_t col = tile * 16u + (size_t) kin;
    const size_t si = (size_t) t * (size_t) K + col;
    dst[idx] = t < T ? __float2half_rn(__uint_as_float((uint32_t) src[si] << 16)) : __float2half(0.0f);
}

// (Lapilli, V100) Format::Nvfp4Direct: NVFP4 planes transcoded once (at load) into the direct HMMA.884 layout:
// codes[group][chunk][sub][lane][16 B], scales[group][chunk][sub][lane][2 B] (UE4M3, two 16-value groups of the sub).
// rows % 8 == 0, K % 512 == 0; lane = (qp << 2) | (ab & 3) | ((ab >> 2) << 4), qp = K128 class in the chunk, ab = row in
// the 8-row group. The bytes are the plane bytes (codes rows*K/2, then scales rows*K/16).
constexpr int kDirectSubBytes = 16;

__device__ __forceinline__ int direct_lane_of(int qp, int ab) {
    return (qp << 2) | (ab & 3) | ((ab >> 2) << 4);
}
__device__ __forceinline__ int direct_qp_of(int lane) { return (lane >> 2) & 3; }
__device__ __forceinline__ int direct_ab_of(int lane) { return (lane & 3) + 4 * (lane >> 4); }

__global__ void __launch_bounds__(128) nvfp4_planes_to_direct_kernel(const uint8_t* __restrict__ planes, int rows, int K,
                                                                     uint8_t* __restrict__ out_codes,
                                                                     uint8_t* __restrict__ out_scales) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int task = (int) blockIdx.x * 4 + warp;
    const int nchunks = K / 512, ngroups = rows / 8;
    if (task >= ngroups * nchunks) return;
    const int group = task / nchunks, chunk = task - group * nchunks;
    const int qp = direct_qp_of(lane), ab = direct_ab_of(lane);
    const int row = group * 8 + ab;
    const uint8_t* src_codes = planes + (size_t) row * (size_t) (K / 2);
    const uint8_t* src_scales = planes + nvfp4p::scale_offset(rows, K);
    const size_t base = (size_t) task * 4u * 32u;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint4* sp = reinterpret_cast<const uint4*>(src_codes + (size_t) chunk * 256u + (size_t) qp * 64u +
                                                         (size_t) sub * 16u);
        *reinterpret_cast<uint4*>(out_codes + (base + (size_t) sub * 32u + (size_t) lane) * 16u) = *sp;
        const int g = chunk * 32 + qp * 8 + sub * 2;
        const uint16_t sb = (uint16_t) src_scales[nvfp4p::scale_index(row, g, K)] |
                            ((uint16_t) src_scales[nvfp4p::scale_index(row, g + 1, K)] << 8);
        *reinterpret_cast<uint16_t*>(out_scales + (base + (size_t) sub * 32u + (size_t) lane) * 2u) = sb;
    }
}

struct Nvfp4DirectArgs {
    const uint8_t* codes;
    const uint8_t* scales;
    const __half* act_h;    // [K / 16][16 tokens][16 values]
    float* y;
    uint16_t* y16;
    const float* scale;
    const float* row_scales;
    int rows, K, T, epi;
    int64_t ld_y;
};

__device__ __forceinline__ __half2 e4m3_pair_half2(uint8_t b) {
    const __half h = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) b, __NV_E4M3));
    return __halves2half2(h, h);
}

// Direct layout -> bf16 rows for the prompt path's cuBLAS products, the same values and rounding as nvfp4p::to_bf16:
// one thread per 16-value group, 8-byte codes and one scale byte from their direct lane slots, 16 bf16 values out.
__global__ void __launch_bounds__(256) nvfp4_direct_to_bf16_kernel(const uint8_t* __restrict__ direct, int rows, int K,
                                                                  uint16_t* __restrict__ dst) {
    const int64_t ng = K / 16;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * ng) return;
    const int r = (int) (i / ng), g = (int) (i - (int64_t) r * ng);
    const int group = r >> 3, ab = r & 7;
    const int chunk = g >> 5, in = g - (chunk << 5);
    const int qp = in >> 3, rem = in & 7, sub = rem >> 1, half = rem & 1;
    const int lane = direct_lane_of(qp, ab);
    const size_t task = (size_t) group * (size_t) (K / 512) + (size_t) chunk;
    const size_t slot = task * 4u * 32u + (size_t) sub * 32u + (size_t) lane;
    const uint2 c = *reinterpret_cast<const uint2*>(direct + slot * 16u + (size_t) half * 8u);
    const uint8_t sb = direct[(size_t) rows * (size_t) (K / 2) + slot * 2u + (size_t) half];
    const __half sh = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) sb, __NV_E4M3));
    const float s = __half2float(sh);
    const unsigned w[2] = {c.x, c.y};
    unsigned out[8];
    constexpr float kE2m1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned q = (w[j >> 2] >> (8 * (j & 3))) & 0xffu;
        const float lo = (q & 8u ? -1.f : 1.f) * kE2m1[q & 7u] * s;
        const float hi = (q & 128u ? -1.f : 1.f) * kE2m1[(q >> 4) & 7u] * s;
        const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
        out[j] = *reinterpret_cast<const unsigned*>(&v);
    }
    uint4* d = reinterpret_cast<uint4*>(dst + (size_t) r * (size_t) K + (size_t) g * 16u);
    d[0] = make_uint4(out[0], out[1], out[2], out[3]);
    d[1] = make_uint4(out[4], out[5], out[6], out[7]);
}

__device__ __forceinline__ uint32_t nvfp4_direct_pair_scaled(uint32_t byte, __half2 sc2) {
    const uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    const uint32_t bits = __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
    const __half2 h = *reinterpret_cast<const __half2*>(&bits);
    const __half2 o = __hmul2(h, sc2);
    return *reinterpret_cast<const uint32_t*>(&o);
}

// Direct HMMA.884 head products: 4 warps per block, each warp one 8-row group; lane qp owns the qp-th K128 block of
// its row's chunk, sub 0..3 each 32 values (16 B codes, two UE4M3 scales); the four qp products are combined with a
// fixed xor order. Each subchunk load is coalesced 512 B; scales 64 B.
template<int NT>
__global__ void __launch_bounds__(128, 6) nvfp4_direct_hmma884_kernel(Nvfp4DirectArgs a) {
    using namespace basalt::kernels;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = (int) blockIdx.x * 4 + warp;
    const int ngroups = a.rows >> 3;
    if (group >= ngroups) return;
    const int rowbase = group * 8;
    const int qp = direct_qp_of(lane), ab = direct_ab_of(lane);
    const int row = rowbase + ab;
    const int nchunks = a.K >> 9;
    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;
    auto load_b_tile = [&](int k16, uint4 (&B0)[NT], uint4 (&B1)[NT]) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = t * 8 + ab;
            const uint4* bp = reinterpret_cast<const uint4*>(a.act_h + ((size_t) k16 * 16u + (size_t) tok) * 16u);
            B0[t] = __ldg(bp);
            B1[t] = __ldg(bp + 1);
        }
    };
    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const int kb = chunk * 4 + qp;
        const size_t task = (size_t) group * (size_t) nchunks + (size_t) chunk;
        const size_t cbase = (task * 4u * 32u + (size_t) lane) * 16u;
        const size_t sbase = (task * 4u * 32u + (size_t) lane) * 2u;
        uint4 cw = basalt::volta::ldg_weight(reinterpret_cast<const uint4*>(a.codes + cbase));
        uint16_t scw = __ldg(reinterpret_cast<const unsigned short*>(a.scales + sbase));
#pragma unroll 2
        for (int sub = 0; sub < 4; ++sub) {
            uint4 cw_next;
            uint16_t sc_next = 0;
            if (sub < 3) {
                cw_next = basalt::volta::ldg_weight(
                    reinterpret_cast<const uint4*>(a.codes + cbase + (size_t) (sub + 1) * 32u * 16u));
                sc_next = __ldg(reinterpret_cast<const unsigned short*>(a.scales + sbase + (size_t) (sub + 1) * 32u * 2u));
            }
            const __half2 sc0 = e4m3_pair_half2((uint8_t) (scw & 0xffu));
            const __half2 sc1 = e4m3_pair_half2((uint8_t) (scw >> 8));
            const uint32_t ws[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint4 B0[NT], B1[NT];
                load_b_tile(kb * 8 + sub * 2 + g, B0, B1);
                const __half2 scg = g == 0 ? sc0 : sc1;
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t wv = ws[2 * g + (q4 >> 1)];
                    const uint32_t two = (wv >> ((q4 & 1) * 16)) & 0xffffu;
                    const uint32_t a0 = nvfp4_direct_pair_scaled(two & 0xffu, scg);
                    const uint32_t a1 = nvfp4_direct_pair_scaled((two >> 8) & 0xffu, scg);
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
            if (sub < 3) { cw = cw_next; scw = sc_next; }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 4);
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 8);
        }
    if (qp != 0) return;
    const float fbase = a.scale ? __ldg(a.scale) : 1.0f;
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int orow = rowbase + mma884_c_row(lane, e);
            const int tok = t * 8 + mma884_c_col(lane, e);
            if (tok >= a.T) continue;
            const float f = a.row_scales ? __ldg(a.row_scales + orow) : fbase;
            const float v = acc[t][e] * f;
            const size_t o = (size_t) tok * (size_t) a.ld_y + (size_t) orow;
            if (a.epi == (int) Epilogue::Store) a.y[o] = v;
            else if (a.epi == (int) Epilogue::Add) a.y[o] += v;
            else if (a.y16) {
                const float old = __uint_as_float((uint32_t) a.y16[o] << 16);
                a.y16[o] = __bfloat16_as_ushort(__float2bfloat16_rn(old + v));
            }
        }
}

struct Nvfp4WmmaArgs {
    const uint8_t* codes;
    const uint8_t* scales;
    const __half* act_h;
    int64_t rows;
    int K, T, epi;
    const float* scale;
    const float* row_scales;
    float* y;
    uint16_t* y16;
    int64_t ld_y;
};

// E2M1 nibble pair -> fp16x2 bits with one byte permute: every positive half has low byte 0 and high byte from
// {00,38,3C,3E,40,42,44,46}; __byte_perm puts each nibble's byte into its half's high byte (byte1 / byte3), then the
// two sign bits are OR'ed in. No shared-memory LUT (the byte-indexed gather was bank-conflict bound on Volta).
__device__ __forceinline__ uint32_t nvfp4_e2m1_pair_bits(uint32_t byte) {
    const uint32_t sel = ((byte & 7u) << 4) | (((byte >> 4) & 7u) << 12);
    const uint32_t bits = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    return bits | ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
}

// Direct NVFP4 planes -> fp16 WMMA products: decode each 16-byte code chunk straight from the planes, no intermediate
// Q8Cols matrix. Each warp keeps 16 output rows and all T <= 16 columns; one 128-K block is 4 full 128B lines per load.
__global__ void __launch_bounds__(128) nvfp4_cols_wmma_kernel(const Nvfp4WmmaArgs a) {
    using namespace nvcuda;
    constexpr int kWarps = 4, kLd = 136;
    __shared__ __align__(32) __half As[kWarps][16][kLd];
    __shared__ float Part[kWarps][16][16];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int64_t row0 = (int64_t) blockIdx.x * 16;
    const int K = a.K, T = a.T;
    const int lrow = lane >> 2, lcol = lane & 3;   // 8 rows x 4 lanes x 16B = 8 x 64B per load
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    const int nkb = K / 128;
    const int kb_lo = (nkb * warp / 4) * 128, kb_hi = (nkb * (warp + 1) / 4) * 128;
    uint4 pfw[2];
    uint8_t pfs0[2], pfs1[2];
    auto load_kb = [&](int kb) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int rloc = 8 * g + lrow;
            const int64_t r = row0 + rloc;
            pfw[g] = make_uint4(0u, 0u, 0u, 0u);
            pfs0[g] = pfs1[g] = 0;
            if (r < a.rows) {
                pfw[g] = basalt::volta::ldg_weight(reinterpret_cast<const uint4*>(
                    a.codes + (size_t) r * (size_t) (K / 2) + (size_t) (kb / 2) + (size_t) lcol * 16));
                const int64_t grp = (int64_t) (kb >> 4) + 2 * lcol;
                pfs0[g] = __ldg(a.scales + nvfp4p::scale_index(r, grp, K));
                pfs1[g] = __ldg(a.scales + nvfp4p::scale_index(r, grp + 1, K));
            }
        }
    };
    if (kb_lo < kb_hi) load_kb(kb_lo);
#pragma unroll 1
    for (int kb = kb_lo; kb < kb_hi; kb += 128) {
        uint4 cwv[2];
        uint8_t sv0[2], sv1[2];
#pragma unroll
        for (int g = 0; g < 2; ++g) { cwv[g] = pfw[g]; sv0[g] = pfs0[g]; sv1[g] = pfs1[g]; }
        if (kb + 128 < kb_hi) load_kb(kb + 128);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int rloc = 8 * g + lrow;
            const uint4 cw = cwv[g];
            const uint8_t s0 = sv0[g], s1 = sv1[g];
            const __half2 sc0 = __halves2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) s0, __NV_E4M3)),
                                               __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) s0, __NV_E4M3)));
            const __half2 sc1 = __halves2half2(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) s1, __NV_E4M3)),
                                               __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) s1, __NV_E4M3)));
            uint32_t out[16];
            const uint32_t words[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const __half2 sc = w < 2 ? sc0 : sc1;
                const uint32_t v = words[w];
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t bits = nvfp4_e2m1_pair_bits((v >> (8 * b)) & 0xffu);
                    const __half2 h = *reinterpret_cast<const __half2*>(&bits);
                    const __half2 o = __hmul2(h, sc);
                    out[4 * w + b] = *reinterpret_cast<const uint32_t*>(&o);
                }
            }
            uint4* dst = reinterpret_cast<uint4*>(&As[warp][rloc][lcol * 32]);
            dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
            dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
            dst[2] = make_uint4(out[8], out[9], out[10], out[11]);
            dst[3] = make_uint4(out[12], out[13], out[14], out[15]);
        }
        __syncwarp();
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &As[warp][0][kt * 16], kLd);
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, a.act_h + (size_t) ((kb >> 4) + kt) * 256u, 16);
            wmma::mma_sync(acc, fa, fb, acc);
        }
    }
    auto c_row = [](int l, int e) { return (l & 1) + 8 * ((l >> 2) & 1) + 4 * ((l >> 4) & 1) + (e & 2); };
    auto c_col = [](int l, int e) { return 8 * ((l >> 3) & 1) + 4 * (e >> 2) + (l & 2) + (e & 1); };
#pragma unroll
    for (int e = 0; e < 8; ++e)
        Part[warp][c_row(lane, e)][c_col(lane, e)] = acc.x[e];
    __syncthreads();
    const float fbase = a.row_scales ? 0.0f : a.scale ? *a.scale : 1.0f;
    for (int idx = tid; idx < 256; idx += 128) {
        const int rloc = idx >> 4, t = idx & 15;
        const int64_t rr = row0 + rloc;
        if (rr >= a.rows || t >= T) continue;
        const float sum = Part[0][rloc][t] + Part[1][rloc][t] + Part[2][rloc][t] + Part[3][rloc][t];
        const float f = a.row_scales ? a.row_scales[rr] : fbase;
        const float v = sum * f;
        const size_t o = (size_t) t * (size_t) a.ld_y + (size_t) rr;
        if (a.epi == (int) Epilogue::Store) a.y[o] = v;
        else if (a.epi == (int) Epilogue::Add) a.y[o] += v;
        else if (a.y16) {
            const float old = __uint_as_float((uint32_t) a.y16[o] << 16);
            a.y16[o] = __bfloat16_as_ushort(__float2bfloat16_rn(old + v));
        }
    }
}

// (Lapilli, V100) Format::F16Direct: BF16 rows transcoded once into FP16 in the direct HMMA.884 layout:
// weights[group][chunk][sub][lane][64 B = 32 half], rows % 8 == 0, K % 512 == 0. The same bytes as BF16 rows.
__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t v) {
    const __half lo = __float2half_rn(__uint_as_float((v & 0xffffu) << 16));
    const __half hi = __float2half_rn(__uint_as_float(v & 0xffff0000u));
    const __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(128) bf16_to_f16_direct_kernel(const uint16_t* __restrict__ src, int rows, int K,
                                                                uint8_t* __restrict__ out) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int task = (int) blockIdx.x * 4 + warp;
    const int nchunks = K / 512, ngroups = rows / 8;
    if (task >= ngroups * nchunks) return;
    const int group = task / nchunks, chunk = task - group * nchunks;
    const int qp = direct_qp_of(lane), ab = direct_ab_of(lane);
    const int row = group * 8 + ab;
    const uint16_t* srow = src + (size_t) row * (size_t) K;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const uint4* sp = reinterpret_cast<const uint4*>(srow + (size_t) chunk * 512u + (size_t) qp * 128u +
                                                         (size_t) sub * 32u);
        const uint4 a = __ldg(sp), b = __ldg(sp + 1), c = __ldg(sp + 2), d = __ldg(sp + 3);
        const uint32_t in[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w,
                                 c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
        uint32_t o[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) o[i] = bf16x2_to_f16x2(in[i]);
        const size_t slot = ((size_t) (task * 4 + sub) * 32u + (size_t) lane) * 64u;
        uint4* dp = reinterpret_cast<uint4*>(out + slot);
        dp[0] = make_uint4(o[0], o[1], o[2], o[3]);
        dp[1] = make_uint4(o[4], o[5], o[6], o[7]);
        dp[2] = make_uint4(o[8], o[9], o[10], o[11]);
        dp[3] = make_uint4(o[12], o[13], o[14], o[15]);
    }
}

struct F16DirectArgs {
    const uint8_t* w;       // [group][chunk][sub][lane][64 B]
    const __half* act_h;    // [K / 16][16 tokens][16 values]
    float* y;
    const float* scale;
    int rows, K, T, epi;
    int64_t ld_y;
};

// DFlash 2's convolution projections (BF16 on the release): one block per 8-row group, its 4 warps split K in four
// fixed slices, the four partial 8 x T products added in shared memory. FP16 HMMA.884 instead of the emulated BF16.
template<int NT>
__global__ void __launch_bounds__(128) f16_direct_hmma884_kernel(F16DirectArgs a) {
    using namespace basalt::kernels;
    __shared__ float Part[4][8][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = (int) blockIdx.x;
    const int ngroups = a.rows >> 3;
    if (group >= ngroups) return;
    const int rowbase = group * 8;
    const int qp = direct_qp_of(lane), ab = direct_ab_of(lane);
    const int nchunks = a.K >> 9;
    const int chunk_lo = nchunks * warp / 4, chunk_hi = nchunks * (warp + 1) / 4;
    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[t][e] = 0.0f;
    auto load_b_tile = [&](int k16, uint4 (&B0)[NT], uint4 (&B1)[NT]) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = t * 8 + ab;
            const uint4* bp = reinterpret_cast<const uint4*>(a.act_h + ((size_t) k16 * 16u + (size_t) tok) * 16u);
            B0[t] = __ldg(bp);
            B1[t] = __ldg(bp + 1);
        }
    };
    for (int chunk = chunk_lo; chunk < chunk_hi; ++chunk) {
        const int kb = chunk * 4 + qp;
        const size_t task = (size_t) group * (size_t) nchunks + (size_t) chunk;
        const size_t base = (task * 4u * 32u + (size_t) lane) * 64u;
#pragma unroll 2
        for (int sub = 0; sub < 4; ++sub) {
            const uint4* wp = reinterpret_cast<const uint4*>(a.w + base + (size_t) sub * 32u * 64u);
            const uint4 c0 = basalt::volta::ldg_weight(wp), c1 = basalt::volta::ldg_weight(wp + 1);
            const uint4 c2 = basalt::volta::ldg_weight(wp + 2), c3 = basalt::volta::ldg_weight(wp + 3);
            const uint32_t ws[16] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w,
                                     c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                uint4 B0[NT], B1[NT];
                load_b_tile(kb * 8 + sub * 2 + g, B0, B1);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const uint32_t a0 = ws[g * 8 + q4 * 2], a1 = ws[g * 8 + q4 * 2 + 1];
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
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 4);
            acc[t][e] += __shfl_xor_sync(0xffffffffu, acc[t][e], 8);
        }
    if (qp == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = mma884_c_row(lane, e);
                const int tok = t * 8 + mma884_c_col(lane, e);
                if (tok < a.T) Part[warp][rr][tok] = acc[t][e];
            }
    }
    __syncthreads();
    const float fbase = a.scale ? __ldg(a.scale) : 1.0f;
    const int outn = 8 * a.T;
    for (int idx = tid; idx < outn; idx += 128) {
        const int r = idx / a.T, tok = idx - r * a.T;
        const float sum = (Part[0][r][tok] + Part[1][r][tok]) + (Part[2][r][tok] + Part[3][r][tok]);
        const size_t o = (size_t) tok * (size_t) a.ld_y + (size_t) (rowbase + r);
        if (a.epi == (int) Epilogue::Store) a.y[o] = sum * fbase;
        else a.y[o] += sum * fbase;
    }
}

void ensure_scratch(size_t bytes) {
    if (bytes <= g_nvfp4_scratch_bytes) return;
    if (g_nvfp4_scratch) { cudaFree(g_nvfp4_scratch); g_nvfp4_scratch = nullptr; g_nvfp4_scratch_bytes = 0; }
    const size_t alloc = (bytes + 255u) & ~(size_t) 255u;
    if (cudaMalloc((void**) &g_nvfp4_scratch, alloc) != cudaSuccess)
        throw std::runtime_error("window_gemm v70: cannot allocate NVFP4 Q8Cols scratch");
    g_nvfp4_scratch_bytes = alloc;
}

}  // namespace

void prepare_v70_nvfp4_scratch(size_t bytes) { ensure_scratch(bytes); (void) ensure_act_half(16u * 131072u); }

void gemm_nvfp4(const Call& c, const void* act, int T, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (c.n < 1 || c.n > kMaxMatrices) refuse("matrices", c);
    if (c.epi == Epilogue::SwiGLU || c.act_out) refuse("a SwiGLU product", c);
    size_t maxq = 0;
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows < 1 || m.rows % 128 || c.K % 128 || !m.w || ((uintptr_t) m.w & 15) != 0) refuse("a matrix", c);
        if (c.epi == Epilogue::AddBf16 ? !m.y16 : !m.y) refuse("no output", c);
        maxq = std::max(maxq, (size_t) q8_cols_bytes(m.rows, c.K));
    }
    if (T <= 16) {
        const int K = (int) c.K;
        ensure_act_half((size_t) 16 * (size_t) K);
        bf16_rows_to_half_kernel<<<(unsigned) ((K * 16 + 255) / 256), 256, 0, st>>>(
            static_cast<const uint16_t*>(act), g_act_half, T, K);
        check("bf16 rows to fp16 (nvfp4)");
        for (int i = 0; i < c.n; ++i) {
            const Matrix& m = c.m[i];
            Nvfp4WmmaArgs a{};
            a.codes = m.w;
            a.scales = m.scales ? m.scales : m.w + nvfp4p::scale_offset(m.rows, c.K);
            a.act_h = g_act_half;
            a.rows = m.rows;
            a.K = K;
            a.T = T;
            a.epi = (int) c.epi;
            a.scale = m.scale;
            a.row_scales = m.row_scales;
            a.y = m.y;
            a.y16 = m.y16;
            a.ld_y = m.ld_y;
            const unsigned blocks = (unsigned) ((m.rows + 15) / 16);
            nvfp4_cols_wmma_kernel<<<blocks, 128, 0, st>>>(a);
            check("the NVFP4 WMMA products");
        }
        return;
    }
    ensure_scratch(maxq);
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        const int64_t ld = q8_cols_ld(m.rows);
        const uint8_t* scale_plane = m.scales ? m.scales : m.w + nvfp4p::scale_offset(m.rows, c.K);
        const int64_t nb = c.K / 32;
        const dim3 cgrid((unsigned) ((nb + 7) / 8), (unsigned) ((m.rows + 31) / 32));
        nvfp4_planes_to_q8cols_v70_kernel<<<cgrid, 256, 0, st>>>(
            m.w, scale_plane, m.rows, c.K, g_nvfp4_scratch,
            reinterpret_cast<__half*>(g_nvfp4_scratch + (size_t) m.rows * (size_t) c.K), ld);
        check("nvfp4 -> q8cols");
        Call one{};
        one.fmt = Format::Q8Cols;
        one.K = c.K;
        one.epi = c.epi;
        one.n = 1;
        one.m[0] = m;
        one.m[0].w = g_nvfp4_scratch;
        one.m[0].scales = nullptr;
        gemm(one, act, T, stream);
    }
}

void transcode_nvfp4_direct(const void* planes, int64_t rows, int64_t K, void* out, void* stream) {
    if (rows <= 0 || K <= 0 || rows % 8 || K % 512)
        throw std::invalid_argument("window_gemm v70 nvfp4_planes_to_direct: shape mismatch");
    const int64_t tasks = (rows / 8) * (K / 512);
    auto* o = static_cast<uint8_t*>(out);
    nvfp4_planes_to_direct_kernel<<<(unsigned) ((tasks + 3) / 4), 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(planes), (int) rows, (int) K, o, o + (size_t) rows * (size_t) K / 2);
    check("NVFP4 planes -> direct layout");
}

void dequant_nvfp4_direct(const void* direct, int64_t rows, int64_t K, uint16_t* out, void* stream) {
    if (rows <= 0 || K <= 0 || rows % 8 || K % 512)
        throw std::invalid_argument("window_gemm v70 nvfp4_direct_to_bf16: shape mismatch");
    const int64_t n = rows * (K / 16);
    nvfp4_direct_to_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(direct), (int) rows, (int) K, out);
    check("NVFP4 direct layout -> bf16");
}

void transcode_bf16_to_f16_direct(const void* bf16, int64_t rows, int64_t K, void* out, void* stream) {
    if (rows <= 0 || K <= 0 || rows % 8 || K % 512)
        throw std::invalid_argument("window_gemm v70 bf16_to_f16_direct: shape mismatch");
    const int64_t tasks = (rows / 8) * (K / 512);
    bf16_to_f16_direct_kernel<<<(unsigned) ((tasks + 3) / 4), 128, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(bf16), (int) rows, (int) K, static_cast<uint8_t*>(out));
    check("BF16 rows -> F16 direct layout");
}

void gemm_f16_direct(const Call& c, const void* act, int T, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (c.n < 1 || c.n > kMaxMatrices) refuse("matrices", c);
    if (c.epi != Epilogue::Store) refuse("an F16Direct epilogue other than Store", c);
    if (c.K % 512 || c.K > (1 << 20)) refuse("K is not a multiple of 512", c);
    if (((uintptr_t) act & 15) != 0) refuse("unaligned activations", c);
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows < 1 || m.rows > (1 << 30) || (m.rows % 8) || !m.w || m.scales || m.row_scales ||
            ((uintptr_t) m.w & 15) != 0 || !m.y || m.ld_y < 1)
            refuse("a matrix", c);
    }
    const int K = (int) c.K;
    ensure_act_half((size_t) 16 * (size_t) K);
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int Tg = std::min(16, T - t0);
        bf16_rows_to_half_kernel<<<(unsigned) ((K * 16 + 255) / 256), 256, 0, st>>>(
            static_cast<const uint16_t*>(act) + (size_t) t0 * (size_t) K, g_act_half, Tg, K);
        check("bf16 rows to fp16 (f16 direct)");
        for (int i = 0; i < c.n; ++i) {
            const Matrix& m = c.m[i];
            F16DirectArgs a{};
            a.w = m.w;
            a.act_h = g_act_half;
            a.y = m.y + (size_t) t0 * (size_t) m.ld_y;
            a.scale = m.scale;
            a.rows = (int) m.rows;
            a.K = K;
            a.T = Tg;
            a.epi = (int) c.epi;
            a.ld_y = m.ld_y;
            const unsigned blocks = (unsigned) (m.rows / 8);
            if (Tg <= 8)
                f16_direct_hmma884_kernel<1><<<blocks, 128, 0, st>>>(a);
            else
                f16_direct_hmma884_kernel<2><<<blocks, 128, 0, st>>>(a);
            check("the F16 direct HMMA products");
        }
    }
}

void gemm_nvfp4_direct(const Call& c, const void* act, int T, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (c.n < 1 || c.n > kMaxMatrices) refuse("matrices", c);
    if (c.epi == Epilogue::SwiGLU || c.act_out) refuse("a SwiGLU product", c);
    if (c.K % 512 || c.K > (1 << 20)) refuse("K is not a multiple of 512", c);
    if (((uintptr_t) act & 15) != 0) refuse("unaligned activations", c);
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows < 1 || m.rows > (1 << 30) || (m.rows % 8) || !m.w || m.scales || ((uintptr_t) m.w & 15) != 0 ||
            (m.ld_y < 1))
            refuse("a matrix", c);
        if (c.epi == Epilogue::AddBf16 ? !m.y16 : !m.y) refuse("no output", c);
    }
    const int K = (int) c.K;
    ensure_act_half((size_t) 16 * (size_t) K);
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int Tg = std::min(16, T - t0);
        bf16_rows_to_half_kernel<<<(unsigned) ((K * 16 + 255) / 256), 256, 0, st>>>(
            static_cast<const uint16_t*>(act) + (size_t) t0 * (size_t) K, g_act_half, Tg, K);
        check("bf16 rows to fp16 (nvfp4 direct)");
        for (int i = 0; i < c.n; ++i) {
            const Matrix& m = c.m[i];
            Nvfp4DirectArgs a{};
            a.codes = m.w;
            a.scales = m.w + nvfp4p::scale_offset(m.rows, c.K);
            a.act_h = g_act_half;
            a.y = m.y ? m.y + (size_t) t0 * (size_t) m.ld_y : nullptr;
            a.y16 = m.y16 ? m.y16 + (size_t) t0 * (size_t) m.ld_y : nullptr;
            a.scale = m.scale;
            a.row_scales = m.row_scales;
            a.rows = (int) m.rows;
            a.K = K;
            a.T = Tg;
            a.epi = (int) c.epi;
            a.ld_y = m.ld_y;
            const unsigned blocks = (unsigned) (((m.rows / 8) + 3) / 4);
            if (Tg <= 8)
                nvfp4_direct_hmma884_kernel<1><<<blocks, 128, 0, st>>>(a);
            else
                nvfp4_direct_hmma884_kernel<2><<<blocks, 128, 0, st>>>(a);
            check("the NVFP4 direct HMMA products");
        }
    }
}

void force_plan(int plan) { forced.store(plan, std::memory_order_relaxed); }

void gemm(const Call& c, const void* act, int T, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (c.n < 1 || c.n > kMaxMatrices) refuse("matrices", c);
    if (c.epi == Epilogue::SwiGLU || c.act_out) refuse("a SwiGLU product", c);
    if (c.K % kQ8ColsK != 0 || c.K > (1 << 20)) refuse("K is not a multiple of 128", c);
    if (((uintptr_t) act & 15) != 0) refuse("unaligned activations", c);
    const int K = (int) c.K;
    if (T <= 16) {
        for (int i = 0; i < c.n; ++i) {
            const Matrix& m = c.m[i];
            if (m.rows < 1 || m.rows > (1 << 30) || !m.w || m.scales || ((uintptr_t) m.w & 15) != 0 ||
                (c.epi == Epilogue::AddBf16 ? !m.y16 : !m.y))
                refuse("a matrix", c);
        }
        ensure_act_half((size_t) 16 * (size_t) K);
        bf16_rows_to_half_kernel<<<(unsigned) ((K * 16 + 255) / 256), 256, 0, st>>>(
            static_cast<const uint16_t*>(act), g_act_half, T, K);
        check("bf16 rows to fp16");
        Args a{};
        a.K = K;
        a.epi = (int) c.epi;
        a.T = T;
        a.act_h = g_act_half;
        for (int i = 0; i < c.n; ++i) {
            const Matrix& m = c.m[i];
            Seg& s = a.seg[0];
            s.w = m.w;
            s.ld_sc = (int) q8_cols_ld(m.rows);
            s.sc = reinterpret_cast<const __half*>(m.w + m.rows * c.K);
            s.scale = m.scale;
            s.row_scales = m.row_scales;
            s.ld_y = m.ld_y;
            s.y = m.y;
            s.y16 = m.y16;
            s.rows = (int) m.rows;
            s.end = 1;
            const unsigned blocks = (unsigned) ((m.rows + 63) / 64);
            q8_cols_wmma_kernel<<<dim3(blocks, 1), 128, 0, st>>>(a);
            check("the Q8Cols WMMA products");
        }
        return;
    }
    Args a{};
    a.K = K;
    a.epi = (int) c.epi;
    int rows_all = 0;
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows < 1 || m.rows > (1 << 30) || !m.w || m.scales || ((uintptr_t) m.w & 15) != 0) refuse("a matrix", c);
        if (c.epi == Epilogue::AddBf16 ? !m.y16 : !m.y) refuse("no output", c);
        rows_all += (int) m.rows;
    }
    bool few = rows_all < kFewRows;
    if (const int f = forced.load(std::memory_order_relaxed)) few = f == 2;
    const Plan p = few ? kFew : kMany;
    const int wide = (K + 32 * p.chains - 1) / (32 * p.chains) * (32 * p.chains);
    const size_t row_bytes = (size_t) (wide + wide / 8);   // of a block's shared memory
    const int cols = (int) std::min<size_t>(kCols, kSmemMost / row_bytes);
    if (cols < 1) refuse("a row past a block's shared memory", c);
    raise_smem(c);
    for (int t0 = 0; t0 < T; t0 += cols) {
        const int nc = std::min(cols, T - t0);
        const size_t smem = (size_t) nc * row_bytes;
        const int per = p.warps * (32 / p.chains);
        int end = 0;
        for (int i = 0; i < kMaxMatrices; ++i) {
            const Matrix& m = c.m[std::min(i, c.n - 1)];
            if (i < c.n) end += (int) ((m.rows + per - 1) / per);
            Seg& s = a.seg[i];
            s.w = m.w;
            s.ld_sc = (int) q8_cols_ld(m.rows);
            s.sc = reinterpret_cast<const __half*>(m.w + m.rows * c.K);
            s.scale = m.scale;
            s.row_scales = m.row_scales;
            s.ld_y = m.ld_y;
            s.y = m.y ? m.y + (size_t) t0 * (size_t) m.ld_y : nullptr;
            s.y16 = m.y16 ? m.y16 + (size_t) t0 * (size_t) m.ld_y : nullptr;
            s.rows = (int) m.rows;
            s.end = end;
        }
        a.act = static_cast<const uint16_t*>(act) + (size_t) t0 * (size_t) K;
        const Fn fn = kernel_for(nc, few);
        fn<<<(unsigned) end, (unsigned) (p.warps * 32), smem, st>>>(a);
    }
    check("the products");
}

}  // namespace basalt::kernels::wgemm::v70

namespace basalt::kernels::wgemm {
void prepare_v70_nvfp4_scratch(size_t bytes) { v70::prepare_v70_nvfp4_scratch(bytes); }
void nvfp4_planes_to_direct(const void* planes, int64_t rows, int64_t K, void* out, void* stream) {
    v70::transcode_nvfp4_direct(planes, rows, K, out, stream);
}
void nvfp4_direct_to_bf16(const void* direct, int64_t rows, int64_t K, uint16_t* out, void* stream) {
    v70::dequant_nvfp4_direct(direct, rows, K, out, stream);
}
void bf16_to_f16_direct(const void* bf16, int64_t rows, int64_t K, void* out, void* stream) {
    v70::transcode_bf16_to_f16_direct(bf16, rows, K, out, stream);
}
}  // namespace basalt::kernels::wgemm
