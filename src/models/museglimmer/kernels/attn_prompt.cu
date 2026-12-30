// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. Over fp16 tiles of 32 keys there is no producer: 12 warps compute, three a scheduler, and
// the first lane issues the copies between its own tiles. A block takes the query heads of one key/value head over a run of
// positions: its rows are (head, position) pairs, head-major, 16 a warp. Blocks are grouped by key/value head so concurrent
// blocks share the same cache stream in L2. Long global quantized prompts dequantize the layer's cache once into a stream-ordered contiguous
// fp16 buffer and run the direct fp16 tile path over the same tile width, giving the same bits as inline conversion.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2); a row's output is multiplied by sigmoid of its gate as it is stored.
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_card.hpp"
#include "basalt/kernels/volta_compat.cuh"
#include "basalt/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef BASALT_VOLTA_ASM
    uint32_t r[4] = {};
    basalt::volta::ldsm<4, false>(r, su32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
#endif
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef BASALT_VOLTA_ASM
    uint32_t r[4] = {};
    basalt::volta::ldsm<4, true>(r, su32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
#endif
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#ifdef BASALT_VOLTA_ASM
    const uint32_t b[2] = {b0, b1};
    const float ci[4] = {c[0], c[1], c[2], c[3]};
    float d[4] = {0.f, 0.f, 0.f, 0.f};
    basalt::volta::mma_m16n8k16_f32<false>(d, a, b, ci);
    c[0] = d[0]; c[1] = d[1]; c[2] = d[2]; c[3] = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
#ifdef BASALT_VOLTA_ASM
    (void) b; (void) n;
#else
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
#endif
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
#ifdef BASALT_VOLTA_ASM
    (void) b; (void) bytes;
#else
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
#endif
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
#ifdef BASALT_VOLTA_ASM
    (void) b;
#else
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
#endif
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
#ifdef BASALT_VOLTA_ASM
    (void) b; (void) parity;
#else
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
#endif
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
#ifdef BASALT_VOLTA_ASM
    (void) dst; (void) map; (void) c0; (void) c1; (void) c2; (void) b;
#else
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
#endif
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
#ifdef BASALT_VOLTA_ASM
    (void) dst; (void) map; (void) c0; (void) c1; (void) b;
#else
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
#endif
}

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

// Decode one quantized global cache [0..cells-1] into contiguous [cells][n_kv][HD] fp16 cells, producing the exact fp16
// bits that attn_prompt_kernel's inline converter produces.
template <int KF>
__device__ __forceinline__ void stage_kv_to_fp16_body(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                      const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                      __half* __restrict__ k_out, __half* __restrict__ v_out, int cells,
                                                      int n_kv, int bx, int by, int tx) {
    const int64_t idx = (int64_t) bx * 256 + tx;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) cells * n_kv) return;
    const int64_t cell = ch / n_kv;
    const int h = (int) (ch - cell * n_kv);
    const uint8_t* src = (by ? v_in : k_in) + cell * (by ? v_cs : k_cs);
    __half* dst = (by ? v_out : k_out) + ch * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

template <int KF>
__global__ void __launch_bounds__(256) stage_kv_to_fp16_kernel(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                               const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                               __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                               int cells, int n_kv) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_kv_to_fp16_body<KF>(k_in, k_cs, v_in, v_cs, k_out, v_out, cells, n_kv, (int) blockIdx.x, (int) blockIdx.y,
                              (int) threadIdx.x);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] of the keys, of the values (fp16: halves, box 64 x 1 x kKeys; else bytes, 128)
    MapArg ksmap, vsmap;   // int8/nvfp4: [cells][16] bytes from the cell's scales on (box 16 x kKeys)
    // the blocks (blockIdx.x, grouped by kv head): the first `big` take 16 * kConsumers / G positions each from the
    // chunk's end down, the rest `small` positions each from row `split` down (shape(), so the last wave is not a few
    // full blocks on a card otherwise idle)
    int big, small, split;
};

constexpr int kConsumers = 7;   // a block's computing warps; one more stages (fp16) or fetches and converts (int8, E4M3, NVFP4)
constexpr int kSelfWarps = 12;  // or, over fp16 tiles of 32 keys, all of a block's warps compute and the first lane stages

// KF: the cache format (KvType); kKeys keys a tile, kStages fp16 tile stages, kRawStages raw ones (int8, E4M3, NVFP4)
template <int KF, int kKeys, int kStages, int kRawStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr bool kSelf = kDirect && kKeys == 32;
    static constexpr int kCons = kSelf ? kSelfWarps : kConsumers;
    static constexpr int kThreads = (kSelf ? kCons : kCons + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    // a raw stage (int8, E4M3): the keys' codes, the values' codes, then (int8) each row's 16 bytes of scales
    // (NVFP4: a row's codes are HD / 2 bytes, and like int8 each row takes 16 bytes of scales: 8 a head)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (KF == (int) KvType::I8 || KF == (int) KvType::N4 ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr int kBarAt = kRawAt + (kDirect ? 0 : kRawStages * kRaw);
    static constexpr size_t smem() { return (size_t) kBarAt + (2 * kStages + kRawStages) * 8; }   // then the barriers
};

template <int KF, int kKeys, int kStages, int kRawStages>
__global__ void __launch_bounds__(Cfg<KF, kKeys, kStages, kRawStages>::kThreads, 1)
    attn_prompt_kernel(const __grid_constant__ PromptArgs a, int rows) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;   // static: read inside lambdas (MSVC)
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                                 // a stage read by every consumer
    uint64_t* rfull = empty + kStages;                                // a raw stage's rows in
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the block's positions [first, last], grouped by kv head with the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small;
        const int rem = b - a.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * C::kCons / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;                   // positions a block
    const int active = (P * G + 15) / 16;             // its consumers holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) bar_init(full + s, C::kDirect ? 1 : 32), bar_init(empty + s, active);
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 1);
#ifndef BASALT_VOLTA_ASM
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    }
    __syncthreads();
    // a tile's first cell: a block's keys span less than a ring and a ring is whole tiles, so a tile is consecutive cells;
    // keys past the map's cells (the chunk's end) come in as zeros, keys of a tile outside [kmin, kmax] are written cells
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    const auto stage_tile = [&](int i) {   // tile i into stage i % kStages once its last use is released
        const int s = i % kStages, c0 = cell0(t0 + i);
        if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
        uint8_t* st = sm + s * C::kStage;
        bar_expect(full + s, C::kStage);
        tma3(st, &a.kmap, 0, h, c0, full + s);
        tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
        tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
        tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
    };
    if constexpr (C::kSelf) {
        if (tid == 0)
            for (int i = 0; i < kStages && t0 + i <= t1; ++i) stage_tile(i);
    } else if (wp == kConsumers && C::kDirect) {
        if (lane != 0) return;   // the producer
        for (int i = 0; t0 + i <= t1; ++i) stage_tile(i);
        return;
    }
    if constexpr (!C::kDirect) if (wp == kConsumers) {   // int8, E4M3, NVFP4: tile i's raw rows into raw stage i % kRawStages
                                                       // (lane 0), converted into stage i % kStages by the warp
        const auto fetch = [&](int i) {
            if (lane != 0) return;
            const int r = i % kRawStages, c0 = cell0(t0 + i);
            uint8_t* raw = sm + C::kRawAt + r * C::kRaw;
            bar_expect(rfull + r, C::kRaw);
            tma3(raw, &a.kmap, 0, h, c0, rfull + r);
            tma3(raw + kKeys * C::kRowB, &a.vmap, 0, h, c0, rfull + r);
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                tma2(raw + C::kRawCodes, &a.ksmap, 0, c0, rfull + r);
                tma2(raw + C::kRawCodes + kKeys * 16, &a.vsmap, 0, c0, rfull + r);
            }
        };
        const auto convert = [&](const uint8_t* raw, __half* kt, int x0, int step) {
            constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
#pragma unroll 4
            for (int x = x0; x < n; x += step) {
                const int row = x / per_row, c = x - row * per_row;   // key rows then value rows
                uint4 out;
                if constexpr (KF == (int) KvType::N4) {   // the row's 4 code bytes of piece c, its group's scale byte
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                      raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once: the
                    // product of an int8 and an fp16 is exact in fp32, so this is (float) c * scale rounded to fp16
                    const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
                const int part = row >= kKeys, rr = row - part * kKeys;
                *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
            }
        };
        for (int i = 0; i < kRawStages && t0 + i <= t1; ++i) fetch(i);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, r = i % kRawStages;
            bar_wait(rfull + r, (unsigned) ((i / kRawStages) & 1));
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(sm + C::kRawAt + r * C::kRaw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);   // every lane: its rows written
#ifndef BASALT_VOLTA_ASM
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // its reads of the raw stage before the refill
#endif
            __syncwarp();
            if (t0 + i + kRawStages <= t1) fetch(i + kRawStages);
        }
        return;
    }
    if (wp >= active) return;   // no rows: off the tensor pipe
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {   // the chains of every key tile in turn
                unsigned b0, b1, b2, b3;
                ldsm4(b0, b1, b2, b3,
                      Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                mma(s[2 * kb], qf[ks], b0, b1);
                mma(s[2 * kb + 1], qf[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt) {
        float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) v[nt][c] = s[nt][2 * e + c] * kLog2e;
            // Only a tile touching a boundary of the block's positions can need a mask.
            if (tile * kKeys + kKeys - 1 > (int) a.pos0 + first || (W > 0 && tile * kKeys < kmax - W + 1)) {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kKeys + nt * 8 + 2 * t + c;
                        if (key < rlo[e] || key > rhi[e]) v[nt][c] = -INFINITY;
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {
            const unsigned pa[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < NT; dt += 2) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa, b0, b1);
                mma(o[dt + 1], pa, b2, b3);
            }
        }
    };
    float sc[NK][4] = {};
    bar_wait(full, 0);
    qk(keys_of(0), sc);
    for (int i = 0; t0 + i <= t1; ++i) {
        const int s = i % kStages, tile = t0 + i;
        // the stage of the tile before the last one, which every warp has long left
        if constexpr (C::kSelf)
            if (tid == 0 && i >= 2 && tile + kStages - 2 <= t1) stage_tile(i + kStages - 2);
        float sn[NK][4] = {};
        if (tile < t1) {
            const int s1 = (i + 1) % kStages;
            bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
            qk(keys_of(s1), sn);
        }
        soft_pv(tile, sc, keys_of(s) + kKeys * HD);
#ifndef BASALT_VOLTA_ASM
        if constexpr (C::kDirect) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
#endif
        __syncwarp();
        if (lane == 0) bar_arrive(empty + s);
#pragma unroll
        for (int x = 0; x < NK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) throw std::runtime_error("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        throw std::runtime_error("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM (a consumer alone on
// its scheduler runs faster than two sharing one).  Every row's arithmetic is the same in any block.
int shape(PromptArgs& a, int rows, int G, int warps) {
    int dev = 0, sms = 1;   // the card it runs on (a split's cards differ)
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * warps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int KF, int kKeys, int kStages, int kRawStages = 0>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static_assert(C::smem() <= 99 * 1024, "one block an SM");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const cuuint64_t cells = (cuuint64_t) std::min<int64_t>(kv.cap, a.pos0 + rows), nkv = (cuuint64_t) a.sh.n_kv;
    if constexpr (C::kDirect) {
        const cuuint64_t dim[3] = {HD, nkv, cells};
        const cuuint32_t box[3] = {64, 1, kKeys};
        const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) kv.cs}, vs[2] = {HD * 2, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
        const cuuint64_t rb = C::kRowB;   // a head's bytes of a row
        const cuuint64_t dim[3] = {rb, nkv, cells};
        const cuuint32_t box[3] = {(cuuint32_t) rb, 1, kKeys};
        const cuuint64_t ks[2] = {rb, (cuuint64_t) kv.cs}, vs[2] = {rb, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
            const cuuint64_t sdim[2] = {16, cells}, kss[1] = {(cuuint64_t) kv.cs}, vss[1] = {(cuuint64_t) kv.vcs};
            const cuuint32_t sbox[2] = {16, kKeys};
            const int64_t at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes
            const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
            a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
            a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
    }
    const dim3 grid((unsigned) shape(a, rows, G, C::kCons));
    const auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, a, rows);
}

template <int KF, int kKeys, int kStages>
bool try_launch_staged(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return false;
    const int n_kv = a.sh.n_kv;
    const size_t half_bytes = (size_t) cells * n_kv * HD * sizeof(__half);
    // Reuse caller-budgeted projection output planes, both dead during attention on this stream.
    if (!p.stage_k || !p.stage_v || half_bytes > p.stage_bytes) return false;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
    const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
    const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;
    const int64_t total_g8 = cells * n_kv * (HD / 8);
    const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
    bk::launch_pdl(stage_kv_to_fp16_kernel<KF>, sgrid, dim3(256), 0, st, static_cast<const uint8_t*>(a.kv.k), k_cs,
                   static_cast<const uint8_t*>(a.kv.v), v_cs, k_out, v_out, (int) cells, n_kv);
    a.kv.k = k_out;
    a.kv.v = v_out;
    // Preserve physical ring capacity so wrapped sliding windows and partial reads both match inline.
    a.kv.cs = a.kv.vcs = (int64_t) n_kv * HD * sizeof(__half);
    launch<(int) KvType::F16, kKeys, kStages>(a, rows, G, st);
    return true;
}

// ---- Volta (sm_70) prompt attention fallback: warp-per-(position, query head), fp32 CUDA cores --------------------
// The Blackwell prompt kernel above needs TMA, mbarriers and block-scaled instructions; on a V100 a simple online-softmax
// kernel over the cache gives correct results first (later ports can use the WMMA tensor-core path of attn_mma.cu).

struct VoltaPromptArgs {
    const float* q = nullptr;
    int64_t pos0 = 0;
    const float* gate = nullptr;
    int64_t ld_gate = 0;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;
    const uint16_t* fmm_mu = nullptr;
    const uint16_t* fmm_vmean = nullptr;
    const float* fmm_trace = nullptr;
    float* fmm_mass = nullptr;
    int fmm_stride = 0;
    uint16_t* fmm_sel = nullptr;
    int fmm_sel_stride = 0;
    int* fmm_sel_cnt = nullptr;
    int fmm_page_limit = 0;
    int fmm_top_pages = 0;
    int fmm_min_pos = 0;
    int fmm_local = 1024;
    float fmm_var_gain = 0.f;
    float fmm_var_clamp = 4.f;
    const int32_t* fmm_pos = nullptr;
    const int32_t* fmm_tree = nullptr;
    int fmm_rows = 0;
    int fmm_local_dec = 0;
};

__device__ __forceinline__ float volta_fp8_to_float(uint8_t code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3)));
}

__device__ __forceinline__ float volta_kv_get(const SegKv& kv, bool is_v, KvType t, int n_kv, int h, int d,
                                              int64_t key, bool window, int64_t cap) {
    int64_t cell = window ? (key % cap) : key;
    if (cell < 0) cell += cap;
    const int64_t cs = is_v ? kv.vcs : kv.cs;
    const int64_t cb = kv_cell_bytes(t, n_kv, HD);
    const int64_t stride = cs ? cs : cb;
    const char* base = static_cast<const char*>(is_v ? kv.v : kv.k);
    const char* cellp = base + cell * stride;
    if (t == KvType::F16) {
        const __half* p = reinterpret_cast<const __half*>(cellp);
        return __half2float(p[h * HD + d]);
    }
    if (t == KvType::F8) {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(cellp);
        return volta_fp8_to_float(p[h * HD + d]);
    }
    if (t == KvType::I8) {
        const int8_t* codes = reinterpret_cast<const int8_t*>(cellp);
        const __half* scales = reinterpret_cast<const __half*>(cellp + (int64_t) n_kv * HD);
        const float sc = __half2float(scales[h * (HD / kKvGroup) + d / kKvGroup]);
        return (float) codes[h * HD + d] * sc;
    }
    // N4 (NVFP4): packed E2M1 codes [n_kv][HD/2], then E4M3 scales [n_kv][HD/16].
    const uint8_t* codes = reinterpret_cast<const uint8_t*>(cellp) + h * (HD / 2);
    const uint8_t byte = codes[d >> 1];
    const uint32_t nib = (d & 1) ? (uint32_t) (byte >> 4) : (uint32_t) (byte & 0xf);
    const uint8_t* scodes = reinterpret_cast<const uint8_t*>(cellp) + (int64_t) n_kv * (HD / 2);
    const float sc = volta_fp8_to_float(scodes[h * (HD / kKvGroup4) + d / kKvGroup4]);
    const uint32_t m = nib & 7u;
    float v = m == 0u ? 0.f : m == 1u ? 0.5f : m == 2u ? 1.f : m == 3u ? 1.5f :
              m == 4u ? 2.f : m == 5u ? 3.f : m == 6u ? 4.f : 6.f;
    if (nib & 8u) v = -v;
    return v * sc;
}

__global__ void __launch_bounds__(128) attn_prompt_volta_kernel(VoltaPromptArgs a, int rows) {
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int h = (int) blockIdx.x * 4 + warp;
    const int row = (int) blockIdx.y;
    if (row >= rows || h >= a.sh.n_head) return;
    const int G = a.sh.n_head / a.sh.n_kv;
    const int kvh = h / G;
    const int64_t pos = a.pos0 + row;
    const bool window = a.sh.window > 0;
    int64_t lo = 0, hi = pos;
    if (window) {
        lo = pos - (int64_t) a.sh.window + 1;
        if (lo < 0) lo = 0;
    }
    const float* qrow = a.q + ((size_t) row * a.sh.n_head + h) * HD;
    float qv[4], ov[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qrow[lane + 32 * j];
    float m = -INFINITY, l = 0.f;
    for (int64_t key = lo; key <= hi; ++key) {
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            dot = fmaf(qv[j], volta_kv_get(a.kv, false, a.kv_type, a.sh.n_kv, kvh, d, key, window, a.kv.cap), dot);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float mn = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.f : __expf(m - mn);
        const float p = __expf(dot - mn);
        l = l * alpha + p;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane + 32 * j;
            const float vv = volta_kv_get(a.kv, true, a.kv_type, a.sh.n_kv, kvh, d, key, window, a.kv.cap);
            ov[j] = ov[j] * alpha + p * vv;
        }
        m = mn;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    const float* grow = a.gate + (size_t) row * a.ld_gate + (size_t) h * HD;
    float* orow = a.out + ((size_t) row * a.sh.n_head + h) * HD;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        const float sig = 1.f / (1.f + __expf(-grow[d]));
        orow[d] = ov[j] * inv * sig;
    }
}

// (Lapilli, V100) WMMA prompt attention: one CTA = 4 query heads sharing K/V (all in the same GQA group),
// 16 query positions; online softmax over 16-key tiles. Fast path for F16 and I8 KV (other formats use the scalar fallback).
// E2M1 nibble -> fp16 bit pattern (exact; sign bit 3 becomes bit 15, magnitude table 0, .5, 1, 1.5, 2, 3, 4, 6).
__device__ __forceinline__ uint32_t prompt_e2m1_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t f = m ? (m + 27u + (m > 1u ? 1u : 0u)) : 0u;
    return (f << 9) | ((c & 8u) << 12);
}

template<int KVKIND>
__global__ void __launch_bounds__(128) attn_prompt_volta_wmma_kernel(VoltaPromptArgs a, int rows) {
    using namespace nvcuda;
    constexpr int HD_ = 128;
    constexpr int STRIDE = 136;
    constexpr int kWarps = 4;
    // Q is only needed while loading the per-warp A fragments into registers; afterwards the same shared memory
    // holds K/V, the per-warp scores and the N4 LUT (34,816 B max, within the 48 KiB static limit).
    union Smem {
        alignas(32) __half q[kWarps][16][STRIDE];
        struct {
            alignas(32) __half k[16][STRIDE];
            alignas(32) __half v[16][STRIDE];
            alignas(32) float s[kWarps][16][16];
            alignas(16) float alpha[kWarps][16];
            alignas(16) float m[kWarps][16];
            alignas(16) float l[kWarps][16];
            uint32_t lut[KVKIND == 3 ? 256 : 1];
        } d;
    };
    __shared__ Smem sm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int h0 = (int) blockIdx.x * kWarps;
    // Descending query tiles: the last positions carry the whole prefix, so schedule the longest blocks first (LPT).
    const int q0 = (int) (gridDim.y - 1 - blockIdx.y) * 16;
    if (q0 >= rows) return;
    const int G = a.sh.n_head / a.sh.n_kv;
    const int kvh = h0 / G;
    const bool window = a.sh.window > 0;
    const int64_t lo_raw = a.pos0 + q0 - (int64_t) a.sh.window + 1;
    const int64_t lo_min = window ? (lo_raw > 0 ? lo_raw : 0) : 0;
    const int64_t hi_max = a.pos0 + ((q0 + 15 < rows - 1) ? (q0 + 15) : (rows - 1));
    const int64_t kstart = lo_min & ~15LL;

    for (int idx = tid; idx < kWarps * 16 * HD_; idx += kWarps * 32) {
        const int hl = idx / (16 * HD_), rem = idx % (16 * HD_);
        const int r = rem >> 7, d = rem & 127;
        const int rg = q0 + r;
        float v = 0.f;
        const int hh = h0 + hl;
        if (rg < rows && hh < a.sh.n_head) v = a.q[((size_t) rg * (size_t) a.sh.n_head + (size_t) hh) * HD_ + (size_t) d];
        sm.q[hl][r][d] = __float2half_rn(v);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> O[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(O[f], 0.f);
    // Q is reused for every key tile: keep its eight 16x16 A fragments in registers instead of reloading them
    // from shared memory on every tile.
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> qreg[8];
#pragma unroll
    for (int ds = 0; ds < 8; ++ds) wmma::load_matrix_sync(qreg[ds], &sm.q[warp][0][ds * 16], STRIDE);
    __syncthreads();   // all warps have read sm.q before the loop fields overwrite it
    if constexpr (KVKIND == 3) {
        for (int i = tid; i < 256; i += kWarps * 32) {
            const uint32_t lo = prompt_e2m1_bits((uint32_t) i & 15u);
            const uint32_t hi = prompt_e2m1_bits((uint32_t) i >> 4);
            sm.d.lut[i] = lo | (hi << 16);
        }
    }
    if (lane < 16) {
        sm.d.m[warp][lane] = -INFINITY;
        sm.d.l[warp][lane] = 0.f;
    }
    __syncthreads();

    for (int64_t kbase = kstart; kbase <= hi_max; kbase += 16) {
        if (tid < 128) {
        const int key_local = tid >> 3;
        const int d0 = (tid & 7) * 16;
        int64_t key = kbase + key_local;
        if (key > hi_max) key = hi_max;
        int64_t cell = window ? (key % a.kv.cap) : key;
        if (cell < 0) cell += a.kv.cap;
        if constexpr (KVKIND == 0) {
            const __half* kp = reinterpret_cast<const __half*>(static_cast<const char*>(a.kv.k) + cell * a.kv.cs) + kvh * HD_ + d0;
            const __half* vp = reinterpret_cast<const __half*>(static_cast<const char*>(a.kv.v) + cell * a.kv.vcs) + kvh * HD_ + d0;
            const uint4 k0 = __ldg(reinterpret_cast<const uint4*>(kp));
            const uint4 k1 = __ldg(reinterpret_cast<const uint4*>(kp) + 1);
            const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(vp));
            const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(vp) + 1);
            uint4* kd = reinterpret_cast<uint4*>(&sm.d.k[key_local][d0]);
            uint4* vd = reinterpret_cast<uint4*>(&sm.d.v[key_local][d0]);
            kd[0] = k0; kd[1] = k1; vd[0] = v0; vd[1] = v1;
        } else if constexpr (KVKIND == 1) {
            const char* kcell = static_cast<const char*>(a.kv.k) + cell * a.kv.cs;
            const char* vcell = static_cast<const char*>(a.kv.v) + cell * a.kv.vcs;
            const uint4 kc = *reinterpret_cast<const uint4*>(kcell + (size_t) kvh * HD_ + (size_t) d0);
            const uint4 vc = *reinterpret_cast<const uint4*>(vcell + (size_t) kvh * HD_ + (size_t) d0);
            const __half* ksc = reinterpret_cast<const __half*>(kcell + (int64_t) a.sh.n_kv * HD_);
            const __half* vsc = reinterpret_cast<const __half*>(vcell + (int64_t) a.sh.n_kv * HD_);
            const __half ks = ksc[kvh * (HD_ / kKvGroup) + d0 / kKvGroup];
            const __half vs = vsc[kvh * (HD_ / kKvGroup) + d0 / kKvGroup];
            const __half2 ks2 = __half2half2(ks), vs2 = __half2half2(vs);
            const uint32_t c1152 = 0x64806480u;
            const __half2 csub = *reinterpret_cast<const __half2*>(&c1152);
            const uint32_t kw[4] = {kc.x, kc.y, kc.z, kc.w};
            const uint32_t vw[4] = {vc.x, vc.y, vc.z, vc.w};
            uint32_t ko[8], vo[8];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t ku = kw[w] ^ 0x80808080u, vu = vw[w] ^ 0x80808080u;
                const uint32_t klo = __byte_perm(ku, 0x64646464u, 0x4140);
                const uint32_t khi = __byte_perm(ku, 0x64646464u, 0x4342);
                const uint32_t vlo = __byte_perm(vu, 0x64646464u, 0x4140);
                const uint32_t vhi = __byte_perm(vu, 0x64646464u, 0x4342);
                const __half2 a0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&klo), csub), ks2);
                const __half2 a1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&khi), csub), ks2);
                const __half2 b0 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&vlo), csub), vs2);
                const __half2 b1 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&vhi), csub), vs2);
                ko[2 * w] = *reinterpret_cast<const uint32_t*>(&a0);
                ko[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&a1);
                vo[2 * w] = *reinterpret_cast<const uint32_t*>(&b0);
                vo[2 * w + 1] = *reinterpret_cast<const uint32_t*>(&b1);
            }
            uint4* kd = reinterpret_cast<uint4*>(&sm.d.k[key_local][d0]);
            uint4* vd = reinterpret_cast<uint4*>(&sm.d.v[key_local][d0]);
            kd[0] = make_uint4(ko[0], ko[1], ko[2], ko[3]);
            kd[1] = make_uint4(ko[4], ko[5], ko[6], ko[7]);
            vd[0] = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            vd[1] = make_uint4(vo[4], vo[5], vo[6], vo[7]);
        } else if constexpr (KVKIND == 2) {
            const uint8_t* kc = reinterpret_cast<const uint8_t*>(static_cast<const char*>(a.kv.k) + cell * a.kv.cs) + kvh * HD_ + d0;
            const uint8_t* vc = reinterpret_cast<const uint8_t*>(static_cast<const char*>(a.kv.v) + cell * a.kv.vcs) + kvh * HD_ + d0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                sm.d.k[key_local][d0 + i] = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) kc[i], __NV_E4M3));
                sm.d.v[key_local][d0 + i] = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) vc[i], __NV_E4M3));
            }
        } else {
            const char* kcell = static_cast<const char*>(a.kv.k) + cell * a.kv.cs;
            const char* vcell = static_cast<const char*>(a.kv.v) + cell * a.kv.vcs;
            const uint2 kw = *reinterpret_cast<const uint2*>(kcell + (size_t) kvh * (HD_ / 2) + (size_t) d0 / 2);
            const uint2 vw = *reinterpret_cast<const uint2*>(vcell + (size_t) kvh * (HD_ / 2) + (size_t) d0 / 2);
            const uint8_t* ksb = reinterpret_cast<const uint8_t*>(kcell) + (int64_t) a.sh.n_kv * (HD_ / 2);
            const uint8_t* vsb = reinterpret_cast<const uint8_t*>(vcell) + (int64_t) a.sh.n_kv * (HD_ / 2);
            const uint32_t ksh = (uint32_t) __nv_cvt_fp8_to_halfraw(
                (__nv_fp8_storage_t) ksb[kvh * (HD_ / kKvGroup4) + d0 / kKvGroup4], __NV_E4M3).x;
            const uint32_t vsh = (uint32_t) __nv_cvt_fp8_to_halfraw(
                (__nv_fp8_storage_t) vsb[kvh * (HD_ / kKvGroup4) + d0 / kKvGroup4], __NV_E4M3).x;
            const uint32_t ksc = ksh | (ksh << 16), vsc = vsh | (vsh << 16);
            const __half2 ks2 = *reinterpret_cast<const __half2*>(&ksc);
            const __half2 vs2 = *reinterpret_cast<const __half2*>(&vsc);
            const uint32_t wordsK[2] = {kw.x, kw.y}, wordsV[2] = {vw.x, vw.y};
            uint32_t ko[8], vo[8];
#pragma unroll
            for (int w = 0; w < 2; ++w) {
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t kb = sm.d.lut[(wordsK[w] >> (8 * b)) & 0xffu];
                    const uint32_t vb = sm.d.lut[(wordsV[w] >> (8 * b)) & 0xffu];
                    const __half2 k = __hmul2(*reinterpret_cast<const __half2*>(&kb), ks2);
                    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&vb), vs2);
                    ko[4 * w + b] = *reinterpret_cast<const uint32_t*>(&k);
                    vo[4 * w + b] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }
            uint4* kd = reinterpret_cast<uint4*>(&sm.d.k[key_local][d0]);
            uint4* vd = reinterpret_cast<uint4*>(&sm.d.v[key_local][d0]);
            kd[0] = make_uint4(ko[0], ko[1], ko[2], ko[3]);
            kd[1] = make_uint4(ko[4], ko[5], ko[6], ko[7]);
            vd[0] = make_uint4(vo[0], vo[1], vo[2], vo[3]);
            vd[1] = make_uint4(vo[4], vo[5], vo[6], vo[7]);
        }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.f);
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fb, &sm.d.k[0][ds * 16], STRIDE);
            wmma::mma_sync(sc, qreg[ds], fb, sc);
        }
        wmma::store_matrix_sync(&sm.d.s[warp][0][0], sc, 16, wmma::mem_row_major);
        __syncwarp();
        // All 32 lanes share the softmax: lane&15 is the query row, lane>>4 one half of the 16 keys (8 each).
        const int srow = lane & 15, khalf = lane >> 4;
        float rowbuf[8];
        {
            const int64_t pos = a.pos0 + q0 + srow;
            const int64_t lo_raw = pos - (int64_t) a.sh.window + 1;
            const int64_t lo = window ? (lo_raw > 0 ? lo_raw : 0) : 0;
            const bool row_ok = q0 + srow < rows;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int col = khalf * 8 + j;
                const int64_t key = kbase + col;
                const bool valid = row_ok && key <= pos && key >= lo && key <= hi_max;
                rowbuf[j] = valid ? sm.d.s[warp][srow][col] : -INFINITY;
            }
        }
        __syncwarp();
        __half* P = reinterpret_cast<__half*>(&sm.d.s[warp][0][0]);
        {
            float rmax = -INFINITY;
#pragma unroll
            for (int j = 0; j < 8; ++j) rmax = fmaxf(rmax, rowbuf[j]);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 16));
            const float old_m = sm.d.m[warp][srow];
            const float new_m = fmaxf(old_m, rmax);
            const float alpha = (new_m != -INFINITY && old_m != -INFINITY) ? __expf(old_m - new_m) : 0.f;
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = (rowbuf[j] == -INFINITY) ? 0.f : __expf(rowbuf[j] - new_m);
                sum += p;
                P[srow * 16 + khalf * 8 + j] = __float2half_rn(p);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 16);
            if (khalf == 0) {
                sm.d.m[warp][srow] = new_m;
                sm.d.l[warp][srow] = sm.d.l[warp][srow] * alpha + sum;
                sm.d.alpha[warp][srow] = alpha;
            }
        }
        __syncwarp();
        // Rescale the FP32 O tiles only on the rare tiles where some query row's running max grew.
        bool any_rescale = false;
        if (khalf == 0) any_rescale = sm.d.alpha[warp][srow] != 1.0f;
        any_rescale = __any_sync(0xffffffffu, any_rescale);
        if (any_rescale) {
#pragma unroll
            for (int f = 0; f < 8; ++f) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int row = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + (e & 2);
                    O[f].x[e] *= sm.d.alpha[warp][row];
                }
            }
        }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, P, 16);
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
            wmma::load_matrix_sync(vb, &sm.d.v[0][f * 16], STRIDE);
            wmma::mma_sync(O[f], pa, vb, O[f]);
        }
        __syncthreads();
    }

    const int hh = h0 + warp;
    if (hh >= a.sh.n_head) return;
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        wmma::store_matrix_sync(&sm.d.s[warp][0][0], O[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int r = idx >> 4, c = idx & 15;
            const int rg = q0 + r;
            if (rg >= rows) continue;
            const float lval = sm.d.l[warp][r];
            const float inv = lval > 0.f ? 1.f / lval : 0.f;
            const int d = f * 16 + c;
            const float gv = a.gate[(size_t) rg * (size_t) a.ld_gate + (size_t) hh * HD_ + (size_t) d];
            const float sig = 1.f / (1.f + __expf(-gv));
            a.out[((size_t) rg * (size_t) a.sh.n_head + (size_t) hh) * HD_ + (size_t) d] = sm.d.s[warp][r][c] * inv * sig;
        }
        __syncwarp();
    }
}

// ---- Direct mma.sync.m8n8k4 prompt attention (Volta): 8 query positions x 16 heads a CTA, 2 positions x 16 heads a
// warp, FP32 O, shared 16-key K/V tiles. Same m8n8k4 fragment layout as the shared-KV decode kernel.
__device__ __forceinline__ void p_mma_qk8(float (&d)[8], const half2 (&q)[4], const half2 (&k)[4]) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(q);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(k);
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[2]), "r"(a[3]), "r"(b[2]), "r"(b[3]));
}
__device__ __forceinline__ void p_mma_pv8_f32(float (&d)[8], const half2 (&p)[4], const half2 (&v)[4]) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(p);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(v);
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "r"(a[h]), "r"(a[h + 1]), "r"(b[h]), "r"(b[h + 1]));
    }
}
__device__ __forceinline__ void p_load_qp_u4(half2 (&dst)[4], const half2* base, int stride) {
    const int row = (int) (threadIdx.x & 31u);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(base + row * stride);
}
__device__ __forceinline__ void p_load_k_u4(half2 (&dst)[4], const half2* base, int stride) {
    const int lane = (int) (threadIdx.x & 31u);
    const int row = ((lane >> 4) * 4) + (lane & 3);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(base + row * stride);
}
__device__ __forceinline__ half2 p_h2_bits(uint32_t u) {
    half2 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return h;
}
__device__ __forceinline__ void p_load_v(half2 (&dst)[4], const half2* base, int stride) {
    const int lane = (int) (threadIdx.x & 31u);
    const int row = lane & 3;
    const int col = (lane >> 4) * 2;
    // Two LDS.64 instead of four LDS.32: l0,l1 are adjacent half2 in the row, and l2,l3 four rows below.
    const uint2 a = *reinterpret_cast<const uint2*>(base + row * stride + col);
    const uint2 b = *reinterpret_cast<const uint2*>(base + (row + 4) * stride + col);
    dst[0] = p_h2_bits(a.x);
    dst[1] = p_h2_bits(a.y);
    dst[2] = p_h2_bits(b.x);
    dst[3] = p_h2_bits(b.y);
}
__device__ __forceinline__ void p_softmax_to_half2(half2 (&p)[4], const float (&d)[8]) {
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 4) {
        p[l0 / 2 + 0] = __floats2half2_rn(d[l0 + 0], d[l0 + 1]);
        p[l0 / 2 + 1] = __floats2half2_rn(d[l0 + 2], d[l0 + 3]);
        const int lane = (int) (threadIdx.x & 31u);
        const int swap_idx = l0 / 2 + (((lane % 4) / 2) ^ 1);
        p[swap_idx] = __shfl_xor_sync(0xffffffffu, p[swap_idx], 2, 32);
    }
}
template<int KVKIND>
__device__ __forceinline__ uint4 p_dec_kv_group(const char* cellp, int n_kv, int kvh, int g8) {
    constexpr int HD_ = 128;
    if constexpr (KVKIND == 0) {
        return *reinterpret_cast<const uint4*>(cellp + ((size_t) kvh * HD_ + (size_t) 8 * g8) * 2);
    } else if constexpr (KVKIND == 1) {
        const uint2 w = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * HD_ + (size_t) 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(cellp + (size_t) n_kv * HD_);
        const __half sc = scales[kvh * (HD_ / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w.x ^ 0x80808080u, u1 = w.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        return make_uint4(q[0], q[1], q[2], q[3]);
    } else if constexpr (KVKIND == 2) {
        const uint2 w = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * HD_ + (size_t) 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.y >> 16), __NV_E4M3));
        return make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                          *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        return make_uint4(0u, 0u, 0u, 0u);
    }
}

// ---- (Lapilli, V100) FMM page summaries: contiguous 64-token pages of a global layer ----
template<int KVKIND>
__device__ __forceinline__ void fmm_decode_group8(const char* kp, const char* vp, int n_kv, int kvh, int g8,
                                                  float (&k)[8], float (&v)[8]) {
    constexpr int HD_ = 128;
    const auto dec = [&](const char* p, float (&o)[8]) {
        uint4 u;
        if constexpr (KVKIND == 0) {
            u = *reinterpret_cast<const uint4*>(p + ((size_t) kvh * HD_ + (size_t) 8 * g8) * 2);
        } else if constexpr (KVKIND == 3) {
            const uint32_t codes = *reinterpret_cast<const uint32_t*>(p + (size_t) kvh * (HD_ / 2) + (size_t) 4 * g8);
            const uint8_t sc = (uint8_t) p[(size_t) n_kv * (HD_ / 2) + (size_t) kvh * (HD_ / kKvGroup4) + (size_t) (g8 >> 1)];
            u = kv4_decode8(codes, sc);
        } else {
            u = p_dec_kv_group<KVKIND>(p, n_kv, kvh, g8);
        }
        const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            o[2 * i] = f.x;
            o[2 * i + 1] = f.y;
        }
    };
    dec(kp, k);
    dec(vp, v);
}

template<int KVKIND>
__global__ void __launch_bounds__(32) fmm_build_pages_kernel(VoltaPromptArgs a, int page_begin, int page_end) {
    const int page = page_begin + (int) blockIdx.x;
    if (page >= page_end) return;
    if (a.fmm_pos && a.fmm_rows > 0) {
        int64_t base;
        if (a.fmm_tree) base = (int64_t) a.fmm_tree[0];
        else {
            base = (int64_t) a.fmm_pos[0];
            for (int i = 1; i < a.fmm_rows; ++i) base = max(base, (int64_t) a.fmm_pos[i]);
        }
        const int64_t tail = base + 1 - a.fmm_local_dec;
        const int64_t avail = tail > 0 ? (tail >> 6) : 0;
        if ((int64_t) page >= avail) return;
    }
    const int lane = (int) threadIdx.x;
    const int n_kv = a.sh.n_kv, kvh = lane >> 4, g8 = lane & 15;
    constexpr int HD_ = 128;
    const int64_t cb = kv_cell_bytes(a.kv_type, n_kv, HD_);
    const int64_t cs = a.kv.cs ? a.kv.cs : cb, vcs = a.kv.vcs ? a.kv.vcs : cb;
    const int64_t cap = a.kv.cap > 0 ? a.kv.cap : (int64_t) 1 << 62;
    float sk[8] = {}, sk2[8] = {}, sv[8] = {};
    for (int t = 0; t < 64; ++t) {
        int64_t pos = (int64_t) page * 64 + t;
        int64_t cell = pos;
        if (cell >= cap || cell < 0) cell %= cap;
        if (cell < 0) cell += cap;
        const char* kp = static_cast<const char*>(a.kv.k) + cell * cs;
        const char* vp = static_cast<const char*>(a.kv.v) + cell * vcs;
        float k[8], v[8];
        fmm_decode_group8<KVKIND>(kp, vp, n_kv, kvh, g8, k, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sk[i] += k[i];
            sk2[i] += k[i] * k[i];
            sv[i] += v[i];
        }
    }
    __half* mu = reinterpret_cast<__half*>(const_cast<uint16_t*>(a.fmm_mu));
    __half* vm = reinterpret_cast<__half*>(const_cast<uint16_t*>(a.fmm_vmean));
    const size_t base = ((size_t) page * n_kv + kvh) * HD_ + (size_t) 8 * g8;
    float tr = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float mk = sk[i] * (1.f / 64.f);
        const float mv = sv[i] * (1.f / 64.f);
        const float var = fmaxf(0.f, sk2[i] * (1.f / 64.f) - mk * mk);
        mu[base + i] = __float2half(mk);
        vm[base + i] = __float2half(mv);
        tr += var;
    }
    tr += __shfl_xor_sync(0xffffffffu, tr, 1);
    tr += __shfl_xor_sync(0xffffffffu, tr, 2);
    tr += __shfl_xor_sync(0xffffffffu, tr, 4);
    tr += __shfl_xor_sync(0xffffffffu, tr, 8);
    if (g8 == 0) const_cast<float*>(a.fmm_trace)[(size_t) page * n_kv + kvh] = tr;
}

template<int KVKIND>
__global__ void __launch_bounds__(128, 2) attn_prompt_volta_hmma_kernel(VoltaPromptArgs a, int rows) {
    constexpr int LD = 68;
    constexpr int HD_ = 128;
    __shared__ __align__(32) half2 Qsh[4][32][LD];
    __shared__ __align__(16) half2 KVsh[32][LD];
    __shared__ __align__(16) float2 ml_sh[4][32];
    __shared__ uint32_t lut[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = 16, n_kv = a.sh.n_kv, kvh = (int) blockIdx.x;
    const int rowg = (int) (gridDim.y - 1 - blockIdx.y);   // longest query positions first (LPT)
    const int row0 = rowg * 8;
    if (row0 >= rows) return;
    if constexpr (KVKIND == 3) {
        for (int i = tid; i < 256; i += 128) {
            const uint32_t lo = prompt_e2m1_bits((uint32_t) i & 15u);
            const uint32_t hi = prompt_e2m1_bits((uint32_t) i >> 4);
            lut[i] = lo | (hi << 16);
        }
    }
    const SegKv cache = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, n_kv, HD_);
    const int64_t cs = cache.cs ? cache.cs : cb, vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    const bool window = a.sh.window > 0;
    // Q: [warp][row = (position&1)*16 + qhead][68 half2], 2 positions x 16 heads a warp.
    for (int rbase = 0; rbase < 128; rbase += 4) {
        const int rrow = rbase + (tid >> 5);
        const int d = (lane & 31) * 4;
        const int t_in = rrow >> 4, hl = rrow & 15;
        const int tok = row0 + t_in, head = kvh * G + hl;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < rows && head < a.sh.n_head)
            v = *reinterpret_cast<const float4*>(a.q + ((size_t) tok * (size_t) a.sh.n_head + (size_t) head) * HD_ + d);
        const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        const int wo = t_in >> 1, rw = ((t_in & 1) << 4) + hl;
        *reinterpret_cast<uint2*>(&Qsh[wo][rw][d >> 1]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();
    int64_t kmin = INT64_MAX, kmax = -1;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int r = row0 + t;
        if (r < rows) {
            const int64_t pos = a.pos0 + r;
            const int64_t lo_t = window ? (pos - (int64_t) a.sh.window + 1 > 0 ? pos - (int64_t) a.sh.window + 1 : 0) : 0;
            kmin = min(kmin, lo_t);
            kmax = max(kmax, pos);
        }
    }
    if (kmax < 0) return;
    const int my_tok = row0 + warp * 2 + (lane >> 4);
    const bool my_ok = my_tok < rows;
    const int64_t my_pos = a.pos0 + my_tok;
    const int64_t my_lo = window ? (my_pos - (int64_t) a.sh.window + 1 > 0 ? my_pos - (int64_t) a.sh.window + 1 : 0) : 0;
    const int pair = tid & 7, plane = tid >> 6, keyA = (tid >> 3) & 7;
    uint2 raw_cw[2];
    uint32_t raw_sc[2];
    bool raw_ok[2];
    uint4 raw_f0[2], raw_f1[2];
    bool raw_f_ok[2];
    auto cell_of = [&](int64_t kp) {
        int64_t cell = kp;
        if (cell >= cap || cell < 0) cell %= cap;
        if (cell < 0) cell += cap;
        return cell;
    };
    auto fetch_n4 = [&](int64_t kb) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= kmin && kp <= kmax;
            raw_ok[pass] = ok;
            if (ok) {
                const int64_t cell = cell_of(kp);
                const char* cellp = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                raw_cw[pass] = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) pair * 8);
                raw_sc[pass] = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                                  (size_t) kvh * (HD_ / kKvGroup4) + (size_t) pair);
            }
        }
    };
    auto store_n4 = [&]() {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (raw_ok[pass]) {
                const uint32_t sh = (uint32_t) __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) raw_sc[pass], __NV_E4M3).x;
                const uint32_t sc2 = sh | (sh << 16);
                const __half2 sc = *reinterpret_cast<const __half2*>(&sc2);
                uint32_t v[8];
                const uint32_t w[2] = {raw_cw[pass].x, raw_cw[pass].y};
#pragma unroll
                for (int ww = 0; ww < 2; ++ww) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t bits = lut[(w[ww] >> (8 * b)) & 0xffu];
                        const __half2 h = *reinterpret_cast<const __half2*>(&bits);
                        const __half2 o = __hmul2(h, sc);
                        v[4 * ww + b] = *reinterpret_cast<const uint32_t*>(&o);
                    }
                }
                o0 = make_uint4(v[0], v[1], v[2], v[3]);
                o1 = make_uint4(v[4], v[5], v[6], v[7]);
            }
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    auto fetch_f16 = [&](int64_t kb) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= kmin && kp <= kmax;
            raw_f_ok[pass] = ok;
            if (ok) {
                const int64_t cell = cell_of(kp);
                const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                const __half* q = reinterpret_cast<const __half*>(p) + (size_t) kvh * HD_ + (size_t) pair * 16;
                raw_f0[pass] = *reinterpret_cast<const uint4*>(q);
                raw_f1[pass] = *reinterpret_cast<const uint4*>(q + 8);
            }
        }
    };
    auto store_f16 = [&]() {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            const uint4 o0 = raw_f_ok[pass] ? raw_f0[pass] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 o1 = raw_f_ok[pass] ? raw_f1[pass] : make_uint4(0u, 0u, 0u, 0u);
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    auto load_tile16 = [&](int64_t kb) {
        if constexpr (KVKIND == 3) {
            fetch_n4(kb);
            store_n4();
        } else if constexpr (KVKIND == 0) {
            fetch_f16(kb);
            store_f16();
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int key = keyA + pass * 8;
                const int64_t kp = kb + key;
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
                if (kp >= kmin && kp <= kmax) {
                    const int64_t cell = cell_of(kp);
                    const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                    if constexpr (KVKIND == 0) {
                        const __half* q = reinterpret_cast<const __half*>(p) + (size_t) kvh * HD_ + (size_t) pair * 16;
                        o0 = *reinterpret_cast<const uint4*>(q);
                        o1 = *reinterpret_cast<const uint4*>(q + 8);
                    } else {
                        o0 = p_dec_kv_group<KVKIND>(p, n_kv, kvh, 2 * pair);
                        o1 = p_dec_kv_group<KVKIND>(p, n_kv, kvh, 2 * pair + 1);
                    }
                }
                uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
    };
    float o_f32[16][8];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int l = 0; l < 8; ++l) o_f32[dt][l] = 0.f;
    float my_m = -1.0e30f, my_l = 0.f;
    const int col_base = lane & 2;
    const bool is_hi = (lane & 2) != 0;
    const bool warp_active = __any_sync(0xffffffffu, my_ok);
    // Full-tile fast path: both tokens of the warp exist and the whole 16-key tile lies in [lo, pos] for both.
    const bool warp_two_tokens = row0 + warp * 2 + 1 < rows;
    const int64_t warp_first_pos = a.pos0 + row0 + warp * 2;
    const int64_t warp_second_pos = warp_first_pos + 1;
    const int64_t warp_lo_late = window ? (warp_second_pos - (int64_t) a.sh.window + 1 > 0 ?
                                              warp_second_pos - (int64_t) a.sh.window + 1 : 0) : 0;
    auto compute_tile = [&](int64_t kb) {
        if (!warp_active) return;
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            p_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            p_load_k_u4(kf, &KVsh[0][dt * 4], LD);
            p_mma_qk8(d0, qf, kf);
            p_load_k_u4(kf, &KVsh[8][dt * 4], LD);
            p_mma_qk8(d1, qf, kf);
        }
        const bool full_tile = warp_two_tokens && kb >= warp_lo_late && kb + 15 <= warp_first_pos;
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
        if (full_tile) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
                m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
            }
        } else {
            const bool tok_ok = my_ok;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                const int64_t kp0 = kb + col_base + (c & 1) + ((c & 2) << 1), kp1 = kp0 + 8;
                const bool ok0 = tok_ok && kp0 >= my_lo && kp0 <= my_pos;
                const bool ok1 = tok_ok && kp1 >= my_lo && kp1 <= my_pos;
                d0[il] = ok0 ? d0[il] : -1.0e30f;
                d0[ih] = ok0 ? d0[ih] : -1.0e30f;
                d1[il] = ok1 ? d1[il] : -1.0e30f;
                d1[ih] = ok1 ? d1[ih] : -1.0e30f;
                m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
                m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
            }
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
        float sum_lo = 0.f, sum_hi = 0.f;
        if (full_tile) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                d0[il] = ex2((d0[il] - new_m_lo) * kLog2e);
                d0[ih] = ex2((d0[ih] - new_m_hi) * kLog2e);
                d1[il] = ex2((d1[il] - new_m_lo) * kLog2e);
                d1[ih] = ex2((d1[ih] - new_m_hi) * kLog2e);
                sum_lo += d0[il] + d1[il];
                sum_hi += d0[ih] + d1[ih];
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                d0[il] = (d0[il] > -1.0e29f) ? ex2((d0[il] - new_m_lo) * kLog2e) : 0.f;
                d0[ih] = (d0[ih] > -1.0e29f) ? ex2((d0[ih] - new_m_hi) * kLog2e) : 0.f;
                d1[il] = (d1[il] > -1.0e29f) ? ex2((d1[il] - new_m_lo) * kLog2e) : 0.f;
                d1[ih] = (d1[ih] > -1.0e29f) ? ex2((d1[ih] - new_m_hi) * kLog2e) : 0.f;
                sum_lo += d0[il] + d1[il];
                sum_hi += d0[ih] + d1[ih];
            }
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? ex2((my_m - new_m) * kLog2e) : 0.f;
        const float a_lo = __shfl_sync(0xffffffffu, alpha, lane & ~2);
        const float a_hi = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
        my_l = my_l * alpha + rsum;
        my_m = new_m;
        half2 pf0[4], pf1[4];
        p_softmax_to_half2(pf0, d0);
        p_softmax_to_half2(pf1, d1);
        const bool any_rescale = __any_sync(0xffffffffu, a_lo != 1.f || a_hi != 1.f);
        if (any_rescale) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                    o_f32[dt][il] *= a_lo;
                    o_f32[dt][ih] *= a_hi;
                }
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            p_load_v(vf, &KVsh[16][dt * 4], LD);
            p_mma_pv8_f32(o_f32[dt], pf0, vf);
            p_load_v(vf, &KVsh[24][dt * 4], LD);
            p_mma_pv8_f32(o_f32[dt], pf1, vf);
        }
    };
    const int64_t kb_first = (kmin >> 4) << 4, kb_last = (kmax >> 4) << 4;
    if constexpr (KVKIND == 3) {
        fetch_n4(kb_first);
        store_n4();
    } else if constexpr (KVKIND == 0) {
        fetch_f16(kb_first);
        store_f16();
    } else {
        load_tile16(kb_first);
    }
    __syncthreads();
    for (int64_t kb = kb_first; kb <= kb_last; kb += 16) {
        const int64_t nextkb = kb + 16;
        const bool has_next = nextkb <= kb_last;
        if (has_next) {
            if constexpr (KVKIND == 3) fetch_n4(nextkb);
            else if constexpr (KVKIND == 0) fetch_f16(nextkb);
        }
        compute_tile(kb);
        if (has_next) {
            __syncthreads();
            if constexpr (KVKIND == 3) {
                store_n4();
            } else if constexpr (KVKIND == 0) {
                store_f16();
            } else {
                load_tile16(nextkb);
            }
            __syncthreads();
        }
    }
    ml_sh[warp][lane] = make_float2(my_m, my_l);
    __syncwarp();
    const int rl = lane & ~2, rh = rl | 2;
    const int head_lo = kvh * G + (rl & 15), head_hi = kvh * G + (rh & 15);
    const int tok_o = row0 + warp * 2 + (rl >> 4);
    if (tok_o < rows && head_lo < a.sh.n_head && head_hi < a.sh.n_head) {
        const float2 ml_lo = ml_sh[warp][rl], ml_hi = ml_sh[warp][rh];
        const float inv_lo = ml_lo.y > 0.f ? 1.f / ml_lo.y : 0.f;
        const float inv_hi = ml_hi.y > 0.f ? 1.f / ml_hi.y : 0.f;
        const float* gl = a.gate + (size_t) tok_o * (size_t) a.ld_gate;
        float* ol = a.out + (size_t) tok_o * (size_t) a.sh.n_head * HD_;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                const int dim = dt * 8 + col_base + (c & 1) + ((c & 2) << 1);
                const float glo = gl[(size_t) head_lo * HD_ + (size_t) dim];
                const float ghi = gl[(size_t) head_hi * HD_ + (size_t) dim];
                ol[(size_t) head_lo * HD_ + (size_t) dim] =
                    o_f32[dt][il] * inv_lo / (1.f + ex2(-glo * kLog2e));
                ol[(size_t) head_hi * HD_ + (size_t) dim] =
                    o_f32[dt][ih] * inv_hi / (1.f + ex2(-ghi * kLog2e));
            }
        }
    }
}

// (Lapilli, V100) Long-prompt FMM page reader, split in two kernels so the attention kernel keeps the exact
// kernel's register budget:
//   1. attn_prompt_volta_fmm_rank_kernel: ranks contiguous 64-token pages by their share of the page-only softmax
//      (mean keys + isotropic variance bonus) and writes the top pages per query block into the workspace.
//   2. attn_prompt_volta_fmm_kernel: exact sink and local tail, far-field through every page mean, removes the
//      selected pages' mean contribution, then reads the selected pages' tokens exactly.
// Derived from the FMM-2 page reader of ddominet/volta-revival-dense (Apache-2.0), adapted to Basalt's quantized
// cells and m8n8k4 layout.
__global__ void __launch_bounds__(128, 2) attn_prompt_volta_fmm_rank_kernel(VoltaPromptArgs a, int rows) {
    constexpr int LD = 68;
    constexpr int HD_ = 128;
    __shared__ __align__(32) half2 Qsh[4][32][LD];
    __shared__ __align__(16) half2 Ksh[16][LD];
    __shared__ float tile_mass[4][16];
    __shared__ int s_info[16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = 16, n_kv = a.sh.n_kv, kvh = (int) blockIdx.x;
    const int rowg = (int) (gridDim.y - 1 - blockIdx.y);
    const int row0 = rowg * 8;
    if (row0 >= rows) return;
    const int cta_index = rowg * 2 + kvh;
    int* sel_cnt = a.fmm_sel_cnt + cta_index;
    uint16_t* sel = a.fmm_sel + (size_t) cta_index * (size_t) a.fmm_sel_stride;
    const int64_t cta_pos_hi = a.pos0 + min(row0 + 7, rows - 1);
    bool use_fmm = a.fmm_mu && a.fmm_trace && a.fmm_mass && a.fmm_sel && a.fmm_sel_cnt &&
                   cta_pos_hi >= a.fmm_min_pos;
    int page_limit = 0;
    if (use_fmm) {
        const int64_t tail_len = min((int64_t) a.fmm_local, cta_pos_hi + 1);
        const int64_t tail_start = cta_pos_hi + 1 - tail_len;
        const int64_t tail_page_start = (tail_start > 0 ? tail_start >> 6 : 0) << 6;
        if (tail_page_start > 64) page_limit = (int) (tail_page_start >> 6);
        else use_fmm = false;
        if (page_limit > a.fmm_page_limit) page_limit = a.fmm_page_limit;
        if (page_limit <= 1) use_fmm = false;
    }
    if (!use_fmm) {
        if (tid == 0) *sel_cnt = 0;
        return;
    }
    for (int rbase = 0; rbase < 128; rbase += 4) {
        const int rrow = rbase + (tid >> 5);
        const int d = (lane & 31) * 4;
        const int t_in = rrow >> 4, hl = rrow & 15;
        const int tok = row0 + t_in, head = kvh * G + hl;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < rows && head < a.sh.n_head)
            v = *reinterpret_cast<const float4*>(a.q + ((size_t) tok * (size_t) a.sh.n_head + (size_t) head) * HD_ + d);
        const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        const int wo = t_in >> 1, rw = ((t_in & 1) << 4) + hl;
        *reinterpret_cast<uint2*>(&Qsh[wo][rw][d >> 1]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();
    const int col_base = lane & 2;
    const bool is_hi = (lane & 2) != 0;
    const int pair = tid & 7, plane = tid >> 6, keyA = (tid >> 3) & 7;
    auto load_mu16 = [&](int pb) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            const int page = pb + key;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (plane == 0 && page >= 1 && page < page_limit) {
                const __half* row = reinterpret_cast<const __half*>(a.fmm_mu) +
                                    ((size_t) page * n_kv + kvh) * HD_ + (size_t) pair * 16;
                o0 = *reinterpret_cast<const uint4*>(row);
                o1 = *reinterpret_cast<const uint4*>(row + 8);
            }
            if (plane == 0) {
                uint4* dst = reinterpret_cast<uint4*>(&Ksh[key][pair * 8]);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
    };
    const float log64 = 1.3862943611198906f;
    auto adjust = [&](int pb, float (&d0)[8], float (&d1)[8]) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
            const int p0 = pb + col_base + (c & 1) + ((c & 2) << 1), p1 = p0 + 8;
            const bool ok0 = p0 >= 1 && p0 < page_limit, ok1 = p1 >= 1 && p1 < page_limit;
            const float b0 = ok0 ? log64 + fminf(a.fmm_var_gain * a.fmm_trace[(size_t) p0 * n_kv + kvh], a.fmm_var_clamp) : 0.f;
            const float b1 = ok1 ? log64 + fminf(a.fmm_var_gain * a.fmm_trace[(size_t) p1 * n_kv + kvh], a.fmm_var_clamp) : 0.f;
            d0[il] = ok0 ? d0[il] + b0 : -1.0e30f;
            d0[ih] = ok0 ? d0[ih] + b0 : -1.0e30f;
            d1[il] = ok1 ? d1[il] + b1 : -1.0e30f;
            d1[ih] = ok1 ? d1[ih] + b1 : -1.0e30f;
        }
    };
    auto qk_pages = [&](int pb, float (&d0)[8], float (&d1)[8]) {
#pragma unroll
        for (int i = 0; i < 8; ++i) d0[i] = d1[i] = 0.f;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            p_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            p_load_k_u4(kf, &Ksh[0][dt * 4], LD);
            p_mma_qk8(d0, qf, kf);
            p_load_k_u4(kf, &Ksh[8][dt * 4], LD);
            p_mma_qk8(d1, qf, kf);
        }
        adjust(pb, d0, d1);
    };
    // pass 1: page-only online softmax -> per-row max and normaliser
    float my_m = -1.0e30f, my_l = 0.f;
    for (int pb = 1; pb < page_limit; pb += 16) {
        load_mu16(pb);
        __syncthreads();
        float d0[8], d1[8];
        qk_pages(pb, d0, d1);
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
            m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
            m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
        float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
            const float w0l = d0[il] > -1.0e29f ? ex2((d0[il] - new_m_lo) * kLog2e) : 0.f;
            const float w1l = d1[il] > -1.0e29f ? ex2((d1[il] - new_m_lo) * kLog2e) : 0.f;
            const float w0h = d0[ih] > -1.0e29f ? ex2((d0[ih] - new_m_hi) * kLog2e) : 0.f;
            const float w1h = d1[ih] > -1.0e29f ? ex2((d1[ih] - new_m_hi) * kLog2e) : 0.f;
            sum_lo += w0l + w1l;
            sum_hi += w0h + w1h;
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? ex2((my_m - new_m) * kLog2e) : 0.f;
        my_l = my_l * alpha + rsum;
        my_m = new_m;
        __syncthreads();
    }
    const float m_lo0 = __shfl_sync(0xffffffffu, my_m, lane & ~2);
    const float m_hi0 = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
    const float l_lo0 = __shfl_sync(0xffffffffu, my_l, lane & ~2);
    const float l_hi0 = __shfl_sync(0xffffffffu, my_l, (lane & ~2) | 2);
    const float inv_lo = 1.f / fmaxf(l_lo0, 1e-30f);
    const float inv_hi = 1.f / fmaxf(l_hi0, 1e-30f);
    float* mass = a.fmm_mass + (size_t) cta_index * (size_t) a.fmm_stride;
    // pass 2: normalized page shares, summed over the block's query rows and heads
    for (int pb = 1; pb < page_limit; pb += 16) {
        load_mu16(pb);
        __syncthreads();
        float d0[8], d1[8];
        qk_pages(pb, d0, d1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
            float v0 = (d0[il] > -1.0e29f ? ex2((d0[il] - m_lo0) * kLog2e) : 0.f) * inv_lo +
                       (d0[ih] > -1.0e29f ? ex2((d0[ih] - m_hi0) * kLog2e) : 0.f) * inv_hi;
            float v1 = (d1[il] > -1.0e29f ? ex2((d1[il] - m_lo0) * kLog2e) : 0.f) * inv_lo +
                       (d1[ih] > -1.0e29f ? ex2((d1[ih] - m_hi0) * kLog2e) : 0.f) * inv_hi;
            v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
            v0 += __shfl_xor_sync(0xffffffffu, v0, 16);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 1);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
            v1 += __shfl_xor_sync(0xffffffffu, v1, 16);
            if ((lane & ~2) == 0) {
                const int k0 = col_base + (c & 1) + ((c & 2) << 1);
                tile_mass[warp][k0] = v0;
                tile_mass[warp][k0 + 8] = v1;
            }
        }
        __syncthreads();
        if (tid < 16) {
            float t = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) t += tile_mass[w][tid];
            if (pb + tid < a.fmm_stride) mass[pb + tid] = t;
        }
        __syncthreads();
    }
    // select the pages with the largest shares (histogram cut over log2(share))
    const int n_far = page_limit - 1;
    int want = a.fmm_top_pages;
    if (want > 1024) want = 1024;
    if (want > n_far) want = n_far;
    int n_sel = 0;
    if (want > 0) {
        int* bins = reinterpret_cast<int*>(&Ksh[0][0]);   // 512 bins fit in 4352 B
        int* above = bins + 512;                           // [128]
        int* at_cut = above + 128;                         // [128]
        for (int i = tid; i < 512; i += 128) bins[i] = 0;
        __syncthreads();
        const int p0 = 1 + (int) ((int64_t) tid * n_far / 128);
        const int p1 = 1 + (int) ((int64_t) (tid + 1) * n_far / 128);
        auto bin_of = [&](int p) {
            return min(511, max(0, (int) ((log2f(fmaxf(mass[p], 1e-30f)) + 32.0f) * 12.8f)));
        };
        for (int p = p0; p < p1; ++p) atomicAdd(&bins[bin_of(p)], 1);
        __syncthreads();
        if (tid == 0) {
            int b = 511, n = 0;
            while (b > 0 && n + bins[b] <= want) { n += bins[b--]; }
            s_info[0] = b;
            s_info[1] = n;
        }
        __syncthreads();
        const int cut = s_info[0], n_above = min(s_info[1], want);
        {
            int na = 0, nc = 0;
            for (int p = p0; p < p1; ++p) {
                const int b = bin_of(p);
                na += b > cut;
                nc += b == cut;
            }
            above[tid] = na;
            at_cut[tid] = nc;
        }
        __syncthreads();
        if (tid == 0) {
            int sa = 0, sc = 0;
            for (int i = 0; i < 128; ++i) {
                const int ta = above[i], tc = at_cut[i];
                above[i] = sa;
                at_cut[i] = sc;
                sa += ta;
                sc += tc;
            }
            s_info[2] = min(want, n_above + sc);
        }
        __syncthreads();
        {
            int ia = above[tid], ic = n_above + at_cut[tid];
            for (int p = p0; p < p1; ++p) {
                const int b = bin_of(p);
                if (b > cut) { if (ia < want) sel[ia] = (uint16_t) p; ++ia; }
                else if (b == cut) { if (ic < want) sel[ic] = (uint16_t) p; ++ic; }
            }
        }
        __syncthreads();
        n_sel = s_info[2];
    }
    if (tid == 0) *sel_cnt = n_sel;
}

template<int KVKIND>
__global__ void __launch_bounds__(128, 2) attn_prompt_volta_fmm_kernel(VoltaPromptArgs a, int rows) {
    constexpr int LD = 68;
    constexpr int HD_ = 128;
    __shared__ __align__(32) half2 Qsh[4][32][LD];
    __shared__ __align__(16) half2 KVsh[32][LD];
    __shared__ __align__(16) float2 ml_sh[4][32];
    __shared__ uint32_t lut[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = 16, n_kv = a.sh.n_kv, kvh = (int) blockIdx.x;
    const int rowg = (int) (gridDim.y - 1 - blockIdx.y);
    const int row0 = rowg * 8;
    if (row0 >= rows) return;
    if constexpr (KVKIND == 3) {
        for (int i = tid; i < 256; i += 128) {
            const uint32_t lo = prompt_e2m1_bits((uint32_t) i & 15u);
            const uint32_t hi = prompt_e2m1_bits((uint32_t) i >> 4);
            lut[i] = lo | (hi << 16);
        }
    }
    const SegKv cache = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, n_kv, HD_);
    const int64_t cs = cache.cs ? cache.cs : cb, vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    for (int rbase = 0; rbase < 128; rbase += 4) {
        const int rrow = rbase + (tid >> 5);
        const int d = (lane & 31) * 4;
        const int t_in = rrow >> 4, hl = rrow & 15;
        const int tok = row0 + t_in, head = kvh * G + hl;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < rows && head < a.sh.n_head)
            v = *reinterpret_cast<const float4*>(a.q + ((size_t) tok * (size_t) a.sh.n_head + (size_t) head) * HD_ + d);
        const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        const int wo = t_in >> 1, rw = ((t_in & 1) << 4) + hl;
        *reinterpret_cast<uint2*>(&Qsh[wo][rw][d >> 1]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();
    int64_t kmin = INT64_MAX, kmax = -1;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int r = row0 + t;
        if (r < rows) {
            const int64_t pos = a.pos0 + r;
            const int64_t lo_t = a.sh.window > 0 ? (pos - (int64_t) a.sh.window + 1 > 0 ? pos - (int64_t) a.sh.window + 1 : 0) : 0;
            kmin = min(kmin, lo_t);
            kmax = max(kmax, pos);
        }
    }
    if (kmax < 0) return;
    const int my_tok = row0 + warp * 2 + (lane >> 4);
    const bool my_ok = my_tok < rows;
    const int64_t my_pos = a.pos0 + my_tok;
    const int64_t my_lo = a.sh.window > 0 ? (my_pos - (int64_t) a.sh.window + 1 > 0 ? my_pos - (int64_t) a.sh.window + 1 : 0) : 0;
    const int pair = tid & 7, plane = tid >> 6, keyA = (tid >> 3) & 7;
    uint2 raw_cw[2];
    uint32_t raw_sc[2];
    bool raw_ok[2];
    uint4 raw_f0[2], raw_f1[2];
    bool raw_f_ok[2];
    auto cell_of = [&](int64_t kp) {
        int64_t cell = kp;
        if (cell >= cap || cell < 0) cell %= cap;
        if (cell < 0) cell += cap;
        return cell;
    };
    auto fetch_n4 = [&](int64_t kb) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= kmin && kp <= kmax;
            raw_ok[pass] = ok;
            if (ok) {
                const int64_t cell = cell_of(kp);
                const char* cellp = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                raw_cw[pass] = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) pair * 8);
                raw_sc[pass] = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                                     (size_t) kvh * (HD_ / kKvGroup4) + (size_t) pair);
            }
        }
    };
    auto store_n4 = [&]() {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (raw_ok[pass]) {
                const uint32_t sh = (uint32_t) __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) raw_sc[pass], __NV_E4M3).x;
                const uint32_t sc2 = sh | (sh << 16);
                const __half2 sc = *reinterpret_cast<const __half2*>(&sc2);
                uint32_t v[8];
                const uint32_t w[2] = {raw_cw[pass].x, raw_cw[pass].y};
#pragma unroll
                for (int ww = 0; ww < 2; ++ww) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t bits = lut[(w[ww] >> (8 * b)) & 0xffu];
                        const __half2 h = *reinterpret_cast<const __half2*>(&bits);
                        const __half2 o = __hmul2(h, sc);
                        v[4 * ww + b] = *reinterpret_cast<const uint32_t*>(&o);
                    }
                }
                o0 = make_uint4(v[0], v[1], v[2], v[3]);
                o1 = make_uint4(v[4], v[5], v[6], v[7]);
            }
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    auto fetch_f16 = [&](int64_t kb) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= kmin && kp <= kmax;
            raw_f_ok[pass] = ok;
            if (ok) {
                const int64_t cell = cell_of(kp);
                const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                const __half* q = reinterpret_cast<const __half*>(p) + (size_t) kvh * HD_ + (size_t) pair * 16;
                raw_f0[pass] = *reinterpret_cast<const uint4*>(q);
                raw_f1[pass] = *reinterpret_cast<const uint4*>(q + 8);
            }
        }
    };
    auto store_f16 = [&]() {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            const uint4 o0 = raw_f_ok[pass] ? raw_f0[pass] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 o1 = raw_f_ok[pass] ? raw_f1[pass] : make_uint4(0u, 0u, 0u, 0u);
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    auto load_tile16 = [&](int64_t kb) {
        if constexpr (KVKIND == 3) {
            fetch_n4(kb);
            store_n4();
        } else if constexpr (KVKIND == 0) {
            fetch_f16(kb);
            store_f16();
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int key = keyA + pass * 8;
                const int64_t kp = kb + key;
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
                if (kp >= kmin && kp <= kmax) {
                    const int64_t cell = cell_of(kp);
                    const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                    if constexpr (KVKIND == 0) {
                        const __half* q = reinterpret_cast<const __half*>(p) + (size_t) kvh * HD_ + (size_t) pair * 16;
                        o0 = *reinterpret_cast<const uint4*>(q);
                        o1 = *reinterpret_cast<const uint4*>(q + 8);
                    } else {
                        o0 = p_dec_kv_group<KVKIND>(p, n_kv, kvh, 2 * pair);
                        o1 = p_dec_kv_group<KVKIND>(p, n_kv, kvh, 2 * pair + 1);
                    }
                }
                uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
    };
    auto load_pages16 = [&](int pb, int limit) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            const int page = pb + key;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (page >= 1 && page < limit) {
                const __half* row = reinterpret_cast<const __half*>(plane ? a.fmm_vmean : a.fmm_mu) +
                                    ((size_t) page * n_kv + kvh) * HD_ + (size_t) pair * 16;
                o0 = *reinterpret_cast<const uint4*>(row);
                o1 = *reinterpret_cast<const uint4*>(row + 8);
            }
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    auto load_selected_pages16 = [&](const uint16_t* sel, int sb, int n_sel) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (sb + key < n_sel) {
                const int page = (int) sel[sb + key];
                const __half* row = reinterpret_cast<const __half*>(plane ? a.fmm_vmean : a.fmm_mu) +
                                    ((size_t) page * n_kv + kvh) * HD_ + (size_t) pair * 16;
                o0 = *reinterpret_cast<const uint4*>(row);
                o1 = *reinterpret_cast<const uint4*>(row + 8);
            }
            uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
            dst[0] = o0;
            dst[1] = o1;
        }
    };
    float o_f32[16][8];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int l = 0; l < 8; ++l) o_f32[dt][l] = 0.f;
    float my_m = -1.0e30f, my_l = 0.f;
    const int col_base = lane & 2;
    const bool is_hi = (lane & 2) != 0;
    const bool warp_active = __any_sync(0xffffffffu, my_ok);
    const bool warp_two_tokens = row0 + warp * 2 + 1 < rows;
    const int64_t warp_first_pos = a.pos0 + row0 + warp * 2;
    const int64_t warp_second_pos = warp_first_pos + 1;
    const int64_t warp_lo_late = a.sh.window > 0 ? (warp_second_pos - (int64_t) a.sh.window + 1 > 0 ?
                                              warp_second_pos - (int64_t) a.sh.window + 1 : 0) : 0;
    auto compute_exact = [&](int64_t kb) {
        if (!warp_active) return;
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            p_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            p_load_k_u4(kf, &KVsh[0][dt * 4], LD);
            p_mma_qk8(d0, qf, kf);
            p_load_k_u4(kf, &KVsh[8][dt * 4], LD);
            p_mma_qk8(d1, qf, kf);
        }
        const bool full_tile = warp_two_tokens && kb >= warp_lo_late && kb + 15 <= warp_first_pos;
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
        if (full_tile) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
                m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
            }
        } else {
            const bool tok_ok = my_ok;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                const int64_t kp0 = kb + col_base + (c & 1) + ((c & 2) << 1), kp1 = kp0 + 8;
                const bool ok0 = tok_ok && kp0 >= my_lo && kp0 <= my_pos;
                const bool ok1 = tok_ok && kp1 >= my_lo && kp1 <= my_pos;
                d0[il] = ok0 ? d0[il] : -1.0e30f;
                d0[ih] = ok0 ? d0[ih] : -1.0e30f;
                d1[il] = ok1 ? d1[il] : -1.0e30f;
                d1[ih] = ok1 ? d1[ih] : -1.0e30f;
                m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
                m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
            }
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
        float sum_lo = 0.f, sum_hi = 0.f;
        if (full_tile) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                d0[il] = ex2((d0[il] - new_m_lo) * kLog2e);
                d0[ih] = ex2((d0[ih] - new_m_hi) * kLog2e);
                d1[il] = ex2((d1[il] - new_m_lo) * kLog2e);
                d1[ih] = ex2((d1[ih] - new_m_hi) * kLog2e);
                sum_lo += d0[il] + d1[il];
                sum_hi += d0[ih] + d1[ih];
            }
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                d0[il] = (d0[il] > -1.0e29f) ? ex2((d0[il] - new_m_lo) * kLog2e) : 0.f;
                d0[ih] = (d0[ih] > -1.0e29f) ? ex2((d0[ih] - new_m_hi) * kLog2e) : 0.f;
                d1[il] = (d1[il] > -1.0e29f) ? ex2((d1[il] - new_m_lo) * kLog2e) : 0.f;
                d1[ih] = (d1[ih] > -1.0e29f) ? ex2((d1[ih] - new_m_hi) * kLog2e) : 0.f;
                sum_lo += d0[il] + d1[il];
                sum_hi += d0[ih] + d1[ih];
            }
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? ex2((my_m - new_m) * kLog2e) : 0.f;
        const float a_lo = __shfl_sync(0xffffffffu, alpha, lane & ~2);
        const float a_hi = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
        my_l = my_l * alpha + rsum;
        my_m = new_m;
        half2 pf0[4], pf1[4];
        p_softmax_to_half2(pf0, d0);
        p_softmax_to_half2(pf1, d1);
        const bool any_rescale = __any_sync(0xffffffffu, a_lo != 1.f || a_hi != 1.f);
        if (any_rescale) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                    o_f32[dt][il] *= a_lo;
                    o_f32[dt][ih] *= a_hi;
                }
            }
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            p_load_v(vf, &KVsh[16][dt * 4], LD);
            p_mma_pv8_f32(o_f32[dt], pf0, vf);
            p_load_v(vf, &KVsh[24][dt * 4], LD);
            p_mma_pv8_f32(o_f32[dt], pf1, vf);
        }
    };
    auto run_exact_linear = [&](int64_t kb_first, int64_t kb_last) {
        if (kb_first > kb_last) return;
        if constexpr (KVKIND == 3) fetch_n4(kb_first);
        else if constexpr (KVKIND == 0) fetch_f16(kb_first);
        else load_tile16(kb_first);
        if constexpr (KVKIND == 3) store_n4();
        else if constexpr (KVKIND == 0) store_f16();
        __syncthreads();
        for (int64_t kb = kb_first; kb <= kb_last; kb += 16) {
            const int64_t nextkb = kb + 16;
            const bool has_next = nextkb <= kb_last;
            if (has_next) {
                if constexpr (KVKIND == 3) fetch_n4(nextkb);
                else if constexpr (KVKIND == 0) fetch_f16(nextkb);
            }
            compute_exact(kb);
            if (has_next) {
                __syncthreads();
                if constexpr (KVKIND == 3) store_n4();
                else if constexpr (KVKIND == 0) store_f16();
                else load_tile16(nextkb);
                __syncthreads();
            }
        }
    };
    const int64_t cta_pos_hi = a.pos0 + min(row0 + 7, rows - 1);
    bool use_fmm = a.fmm_mu && a.fmm_vmean && a.fmm_trace && a.fmm_sel && a.fmm_sel_cnt &&
                   cta_pos_hi >= a.fmm_min_pos;
    int page_limit = 0;
    int64_t tail_page_start = 0;
    if (use_fmm) {
        const int64_t tail_len = min((int64_t) a.fmm_local, cta_pos_hi + 1);
        const int64_t tail_start = cta_pos_hi + 1 - tail_len;
        tail_page_start = (tail_start > 0 ? tail_start >> 6 : 0) << 6;
        if (tail_page_start > 64) page_limit = (int) (tail_page_start >> 6);
        else use_fmm = false;
        if (page_limit > a.fmm_page_limit) page_limit = a.fmm_page_limit;
        if (page_limit <= 1) use_fmm = false;
    }
    const int64_t kb_last = (kmax >> 4) << 4;
    if (!use_fmm) {
        run_exact_linear((kmin >> 4) << 4, kb_last);
    } else {
        const float log64 = 1.3862943611198906f;
        const int cta_index = rowg * 2 + kvh;
        const uint16_t* sel = a.fmm_sel + (size_t) cta_index * (size_t) a.fmm_sel_stride;
        const int n_sel = a.fmm_sel_cnt[cta_index];
        auto adjust_pages = [&](int pb, int limit, bool indirect, const uint16_t* selp, int sb, int n_s,
                                float (&d0)[8], float (&d1)[8]) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                const int k0 = col_base + (c & 1) + ((c & 2) << 1), k1 = k0 + 8;
                const int p0 = indirect ? (sb + k0 < n_s ? (int) selp[sb + k0] : -1) : pb + k0;
                const int p1 = indirect ? (sb + k1 < n_s ? (int) selp[sb + k1] : -1) : pb + k1;
                const bool ok0 = p0 >= 1 && p0 < limit;
                const bool ok1 = p1 >= 1 && p1 < limit;
                const float b0 = ok0 ? log64 + fminf(a.fmm_var_gain * a.fmm_trace[(size_t) p0 * n_kv + kvh], a.fmm_var_clamp) : 0.f;
                const float b1 = ok1 ? log64 + fminf(a.fmm_var_gain * a.fmm_trace[(size_t) p1 * n_kv + kvh], a.fmm_var_clamp) : 0.f;
                d0[il] = ok0 ? d0[il] + b0 : -1.0e30f;
                d0[ih] = ok0 ? d0[ih] + b0 : -1.0e30f;
                d1[il] = ok1 ? d1[il] + b1 : -1.0e30f;
                d1[ih] = ok1 ? d1[ih] + b1 : -1.0e30f;
            }
        };
        auto qk_pages = [&](float (&d0)[8], float (&d1)[8]) {
#pragma unroll
            for (int i = 0; i < 8; ++i) d0[i] = d1[i] = 0.f;
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 qf[4], kf[4];
                p_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
                p_load_k_u4(kf, &KVsh[0][dt * 4], LD);
                p_mma_qk8(d0, qf, kf);
                p_load_k_u4(kf, &KVsh[8][dt * 4], LD);
                p_mma_qk8(d1, qf, kf);
            }
        };
        run_exact_linear(0, 48);
        run_exact_linear(tail_page_start, kb_last);
        // far-field through all page means
        for (int pb = 1; pb < page_limit; pb += 16) {
            load_pages16(pb, page_limit);
            __syncthreads();
            float d0[8], d1[8];
            qk_pages(d0, d1);
            adjust_pages(pb, page_limit, false, nullptr, 0, 0, d0, d1);
            float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                m_lo = fmaxf(m_lo, fmaxf(d0[il], d1[il]));
                m_hi = fmaxf(m_hi, fmaxf(d0[ih], d1[ih]));
            }
            m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
            m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
            const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
            const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
            const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
            float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                d0[il] = (d0[il] > -1.0e29f) ? ex2((d0[il] - new_m_lo) * kLog2e) : 0.f;
                d0[ih] = (d0[ih] > -1.0e29f) ? ex2((d0[ih] - new_m_hi) * kLog2e) : 0.f;
                d1[il] = (d1[il] > -1.0e29f) ? ex2((d1[il] - new_m_lo) * kLog2e) : 0.f;
                d1[ih] = (d1[ih] > -1.0e29f) ? ex2((d1[ih] - new_m_hi) * kLog2e) : 0.f;
                sum_lo += d0[il] + d1[il];
                sum_hi += d0[ih] + d1[ih];
            }
            sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
            sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
            const float new_m = is_hi ? new_m_hi : new_m_lo;
            const float rsum = is_hi ? sum_hi : sum_lo;
            const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? ex2((my_m - new_m) * kLog2e) : 0.f;
            const float a_lo = __shfl_sync(0xffffffffu, alpha, lane & ~2);
            const float a_hi = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
            my_l = my_l * alpha + rsum;
            my_m = new_m;
            half2 pf0[4], pf1[4];
            p_softmax_to_half2(pf0, d0);
            p_softmax_to_half2(pf1, d1);
            if (__any_sync(0xffffffffu, a_lo != 1.f || a_hi != 1.f)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                        o_f32[dt][il] *= a_lo;
                        o_f32[dt][ih] *= a_hi;
                    }
                }
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                half2 vf[4];
                p_load_v(vf, &KVsh[16][dt * 4], LD);
                p_mma_pv8_f32(o_f32[dt], pf0, vf);
                p_load_v(vf, &KVsh[24][dt * 4], LD);
                p_mma_pv8_f32(o_f32[dt], pf1, vf);
            }
            __syncthreads();
        }
        if (n_sel > 0) {
            const float cur_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
            const float cur_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
            for (int sb = 0; sb < n_sel; sb += 16) {
                load_selected_pages16(sel, sb, n_sel);
                __syncthreads();
                float d0[8], d1[8];
                qk_pages(d0, d1);
                adjust_pages(0, page_limit, true, sel, sb, n_sel, d0, d1);
                float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                    const float w0l = d0[il] > -1.0e29f ? ex2((d0[il] - cur_m_lo) * kLog2e) : 0.f;
                    const float w1l = d1[il] > -1.0e29f ? ex2((d1[il] - cur_m_lo) * kLog2e) : 0.f;
                    const float w0h = d0[ih] > -1.0e29f ? ex2((d0[ih] - cur_m_hi) * kLog2e) : 0.f;
                    const float w1h = d1[ih] > -1.0e29f ? ex2((d1[ih] - cur_m_hi) * kLog2e) : 0.f;
                    sum_lo += w0l + w1l;
                    sum_hi += w0h + w1h;
                    d0[il] = -w0l;
                    d1[il] = -w1l;
                    d0[ih] = -w0h;
                    d1[ih] = -w1h;
                }
                sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
                sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
                my_l -= is_hi ? sum_hi : sum_lo;
                half2 pf0[4], pf1[4];
                p_softmax_to_half2(pf0, d0);
                p_softmax_to_half2(pf1, d1);
#pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    half2 vf[4];
                    p_load_v(vf, &KVsh[16][dt * 4], LD);
                    p_mma_pv8_f32(o_f32[dt], pf0, vf);
                    p_load_v(vf, &KVsh[24][dt * 4], LD);
                    p_mma_pv8_f32(o_f32[dt], pf1, vf);
                }
                __syncthreads();
            }
            const int n_tiles = n_sel * 4;
            auto tile_kb = [&](int u) -> int64_t { return (int64_t) sel[u >> 2] * 64 + (int64_t) ((u & 3) * 16); };
            const int64_t kb0 = tile_kb(0);
            if constexpr (KVKIND == 3) fetch_n4(kb0);
            else if constexpr (KVKIND == 0) fetch_f16(kb0);
            else load_tile16(kb0);
            if constexpr (KVKIND == 3) store_n4();
            else if constexpr (KVKIND == 0) store_f16();
            __syncthreads();
            for (int u = 0; u < n_tiles; ++u) {
                const int64_t kb = tile_kb(u);
                const bool has_next = u + 1 < n_tiles;
                const int64_t nextkb = has_next ? tile_kb(u + 1) : kb;
                if (has_next) {
                    if constexpr (KVKIND == 3) fetch_n4(nextkb);
                    else if constexpr (KVKIND == 0) fetch_f16(nextkb);
                }
                compute_exact(kb);
                if (has_next) {
                    __syncthreads();
                    if constexpr (KVKIND == 3) store_n4();
                    else if constexpr (KVKIND == 0) store_f16();
                    else load_tile16(nextkb);
                    __syncthreads();
                }
            }
        }
    }
    ml_sh[warp][lane] = make_float2(my_m, my_l);
    __syncwarp();
    const int rl = lane & ~2, rh = rl | 2;
    const int head_lo = kvh * G + (rl & 15), head_hi = kvh * G + (rh & 15);
    const int tok_o = row0 + warp * 2 + (rl >> 4);
    if (tok_o < rows && head_lo < a.sh.n_head && head_hi < a.sh.n_head) {
        const float2 ml_lo = ml_sh[warp][rl], ml_hi = ml_sh[warp][rh];
        const float inv_lo = ml_lo.y > 0.f ? 1.f / ml_lo.y : 0.f;
        const float inv_hi = ml_hi.y > 0.f ? 1.f / ml_hi.y : 0.f;
        const float* gl = a.gate + (size_t) tok_o * (size_t) a.ld_gate;
        float* ol = a.out + (size_t) tok_o * (size_t) a.sh.n_head * HD_;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
                const int dim = dt * 8 + col_base + (c & 1) + ((c & 2) << 1);
                const float glo = gl[(size_t) head_lo * HD_ + (size_t) dim];
                const float ghi = gl[(size_t) head_hi * HD_ + (size_t) dim];
                ol[(size_t) head_lo * HD_ + (size_t) dim] =
                    o_f32[dt][il] * inv_lo / (1.f + ex2(-glo * kLog2e));
                ol[(size_t) head_hi * HD_ + (size_t) dim] =
                    o_f32[dt][ih] * inv_hi / (1.f + ex2(-ghi * kLog2e));
            }
        }
    }
}

void attn_prompt_volta(const AttnPrompt& p, int rows, cudaStream_t st) {
    SegKv kv = p.kv;
    const int64_t cb = kv_cell_bytes(p.kv_type, p.sh.n_kv, HD);
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    VoltaPromptArgs a;
    a.q = p.q; a.pos0 = p.pos0; a.gate = p.gate; a.ld_gate = p.ld_gate;
    a.sh = p.sh; a.kv_type = p.kv_type; a.kv = kv; a.out = p.out;
    a.fmm_mu = p.fmm.mu; a.fmm_vmean = p.fmm.vmean; a.fmm_trace = p.fmm.trace; a.fmm_mass = p.fmm.mass;
    a.fmm_stride = p.fmm.mass_stride; a.fmm_sel = p.fmm.sel; a.fmm_sel_stride = p.fmm.sel_stride;
    a.fmm_sel_cnt = p.fmm.sel_cnt; a.fmm_page_limit = p.fmm.page_limit; a.fmm_top_pages = p.fmm.top_pages;
    a.fmm_min_pos = p.fmm.min_pos; a.fmm_local = p.fmm.local > 0 ? p.fmm.local : 1024; a.fmm_var_gain = p.fmm.var_gain;
    a.fmm_var_clamp = p.fmm.var_clamp;
    const int G = p.sh.n_head / p.sh.n_kv;
    const bool wmma_ok = p.sh.hd == HD && p.sh.n_head % 4 == 0 && G >= 4 && G % 4 == 0 &&
                         (!(p.sh.window > 0) || kv.cap > 0) &&
                         (p.kv_type == KvType::F16 || p.kv_type == KvType::I8 || p.kv_type == KvType::F8 ||
                          p.kv_type == KvType::N4);
    if (wmma_ok) {
        static const bool force_wmma = []() {
            const char* e = getenv("MUSE_PROMPT_WMMA");
            return e && e[0] == '1';
        }();
        if (G == 16 && a.sh.n_head == G * a.sh.n_kv && !force_wmma) {
            const dim3 grid((unsigned) a.sh.n_kv, (unsigned) ((rows + 7) / 8));
            const bool use_fmm = a.fmm_mu && a.fmm_vmean && a.fmm_trace && a.fmm_mass && a.fmm_sel && a.fmm_sel_cnt &&
                                 a.fmm_top_pages > 0 && p.sh.window == 0 && p.pos0 + rows > (int64_t) a.fmm_min_pos;
            if (use_fmm) {
                attn_prompt_volta_fmm_rank_kernel<<<grid, 128, 0, st>>>(a, rows);
                if (p.kv_type == KvType::F16) attn_prompt_volta_fmm_kernel<0><<<grid, 128, 0, st>>>(a, rows);
                else if (p.kv_type == KvType::I8) attn_prompt_volta_fmm_kernel<1><<<grid, 128, 0, st>>>(a, rows);
                else if (p.kv_type == KvType::F8) attn_prompt_volta_fmm_kernel<2><<<grid, 128, 0, st>>>(a, rows);
                else attn_prompt_volta_fmm_kernel<3><<<grid, 128, 0, st>>>(a, rows);
            } else if (p.kv_type == KvType::F16) attn_prompt_volta_hmma_kernel<0><<<grid, 128, 0, st>>>(a, rows);
            else if (p.kv_type == KvType::I8) attn_prompt_volta_hmma_kernel<1><<<grid, 128, 0, st>>>(a, rows);
            else if (p.kv_type == KvType::F8) attn_prompt_volta_hmma_kernel<2><<<grid, 128, 0, st>>>(a, rows);
            else attn_prompt_volta_hmma_kernel<3><<<grid, 128, 0, st>>>(a, rows);
            return;
        }
        const dim3 grid((unsigned) ((p.sh.n_head + 3) / 4), (unsigned) ((rows + 15) / 16));
        if (p.kv_type == KvType::F16) attn_prompt_volta_wmma_kernel<0><<<grid, 128, 0, st>>>(a, rows);
        else if (p.kv_type == KvType::I8) attn_prompt_volta_wmma_kernel<1><<<grid, 128, 0, st>>>(a, rows);
        else if (p.kv_type == KvType::F8) attn_prompt_volta_wmma_kernel<2><<<grid, 128, 0, st>>>(a, rows);
        else attn_prompt_volta_wmma_kernel<3><<<grid, 128, 0, st>>>(a, rows);
        return;
    }
    const dim3 grid((unsigned) ((p.sh.n_head + 3) / 4), (unsigned) rows);
    attn_prompt_volta_kernel<<<grid, 128, 0, st>>>(a, rows);
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    // a block's 16 * kConsumers rows are whole positions' heads
    // an int8 cell's scales of every head in the 16 bytes a row stages
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G || (16 * kSelfWarps) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    const cudaStream_t st = (cudaStream_t) stream;
    if (basalt::volta::card()) { attn_prompt_volta(p, rows, st); return; }
    PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, {}, {}, {}, {}, 0, 0, 0};
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.kv_type == KvType::F16) launch<F16, 48, 3>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) {
        if (!try_launch_staged<I8, 32, 5>(p, a, rows, G, st)) launch<I8, 32, 4, 3>(a, rows, G, st);
    } else if (p.kv_type == KvType::N4) {
        if (!try_launch_staged<N4, 32, 5>(p, a, rows, G, st)) launch<N4, 32, 4, 3>(a, rows, G, st);
    } else {
        if (!try_launch_staged<F8, 48, 3>(p, a, rows, G, st)) launch<F8, 48, 3, 2>(a, rows, G, st);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

void fmm_pages_build(const SegKv& kv, KvType kv_type, int n_kv, int hd,
                     uint16_t* mu, uint16_t* vmean, float* trace,
                     int page_begin, int page_end, void* stream,
                     const int32_t* pos, const int32_t* tree, int rows, int local) {
    if (page_end <= page_begin) return;
    if (hd != kHeadDim || n_kv < 1) throw std::invalid_argument("museglimmer fmm_pages_build: unsupported shape");
    VoltaPromptArgs a;
    a.kv = kv; a.kv_type = kv_type; a.sh.n_kv = n_kv; a.sh.hd = hd;
    a.fmm_mu = mu; a.fmm_vmean = vmean; a.fmm_trace = trace;
    a.fmm_pos = pos; a.fmm_tree = tree; a.fmm_rows = rows; a.fmm_local_dec = local;
    const dim3 grid((unsigned) (page_end - page_begin));
    const cudaStream_t st = (cudaStream_t) stream;
    if (kv_type == KvType::F16) fmm_build_pages_kernel<0><<<grid, 32, 0, st>>>(a, page_begin, page_end);
    else if (kv_type == KvType::I8) fmm_build_pages_kernel<1><<<grid, 32, 0, st>>>(a, page_begin, page_end);
    else if (kv_type == KvType::F8) fmm_build_pages_kernel<2><<<grid, 32, 0, st>>>(a, page_begin, page_end);
    else fmm_build_pages_kernel<3><<<grid, 32, 0, st>>>(a, page_begin, page_end);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer fmm_pages_build: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
