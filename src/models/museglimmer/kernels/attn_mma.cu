// src/models/museglimmer/kernels/attn_mma.cu - the decode attention's chunks (attn_split.cuh) on the fp16 tensor cores,
// flash style. Adapted from the gemma4 model's attn_mma.cu for one head width (128) and an fp16 cache whose keys are
// stored. The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values
// through ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A block takes one chunk of one row's keys for the query heads of one key/value head: one group of 16 rows, the heads
// first (the rest padding), its result the chunk's unnormalized output with its max and sum. Keys stream in tiles of 16
// on a fixed grid of positions, the cache rows of the next tile loading while the current one is computed. The softmax
// is online, in fp32, base 2. (The prompt attention is attn_prompt.cu.)
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/volta_compat.cuh"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

// What a launch reads: the decode rows at their own positions in their segments' caches, `out` the scratch
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    KvType kv_type = KvType::F16;
    float* out = nullptr;
    const int32_t* tree = nullptr;   // decode: the rows' key tables (kernels.hpp kTreeSlots), or null
    FmmPrompt fmm;                   // (Lapilli, V100) decode FMM page reader (empty: exact)
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kDecKeys = 16;               // keys a tile
constexpr int kDecRows = 4;                // a decode window's rows a block
constexpr float kLog2e = 1.4426950408889634f;
constexpr int HD = kHeadDim;

template <int RG, int kKeys>
struct Cfg {
    static constexpr int kThreads = RG * 32;
    static constexpr int kLd = HD + 8;               // a tile row in halves, padded: ldmatrix without bank conflicts
    static constexpr int kTile = 2 * kKeys * kLd * 2;   // bytes of a stage of fp16 key and value tiles
    // a stage of raw rows (an E4M3 or int8 cache): the keys' codes, the values' codes, then (int8) their scales
    static constexpr int kRawCodes = 2 * kKeys * HD, kRawScales = 2 * kKeys * (HD / kKvGroup) * 2;
    static constexpr int kRaw = kRawCodes + kRawScales;
    // a one-row decode block over an E4M3 or int8 cache reads its fragments from the raw rows (no fp16 tiles): rows padded
    // to kRowF bytes so a fragment's rows fall in different banks
    static constexpr int kRowF = HD + 16;
    static constexpr int kRawCodesF = 2 * kKeys * kRowF, kRawF = kRawCodesF + kRawScales;
    // two stages of tiles, then (an E4M3 or int8 cache) two stages of raw rows; `frag`: two stages of raw rows alone
    static constexpr size_t smem(bool direct, bool frag = false) {
        return frag ? 2 * (size_t) kRawF : 2 * (size_t) kTile + (direct ? 0 : 2 * (size_t) kRaw);
    }
};

// a kernel's raw stages: kFrag (a one-row block over an E4M3 or int8 cache) keeps raw rows alone, padded
template <int RG, int KF, int kKeys>
struct RawLayout {
    using C = Cfg<RG, kKeys>;
    static constexpr bool kFrag = RG == 1 && KF != (int) KvType::F16 && KF != (int) KvType::N4;
    static constexpr int kRow = kFrag ? C::kRowF : HD;   // a raw row's bytes
    static constexpr int kCodes = kFrag ? C::kRawCodesF : C::kRawCodes, kStage = kFrag ? C::kRawF : C::kRaw;
    static constexpr int kOff = kFrag ? 0 : 2 * C::kTile;   // the raw stages' offset
};

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef BASALT_VOLTA_ASM
    uint32_t r[4] = {};
    basalt::volta::ldsm<4, false>(r, smem_u32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
#ifdef BASALT_VOLTA_ASM
    uint32_t r[4] = {};
    basalt::volta::ldsm<4, true>(r, smem_u32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
#endif
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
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
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async<16>(smem_u32(dst), src, ok ? 16 : 0);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp4(void* dst, const void* src, bool ok) {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async<4>(smem_u32(dst), src, ok ? 4 : 0);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 4 : 0));
#endif
}
__device__ __forceinline__ void cp8(void* dst, const void* src, bool ok) {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async<8>(smem_u32(dst), src, ok ? 8 : 0);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 8 : 0));
#endif
}
__device__ __forceinline__ void cp_commit() {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async_commit();
#else
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int Pending>
__device__ __forceinline__ void cp_wait() {
#ifdef BASALT_VOLTA_ASM
    basalt::volta::cp_async_wait<Pending>();
#else
    asm volatile("cp.async.wait_group %0;\n" :: "n"(Pending));
#endif
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// KF: the cache format (KvType). An fp16 cache's rows go straight into the tiles (cp.async), a tile ahead; an E4M3 or
// int8 one's raw rows are staged two tiles ahead and converted to fp16 tiles one tile ahead, so a tile costs one barrier
// either way. A one-row block (RG 1) over an E4M3 or int8 cache stages its raw rows a tile ahead and converts
// each key and value as its fragment reads it, the conversion of the tiles' (so the same fp16 values reach the tensor
// cores): a third of the shared memory, so an SM holds a few times the blocks.
template <int RG, int KF, int kKeys = kDecKeys>
__global__ void __launch_bounds__(Cfg<RG, kKeys>::kThreads, 1) attn_mma_kernel(MmaArgs a, int rows) {
    using C = Cfg<RG, kKeys>;
    using R = RawLayout<RG, KF, kKeys>;
    constexpr int KS = HD / 16, NT = HD / 8;   // 16-dim steps and 8-dim output tiles
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int W = sh.window;
    // RG rows of one segment a block (a warp a row), chunk ch of each: the tiles of their keys' union [kmin, kmax] staged
    // once, each warp computing its own row's tiles as a block of one row would
    const int r0 = (blockIdx.y / sh.n_kv) * RG;
    const int h = blockIdx.y % sh.n_kv, ch = blockIdx.x;
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1;
    for (int j = 0; j < RG && r0 + j < rows; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W);
        const int64_t start = ch * sp.len;
        if (start >= sp.n) continue;
        const int lo = (int) (sp.lo + start), hi = (int) (sp.lo + min(start + sp.len, sp.n) - 1);
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (j == rg) wlo = lo, whi = hi;
    }
    if (kmax < 0) return;
    const int r = r0 + rg < rows ? r0 + rg : r0;
    const bool wact = r0 + rg < rows && whi >= 0;   // this warp's row has this chunk
    const int wt0 = wlo / kKeys, wt1 = whi / kKeys;   // and these tiles of it
    const SegKv cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
    // this thread's rows g and g + 8 of the group: (query head, row) and their keys [rlo, rhi]; a padding row reads a
    // real one and is not stored
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = g + 8 * e;
        rok[e] = rr < G;
        rrow[e] = r;
        rhead[e] = h * G + (rok[e] ? rr : 0);
        rlo[e] = wlo, rhi[e] = whi;
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    // the queries as A fragments: 8 steps of 16 dims, as two fp16 terms (the rounding and what it leaves), so the scores
    // keep the fp32 queries' precision
    unsigned qf[KS][4], ql[KS][4];

    constexpr bool kDirect = KF == (int) KvType::F16;
    const int32_t* tt = a.tree ? a.tree + (size_t) rrow[0] * kTreeSlots : nullptr;   // a one-row block's tree
    const bool prefix = !tt || kmax < tt[0];
    const auto cell_of = [&](int key) {
        const int64_t cell = prefix ? key : tree_cell(tt, key);
        // A wrap implies that cap fits in the position's 32 bits too.
        return cell < cache.cap ? cell : (int64_t) ((unsigned) cell % (unsigned) cache.cap);
    };
    const auto stage_tiles = [&](int tile, int buf) {   // fp16: the rows into the tiles
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm + buf * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, HD, 2) + 8 * c;
            cp16(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c, src, ok);
        }
    };
    // E4M3, int8: the codes (and scales) of a tile's key and value rows as stored
    const auto stage_raw = [&](int tile, int buf) {
        if constexpr (KF == (int) KvType::N4) {   // NVFP4: a row's 64 code bytes of head h, then its 8 scale bytes, in a 128-byte raw row
            constexpr int per_row = HD / 32, n = 2 * kKeys * per_row;
            constexpr int64_t head_bytes = HD / 2;
            uint8_t* raw = sm + R::kOff + buf * R::kStage;
            for (int i = tid; i < n; i += C::kThreads) {
                const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
                const int key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, h, (int) head_bytes, 1) + 16 * c;
                cp16(raw + (isv * kKeys + j) * R::kRow + 16 * c, src, ok);
            }
            for (int i = tid; i < 2 * kKeys; i += C::kThreads) {
                const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     kv_elem(isv ? cache.vcs : cache.cs, ok ? cell_of(key) : 0, sh.n_kv, 0, (int) head_bytes, 1) +
                                     (int64_t) sh.n_kv * head_bytes + h * (HD / kKvGroup4);
                cp8(raw + i * R::kRow + (int) head_bytes, src, ok);
            }
            return;
        }
        constexpr int per_row = HD / 16, n = kKeys * per_row, ng = HD / kKvGroup;
        uint8_t* raw = sm + R::kOff + buf * R::kStage;
        // K and V use the same cell, but their byte strides may differ. A zero stride means packed rows.
        const int64_t span = (int64_t) sh.n_kv * HD;
        const int64_t k_stride = cache.cs ? cache.cs : span, v_stride = cache.vcs ? cache.vcs : span;
        for (int i = tid; i < n; i += C::kThreads) {
            const int j = i / per_row, c = i - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const int64_t cell = ok ? cell_of(key) : 0;
            const uint8_t* k = static_cast<const uint8_t*>(cache.k) + cell * k_stride + (int64_t) h * HD;
            const uint8_t* v = static_cast<const uint8_t*>(cache.v) + cell * v_stride + (int64_t) h * HD;
            cp16(raw + j * R::kRow + 16 * c, k + 16 * c, ok);
            cp16(raw + (kKeys + j) * R::kRow + 16 * c, v + 16 * c, ok);
        }
        if constexpr (KF == (int) KvType::I8) {   // each row's ng scales of head h: 4 bytes a row (ng = 2)
            static_assert(HD / kKvGroup == 2, "a row's scales in one 4-byte copy");
            for (int i = tid; i < 2 * kKeys; i += C::kThreads) {
                const int isv = i >= kKeys, j = isv ? i - kKeys : i, key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const uint8_t* src = static_cast<const uint8_t*>(isv ? cache.v : cache.k) +
                                     (ok ? cell_of(key) : 0) * (isv ? v_stride : k_stride) + span + h * ng * 2;
                cp4(raw + R::kCodes + i * ng * 2, src, ok);
            }
        }
    };
    // raw stage `from` into tile stage `to` (rows outside the keys are zero)
    const auto convert = [&](int from, int to) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const uint8_t* raw = sm + 2 * C::kTile + from * C::kRaw;
        __half* kt = reinterpret_cast<__half*>(sm + to * C::kTile);
        for (int i = tid; i < n; i += C::kThreads) {
            const int r = i / per_row, c = i - r * per_row;   // r: key rows then value rows
            if constexpr (KF == (int) KvType::N4) {
                const uint4 o4 = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + r * HD + 4 * c), raw[r * HD + HD / 2 + c / 2]);
                *reinterpret_cast<uint4*>(kt + r * C::kLd + 8 * c) = o4;
                continue;
            }
            const uint2 w2 = *reinterpret_cast<const uint2*>(raw + r * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
            if constexpr (KF == (int) KvType::F8) {
#pragma unroll
                for (int k = 0; k < 4; ++k) o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            } else {
                const float sc = __half2float(reinterpret_cast<const __half*>(raw + C::kRawCodes)[r * (HD / kKvGroup) + (8 * c) / kKvGroup]);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const unsigned u = w[k >> 1] >> (16 * (k & 1));
                    o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
                }
            }
            *reinterpret_cast<uint4*>(kt + r * C::kLd + 8 * c) = *reinterpret_cast<const uint4*>(o2);
        }
    };

    // R::kFrag: raw row r's (keys, then values) codes at byte d and d + 1 as two fp16 values, as convert makes them; a
    // value row pair (r, r + 1) at byte d likewise
    const auto conv2 = [&](const uint8_t* raw, int r0, int d0, int r1, int d1) -> unsigned {
        const unsigned u0 = raw[r0 * R::kRow + d0], u1 = raw[r1 * R::kRow + d1];
        if constexpr (KF == (int) KvType::F8) {
            const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (u0 | (u1 << 8)), __NV_E4M3));
            return *reinterpret_cast<const unsigned*>(&h2);
        } else {
            const __half* sc = reinterpret_cast<const __half*>(raw + R::kCodes);
            const float s0 = __half2float(sc[r0 * (HD / kKvGroup) + d0 / kKvGroup]);
            const float s1 = __half2float(sc[r1 * (HD / kKvGroup) + d1 / kKvGroup]);
            return pack_h2((float) (int8_t) u0 * s0, (float) (int8_t) u1 * s1);
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

    // the tile's scores (keys at Kt) into s, then (soft_pv) the online softmax and its values (at Vt) into o; R::kFrag:
    // Kt and Vt both point at the tile's raw stage
    const auto qk = [&](const __half* Kt, float (&s)[kKeys / 8][4]) {
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
            for (int ks = 0; ks < HD / 16; ++ks) {
                unsigned b0, b1, b2, b3;
                if constexpr (R::kFrag) {   // ldmatrix's fragments: key g (and 8 + g), dims 2t, 2t + 1 (and 8 more)
                    const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Kt);
                    const int k0 = kb * 16 + g, d = ks * 16 + 2 * t;
                    b0 = conv2(Rt, k0, d, k0, d + 1), b1 = conv2(Rt, k0, d + 8, k0, d + 9);
                    b2 = conv2(Rt, k0 + 8, d, k0 + 8, d + 1), b3 = conv2(Rt, k0 + 8, d + 8, k0 + 8, d + 9);
                } else {
                    ldsm_x4(b0, b1, b2, b3, Kt + (kb * 16 + (lane & 7) + ((lane >> 4) << 3)) * C::kLd + ks * 16 + ((lane >> 3) & 1) * 8);
                }
                mma16816(s[2 * kb], qf[ks], b0, b1);
                mma16816(s[2 * kb + 1], qf[ks], b2, b3);
                mma16816(s[2 * kb], ql[ks], b0, b1);
                mma16816(s[2 * kb + 1], ql[ks], b2, b3);
            }
    };
    const auto soft_pv = [&](int tile, const float (&s)[kKeys / 8][4], const __half* Vt) {
        float p[2][kKeys / 8][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[kKeys / 8][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < kKeys / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < kKeys / 8; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < HD / 8; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
#pragma unroll
        for (int kb = 0; kb < kKeys / 16; ++kb) {   // 16 keys a step
            const unsigned pa[4] = {pack_h2(p[0][2 * kb][0], p[0][2 * kb][1]), pack_h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                    pack_h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), pack_h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
#pragma unroll
            for (int dt = 0; dt < HD / 8; dt += 2) {
                unsigned b0, b1, b2, b3;
                if constexpr (R::kFrag) {   // the transposed fragments: keys 2t, 2t + 1 (and 8 more), dim g of tiles dt, dt + 1
                    const uint8_t* Rt = reinterpret_cast<const uint8_t*>(Vt);
                    const int v0 = kKeys + kb * 16 + 2 * t, d = dt * 8 + g;
                    b0 = conv2(Rt, v0, d, v0 + 1, d), b1 = conv2(Rt, v0 + 8, d, v0 + 9, d);
                    b2 = conv2(Rt, v0, d + 8, v0 + 1, d + 8), b3 = conv2(Rt, v0 + 8, d + 8, v0 + 9, d + 8);
                } else {
                    ldsm_x4_t(b0, b1, b2, b3, Vt + (kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + dt * 8 + (lane >> 4) * 8);
                }
                mma16816(o[dt], pa, b0, b1);
                mma16816(o[dt + 1], pa, b2, b3);
            }
        }
    };

    if constexpr (kDirect) {
        stage_tiles(t0, 0);
    } else if constexpr (R::kFrag) {
        stage_raw(t0, 0);
    } else {   // Two copy groups let the first tile convert while the second loads.
        stage_raw(t0, 0);
        cp_commit();
        if (t0 < t1) stage_raw(t0 + 1, 1);
    }
    cp_commit();
    // Form the query fragments while the cache tiles load.
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][r] = rok[e] ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            const float2 hv = __half22float2(hi);
            ql[ks][r] = rok[e] ? pack_h2(v.x - hv.x, v.y - hv.y) : 0u;
        }
    if constexpr (!kDirect && !R::kFrag) {
        // The second group is committed even when there is only one tile.
        cp_wait<1>();
        __syncthreads();
        convert(0, 0);
    }
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (int) ((tile - t0) & 1);
        cp_wait<0>();
        __syncthreads();   // the tile is in (fp16: its rows; else converted, and the next one's raw rows); every warp is
                           // done with the last tile
        if constexpr (kDirect) {
            if (tile < t1) stage_tiles(tile + 1, buf ^ 1);
        } else if constexpr (R::kFrag) {
            if (tile < t1) stage_raw(tile + 1, buf ^ 1);
        } else if (tile < t1) {
            if (tile + 1 < t1) stage_raw(tile + 2, buf);
            convert(buf ^ 1, buf ^ 1);
        }
        cp_commit();
        if (!wact || tile < wt0 || tile > wt1) continue;   // another row's tile
        float s[kKeys / 8][4] = {};
        if constexpr (R::kFrag) {
            const __half* Rt = reinterpret_cast<const __half*>(sm + buf * R::kStage);
            qk(Rt, s);
            soft_pv(tile, s, Rt);
        } else {
            const __half* Kt = reinterpret_cast<const __half*>(sm + buf * C::kTile);
            qk(Kt, s);
            soft_pv(tile, s, Kt + kKeys * C::kLd);
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e] || !wact) continue;
        // the chunk's unnormalized output, its max (natural log units) and sum (attn_split.cuh)
        const size_t at = ((size_t) rrow[e] * sh.n_head + rhead[e]) * kMaxChunks + ch;
        float* out = a.out + at * HD + 2 * t;
        if (t == 0)
            *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m[e] * 0.6931471805599453f, L);
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
    }
}

// (Lapilli, V100) Decode ATTENTION CHUNKS on WMMA 16x16x16: one CTA = one (row, KV head), 4 warps = 4 chunks.
// Each warp processes all 16 query heads of its KV group as the WMMA M=16 rows and 16-key tiles as N, sharing Q in
// shared memory. Same partials {m, l, O} per (row, head, chunk) as attn_mma_kernel; attn_merge_kernel is unchanged.
__device__ __forceinline__ uint32_t dec_wmma_e2m1_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t f = m ? (m + 27u + (m > 1u ? 1u : 0u)) : 0u;
    return (f << 9) | ((c & 8u) << 12);
}
__device__ __forceinline__ uint4 dec_wmma_kv4_8(uint32_t codes, uint32_t scode) {
    const __half sh = __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scode, __NV_E4M3));
    const __half2 sc = __halves2half2(sh, sh);
    uint32_t p[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t byte = (codes >> (8 * b)) & 0xffu;
        const uint32_t lo = dec_wmma_e2m1_bits(byte & 15u), hi = dec_wmma_e2m1_bits(byte >> 4);
        const uint32_t bits = lo | (hi << 16);
        const __half2 h = *reinterpret_cast<const __half2*>(&bits);
        const __half2 o = __hmul2(h, sc);
        p[b] = *reinterpret_cast<const uint32_t*>(&o);
    }
    return make_uint4(p[0], p[1], p[2], p[3]);
}

template<int KVKIND>
__device__ __forceinline__ uint4 dec_kv_group(const char* cellp, int n_kv, int kvh, int g8) {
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
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) 4 * g8);
        const uint8_t scode = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                              (size_t) kvh * (HD_ / kKvGroup4) + (size_t) (g8 >> 1));
        return dec_wmma_kv4_8(codes, scode);
    }
}

// (Lapilli, V100) Shared-KV decode chunks: one CTA = up to 4 rows of one KV head for one chunk, 4 warps = the rows.
// For tree windows every key before the window's first position sits at its own cell for all rows, so one cooperative
// 128-thread load serves all 4 rows (4x fewer key/value loads); the <= 16 tree-window keys are handled per row. Same
// partials {m, l, O} per (row, head, chunk) as before; attn_merge_kernel is unchanged.
template<int KVKIND>
__device__ __forceinline__ uint4 dec_kv_group_lut(const char* cellp, int n_kv, int kvh, int g8, const uint32_t* lut) {
    constexpr int HD_ = 128;
    if constexpr (KVKIND == 3) {
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) 4 * g8);
        const uint8_t scode = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                              (size_t) kvh * (HD_ / kKvGroup4) + (size_t) (g8 >> 1));
        const uint32_t sh = (uint32_t) __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scode, __NV_E4M3).x;
        const uint32_t sc2 = sh | (sh << 16);
        const __half2 sc = *reinterpret_cast<const __half2*>(&sc2);
        uint32_t p[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t bits = lut[(codes >> (8 * b)) & 0xffu];
            const __half2 h = *reinterpret_cast<const __half2*>(&bits);
            const __half2 o = __hmul2(h, sc);
            p[b] = *reinterpret_cast<const uint32_t*>(&o);
        }
        return make_uint4(p[0], p[1], p[2], p[3]);
    } else {
        return dec_kv_group<KVKIND>(cellp, n_kv, kvh, g8);
    }
}

template<int KVKIND>
__device__ __forceinline__ void load_kv_pair(const char* cellp, int n_kv, int kvh, int pair, const uint32_t* lut,
                                             uint4& o0, uint4& o1) {
    constexpr int HD_ = 128;
    if constexpr (KVKIND == 0) {
        const __half* p = reinterpret_cast<const __half*>(cellp) + (size_t) kvh * HD_ + (size_t) pair * 16;
        o0 = *reinterpret_cast<const uint4*>(p);
        o1 = *reinterpret_cast<const uint4*>(p + 8);
    } else if constexpr (KVKIND == 3) {
        const uint2 cw = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) pair * 8);
        const uint8_t scode = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                                (size_t) kvh * (HD_ / kKvGroup4) + (size_t) pair);
        const uint32_t sh = (uint32_t) __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) scode, __NV_E4M3).x;
        const uint32_t sc2 = sh | (sh << 16);
        const __half2 sc = *reinterpret_cast<const __half2*>(&sc2);
        uint32_t v[8];
        const uint32_t w[2] = {cw.x, cw.y};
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
    } else {
        o0 = dec_kv_group_lut<KVKIND>(cellp, n_kv, kvh, 2 * pair, lut);
        o1 = dec_kv_group_lut<KVKIND>(cellp, n_kv, kvh, 2 * pair + 1, lut);
    }
}

// ---- (Lapilli, V100) Shared-KV mma.sync.m8n8k4 decode attention: 8 rows a CTA, 2 rows a warp, FP32 O ----------------
// One warp's 32 query rows are 2 tokens x 16 heads, so four warps cover 8 decode rows and share one 8-key K/V tile (half
// the loads/dequant per token of the old 4-row WMMA kernel). QK and PV use native Volta m8n8k4 HMMA directly (Volta
// m16n8k16 / ldmatrix / cp.async do not exist): QK is one 8-key tile per 16 dt slices, softmax keeps the two rows each
// lane owns and shfl_xor(2) merges the two column halves, PV accumulates in FP32 (four m8n8k4 ops per dt) and rescales
// the running FP32 O with the same alpha. K/V tiles are 16 keys; raw NVFP4 rows are prefetched into registers before
// the compute phase so their global read latency overlaps it. Tree keys past w0 are read per row (<= 16 draft
// positions), prefix keys cooperate across all 8 rows. The m8n8k4 fragment addressing follows the Volta primitives of
// llama.cpp / volta-revival-dense (Apache-2.0).
__device__ __forceinline__ float attn_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void attn_mma_qk8(float (&d)[8], const half2 (&q)[4], const half2 (&k)[4]) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(q);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(k);
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a[2]), "r"(a[3]), "r"(b[2]), "r"(b[3]));
}

__device__ __forceinline__ void attn_mma_pv8_f32(float (&d)[8], const half2 (&p)[4], const half2 (&v)[4]) {
    const uint32_t* a = reinterpret_cast<const uint32_t*>(p);
    const uint32_t* b = reinterpret_cast<const uint32_t*>(v);
#pragma unroll
    for (int h = 0; h < 4; h += 2) {
        asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                     : "r"(a[h]), "r"(a[h + 1]), "r"(b[h]), "r"(b[h + 1]));
    }
}

__device__ __forceinline__ void attn_load_qp_u4(half2 (&dst)[4], const half2* base, int stride) {
    const int row = (int) (threadIdx.x & 31u);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(base + row * stride);
}
__device__ __forceinline__ void attn_load_k_u4(half2 (&dst)[4], const half2* base, int stride) {
    const int lane = (int) (threadIdx.x & 31u);
    const int row = ((lane >> 4) * 4) + (lane & 3);
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(base + row * stride);
}
__device__ __forceinline__ void attn_load_v(half2 (&dst)[4], const half2* base, int stride) {
    const int lane = (int) (threadIdx.x & 31u);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int row = ((l >> 1) * 4) + (lane & 3);
        const int col = ((lane >> 4) * 2) + (l & 1);
        dst[l] = base[row * stride + col];
    }
}
__device__ __forceinline__ void attn_softmax_to_half2(half2 (&p)[4], const float (&d)[8]) {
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
__global__ void __launch_bounds__(128, 2) decode_hmma_shared_kernel(MmaArgs a, int rows) {
    constexpr int LD = 68;   // half2 per row: 16-byte-aligned rows, LDS.128 + zero bank conflicts
    __shared__ __align__(32) half2 Qsh[4][32][LD];    // 34,816 B
    __shared__ __align__(16) half2 KVsh[32][LD];      // 8,704 B: 16 keys K (rows 0..15) + 16 keys V (rows 16..31)
    __shared__ uint32_t lut[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_kv = a.sh.n_kv, G = 16;
    const int rowg = (int) blockIdx.y / n_kv, kvh = (int) blockIdx.y % n_kv;
    const int row0 = rowg * 8, ch = (int) blockIdx.x;
    if constexpr (KVKIND == 3) {
        for (int i = tid; i < 256; i += 128) {
            const uint32_t lo = dec_wmma_e2m1_bits((uint32_t) i & 15u);
            const uint32_t hi = dec_wmma_e2m1_bits((uint32_t) i >> 4);
            lut[i] = lo | (hi << 16);
        }
    }
    const SegKv cache = a.kv.c[0];
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, n_kv, HD);
    const int64_t cs = cache.cs ? cache.cs : cb, vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    int64_t kmin = INT64_MAX, kmax = -1;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int r = row0 + t;
        if (r < rows) {
            const Split sp = split_of(a.pos[r], a.sh.window);
            if (ch < sp.chunks) {
                const int64_t s = sp.lo + (int64_t) ch * sp.len;
                const int64_t e = min(s + sp.len, sp.lo + sp.n) - 1;
                kmin = min(kmin, s);
                kmax = max(kmax, e);
            }
        }
    }
    if (kmax < 0) return;
    const int my_tok = row0 + warp * 2 + (lane >> 4);
    Split msp{};
    bool my_ok = false;
    int64_t mcs = 0, mce = -1;
    if (my_tok < rows) {
        msp = split_of(a.pos[my_tok], a.sh.window);
        if (ch < msp.chunks) {
            my_ok = true;
            mcs = msp.lo + (int64_t) ch * msp.len;
            mce = min(mcs + msp.len, msp.lo + msp.n) - 1;
        }
    }
    // Q: [warp][row in warp = (token&1)*16 + qhead][68 half2], rows 32 = 2 tokens x 16 heads; fp32 source -> fp16.
    for (int rbase = 0; rbase < 128; rbase += 4) {
        const int rrow = rbase + (tid >> 5);
        const int d = (lane & 31) * 4;
        const int t_in = rrow >> 4, hl = rrow & 15;
        const int tok = row0 + t_in, head = kvh * G + hl;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tok < rows && head < a.sh.n_head)
            v = *reinterpret_cast<const float4*>(a.q + ((size_t) tok * (size_t) a.sh.n_head + (size_t) head) * HD + d);
        const half2 h0 = __floats2half2_rn(v.x, v.y), h1 = __floats2half2_rn(v.z, v.w);
        const int wo = t_in >> 1, rw = ((t_in & 1) << 4) + hl;
        *reinterpret_cast<uint2*>(&Qsh[wo][rw][d >> 1]) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
    __syncthreads();
    const int pair = tid & 7, plane = tid >> 6, keyA = (tid >> 3) & 7;
    uint2 raw_cw[2];
    uint32_t raw_sc[2];
    bool raw_ok[2];
    auto fetch_n4 = [&](int64_t kb, const int32_t* tab, int64_t lo, int64_t hi) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= lo && kp <= hi;
            raw_ok[pass] = ok;
            if (ok) {
                int64_t cell = tab ? tree_cell(tab, kp) : kp;
                if (cell >= cap || cell < 0) cell %= cap;
                if (cell < 0) cell += cap;
                const char* cellp = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                raw_cw[pass] = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * (HD / 2) + (size_t) pair * 8);
                raw_sc[pass] = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD / 2) +
                                                                  (size_t) kvh * (HD / kKvGroup4) + (size_t) pair);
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
    auto load_tile16 = [&](const int32_t* tab, int64_t kb, int64_t lo, int64_t hi) {
        if constexpr (KVKIND == 3) {
            fetch_n4(kb, tab, lo, hi);
            store_n4();
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int key = keyA + pass * 8;
                const int64_t kp = kb + key;
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
                if (kp >= lo && kp <= hi) {
                    int64_t cell = tab ? tree_cell(tab, kp) : kp;
                    if (cell >= cap || cell < 0) cell %= cap;
                    if (cell < 0) cell += cap;
                    const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                    load_kv_pair<KVKIND>(p, n_kv, kvh, pair, lut, o0, o1);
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
    const int cols[4] = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5}, idx_hi[4] = {2, 3, 6, 7};
    const bool is_hi = (lane & 2) != 0;
    const bool warp_active = __any_sync(0xffffffffu, my_ok);
    const int64_t w0 = a.tree ? (int64_t) a.tree[(size_t) row0 * kTreeSlots] : INT64_MAX;
    auto compute_tile = [&](int64_t kb, int tail_tr) {
        if (!warp_active) return;
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            attn_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            attn_load_k_u4(kf, &KVsh[0][dt * 4], LD);
            attn_mma_qk8(d0, qf, kf);
            attn_load_k_u4(kf, &KVsh[8][dt * 4], LD);
            attn_mma_qk8(d1, qf, kf);
        }
        bool tok_ok = my_ok;
        if (tail_tr >= 0) tok_ok = tok_ok && (my_tok == row0 + tail_tr);
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t kp0 = kb + cols[c], kp1 = kp0 + 8;
            const bool ok0 = tok_ok && kp0 >= mcs && kp0 <= mce;
            const bool ok1 = tok_ok && kp1 >= mcs && kp1 <= mce;
            d0[idx_lo[c]] = ok0 ? d0[idx_lo[c]] : -1.0e30f;
            d0[idx_hi[c]] = ok0 ? d0[idx_hi[c]] : -1.0e30f;
            d1[idx_lo[c]] = ok1 ? d1[idx_lo[c]] : -1.0e30f;
            d1[idx_hi[c]] = ok1 ? d1[idx_hi[c]] : -1.0e30f;
            m_lo = fmaxf(m_lo, fmaxf(d0[idx_lo[c]], d1[idx_lo[c]]));
            m_hi = fmaxf(m_hi, fmaxf(d0[idx_hi[c]], d1[idx_hi[c]]));
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
        float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            d0[idx_lo[c]] = (d0[idx_lo[c]] > -1.0e29f) ? attn_ex2((d0[idx_lo[c]] - new_m_lo) * kLog2e) : 0.f;
            d0[idx_hi[c]] = (d0[idx_hi[c]] > -1.0e29f) ? attn_ex2((d0[idx_hi[c]] - new_m_hi) * kLog2e) : 0.f;
            d1[idx_lo[c]] = (d1[idx_lo[c]] > -1.0e29f) ? attn_ex2((d1[idx_lo[c]] - new_m_lo) * kLog2e) : 0.f;
            d1[idx_hi[c]] = (d1[idx_hi[c]] > -1.0e29f) ? attn_ex2((d1[idx_hi[c]] - new_m_hi) * kLog2e) : 0.f;
            sum_lo += d0[idx_lo[c]] + d1[idx_lo[c]];
            sum_hi += d0[idx_hi[c]] + d1[idx_hi[c]];
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? attn_ex2((my_m - new_m) * kLog2e) : 0.f;
        const float a_lo = __shfl_sync(0xffffffffu, alpha, lane & ~2);
        const float a_hi = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
        my_l = my_l * alpha + rsum;
        my_m = new_m;
        half2 pf0[4], pf1[4];
        attn_softmax_to_half2(pf0, d0);
        attn_softmax_to_half2(pf1, d1);
        const bool any_rescale = __any_sync(0xffffffffu, a_lo != 1.f || a_hi != 1.f);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            if (any_rescale) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    o_f32[dt][idx_lo[c]] *= a_lo;
                    o_f32[dt][idx_hi[c]] *= a_hi;
                }
            }
            attn_load_v(vf, &KVsh[16][dt * 4], LD);
            attn_mma_pv8_f32(o_f32[dt], pf0, vf);
            attn_load_v(vf, &KVsh[24][dt * 4], LD);
            attn_mma_pv8_f32(o_f32[dt], pf1, vf);
        }
    };
    const int64_t kb_first = (kmin >> 4) << 4, kb_last = (kmax >> 4) << 4;
    int64_t kb_pref_last = kb_last;
    if (a.tree) {
        const int64_t limit = w0 - 16;
        kb_pref_last = limit < 0 ? kb_first - 16 : min(kb_last, (limit >> 4) << 4);
    }
    if (kb_pref_last >= kb_first) {
        if constexpr (KVKIND == 3) {
            fetch_n4(kb_first, nullptr, kmin, kmax);
            store_n4();
        } else {
            load_tile16(nullptr, kb_first, kmin, kmax);
        }
        __syncthreads();
        for (int64_t kb = kb_first; kb <= kb_pref_last; kb += 16) {
            const int64_t nextkb = kb + 16;
            const bool has_next = nextkb <= kb_pref_last;
            if (has_next) {
                if constexpr (KVKIND == 3) fetch_n4(nextkb, nullptr, kmin, kmax);
            }
            compute_tile(kb, -1);
            if (has_next) {
                __syncthreads();
                if constexpr (KVKIND == 3) {
                    store_n4();
                } else {
                    load_tile16(nullptr, nextkb, kmin, kmax);
                }
                __syncthreads();
            }
        }
        __syncthreads();
    }
    int64_t kb_tail = (kb_pref_last >= kb_first) ? kb_pref_last + 16 : kb_first;
    if (a.tree) {
        for (int64_t kb = kb_tail; kb <= kb_last; kb += 16) {
#pragma unroll 1
            for (int tr = 0; tr < 8; ++tr) {
                const int r = row0 + tr;
                if (r >= rows) continue;
                const Split sp = split_of(a.pos[r], a.sh.window);
                if (ch >= sp.chunks) continue;
                const int64_t lo = sp.lo + (int64_t) ch * sp.len;
                const int64_t hi = min(lo + sp.len, sp.lo + sp.n) - 1;
                if (lo > kb + 15 || hi < kb) continue;
                const int32_t* tab = a.tree + (size_t) r * kTreeSlots;
                load_tile16(tab, kb, lo, hi);
                __syncthreads();
                if (warp == (tr >> 1)) compute_tile(kb, tr);
                __syncthreads();
            }
        }
    }
    float* ml_base = a.out + part_ml(rows, a.sh.n_head);
    if (my_ok) {
        const size_t at_ml = ((size_t) my_tok * (size_t) a.sh.n_head + (size_t) (kvh * G + (lane & 15))) *
                                 (size_t) kMaxChunks +
                             (size_t) ch;
        *reinterpret_cast<float2*>(ml_base + 2 * at_ml) = make_float2(my_m, my_l);
        const int rl = lane & ~2, rh = rl | 2;
        const int head_lo = kvh * G + (rl & 15), head_hi = kvh * G + (rh & 15);
        const int tok_o = row0 + warp * 2 + (rl >> 4);
        const size_t at_lo = ((size_t) tok_o * (size_t) a.sh.n_head + (size_t) head_lo) * (size_t) kMaxChunks + (size_t) ch;
        const size_t at_hi = ((size_t) tok_o * (size_t) a.sh.n_head + (size_t) head_hi) * (size_t) kMaxChunks + (size_t) ch;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int dim = dt * 8 + cols[c];
                a.out[at_lo * HD + (size_t) dim] = o_f32[dt][idx_lo[c]];
                a.out[at_hi * HD + (size_t) dim] = o_f32[dt][idx_hi[c]];
            }
        }
    }
}

// (Lapilli, V100) Decode FMM page reader: ranks prefix pages for each 8-row block and kv head, then attends the
// long-context far field through page means and reads the selected pages, sink, local tail and tree tail exactly.
// Split into kMaxChunks chunks whose partial outputs the common merge kernel combines (a.fmm.chunks selects the count).
__global__ void __launch_bounds__(128, 2) decode_fmm_rank_kernel(MmaArgs a, int rows) {
    constexpr int LD = 68;
    constexpr int HD_ = 128;
    __shared__ __align__(32) half2 Qsh[4][32][LD];
    __shared__ __align__(16) half2 Ksh[16][LD];
    __shared__ float tile_mass[4][16];
    __shared__ int s_info[16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int G = 16, n_kv = a.sh.n_kv, kvh = (int) blockIdx.x, rowg = (int) blockIdx.y;
    const int row0 = rowg * 8;
    if (row0 >= rows) return;
    const int cta_index = rowg * 2 + kvh;
    int* sel_cnt = a.fmm.sel_cnt + cta_index;
    uint16_t* sel = a.fmm.sel + (size_t) cta_index * (size_t) a.fmm.sel_stride;
    uint32_t* bm = a.fmm.bitmap + (size_t) cta_index * (size_t) a.fmm.bitmap_words;
    for (int i = tid; i < a.fmm.bitmap_words; i += 128) bm[i] = 0;
    const int64_t base_pos = a.tree ? (int64_t) a.tree[(size_t) row0 * kTreeSlots] : (int64_t) a.pos[row0];
    const int64_t tail_raw = base_pos + 1 - a.fmm.local;
    int page_limit = tail_raw > 0 ? (int) (tail_raw >> 6) : 0;
    if (page_limit > a.fmm.page_limit) page_limit = a.fmm.page_limit;
    if (page_limit <= 1) {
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
                const __half* row = reinterpret_cast<const __half*>(a.fmm.mu) +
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
            const float b0 = ok0 ? log64 + fminf(a.fmm.var_gain * a.fmm.trace[(size_t) p0 * n_kv + kvh], a.fmm.var_clamp) : 0.f;
            const float b1 = ok1 ? log64 + fminf(a.fmm.var_gain * a.fmm.trace[(size_t) p1 * n_kv + kvh], a.fmm.var_clamp) : 0.f;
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
            attn_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            attn_load_k_u4(kf, &Ksh[0][dt * 4], LD);
            attn_mma_qk8(d0, qf, kf);
            attn_load_k_u4(kf, &Ksh[8][dt * 4], LD);
            attn_mma_qk8(d1, qf, kf);
        }
        adjust(pb, d0, d1);
    };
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
            const float w0l = d0[il] > -1.0e29f ? attn_ex2((d0[il] - new_m_lo) * kLog2e) : 0.f;
            const float w1l = d1[il] > -1.0e29f ? attn_ex2((d1[il] - new_m_lo) * kLog2e) : 0.f;
            const float w0h = d0[ih] > -1.0e29f ? attn_ex2((d0[ih] - new_m_hi) * kLog2e) : 0.f;
            const float w1h = d1[ih] > -1.0e29f ? attn_ex2((d1[ih] - new_m_hi) * kLog2e) : 0.f;
            sum_lo += w0l + w1l;
            sum_hi += w0h + w1h;
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? attn_ex2((my_m - new_m) * kLog2e) : 0.f;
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
    float* mass = a.fmm.mass + (size_t) cta_index * (size_t) a.fmm.mass_stride;
    for (int pb = 1; pb < page_limit; pb += 16) {
        load_mu16(pb);
        __syncthreads();
        float d0[8], d1[8];
        qk_pages(pb, d0, d1);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int il = (c & 1) + ((c & 2) << 1), ih = il + 2;
            float v0 = (d0[il] > -1.0e29f ? attn_ex2((d0[il] - m_lo0) * kLog2e) : 0.f) * inv_lo +
                       (d0[ih] > -1.0e29f ? attn_ex2((d0[ih] - m_hi0) * kLog2e) : 0.f) * inv_hi;
            float v1 = (d1[il] > -1.0e29f ? attn_ex2((d1[il] - m_lo0) * kLog2e) : 0.f) * inv_lo +
                       (d1[ih] > -1.0e29f ? attn_ex2((d1[ih] - m_hi0) * kLog2e) : 0.f) * inv_hi;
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
            if (pb + tid < a.fmm.mass_stride) mass[pb + tid] = t;
        }
        __syncthreads();
    }
    const int n_far = page_limit - 1;
    int want = a.fmm.top_pages;
    if (want > 1024) want = 1024;
    if (want > n_far) want = n_far;
    int n_sel = 0;
    if (want > 0) {
        int* bins = reinterpret_cast<int*>(&Ksh[0][0]);
        int* above = bins + 512;
        int* at_cut = above + 128;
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
                if (b > cut) { if (ia < want) { sel[ia] = (uint16_t) p; atomicOr(&bm[p >> 5], 1u << (p & 31)); } ++ia; }
                else if (b == cut) { if (ic < want) { sel[ic] = (uint16_t) p; atomicOr(&bm[p >> 5], 1u << (p & 31)); } ++ic; }
            }
        }
        __syncthreads();
        n_sel = s_info[2];
    }
    if (tid == 0) *sel_cnt = n_sel;
}

template<int KVKIND>
__global__ void __launch_bounds__(128, 2) decode_fmm_shared_kernel(MmaArgs a, int rows) {
    constexpr int LD = 68;
    constexpr int HD_ = 128;
    __shared__ __align__(32) half2 Qsh[4][32][LD];
    __shared__ __align__(16) half2 KVsh[32][LD];
    __shared__ uint32_t lut[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_kv = a.sh.n_kv, G = 16;
    const int ch = (int) blockIdx.x, kvh = (int) blockIdx.y % n_kv, rowg = (int) blockIdx.y / n_kv;
    const int row0 = rowg * 8, kc = a.fmm.chunks;
    if (row0 >= rows) return;
    if constexpr (KVKIND == 3) {
        for (int i = tid; i < 256; i += 128) {
            const uint32_t lo = dec_wmma_e2m1_bits((uint32_t) i & 15u);
            const uint32_t hi = dec_wmma_e2m1_bits((uint32_t) i >> 4);
            lut[i] = lo | (hi << 16);
        }
    }
    const SegKv cache = a.kv.c[0];
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, n_kv, HD_);
    const int64_t cs = cache.cs ? cache.cs : cb, vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    const int cta_index = rowg * 2 + kvh;
    const uint16_t* sel = a.fmm.sel + (size_t) cta_index * (size_t) a.fmm.sel_stride;
    const uint32_t* bm = a.fmm.bitmap + (size_t) cta_index * (size_t) a.fmm.bitmap_words;
    int n_sel = a.fmm.sel_cnt[cta_index];
    if (n_sel > a.fmm.top_pages) n_sel = a.fmm.top_pages;
    if (n_sel < 0) n_sel = 0;
    const int64_t base_pos = a.tree ? (int64_t) a.tree[(size_t) row0 * kTreeSlots] : (int64_t) a.pos[row0];
    const int64_t tail_raw = base_pos + 1 - a.fmm.local;
    int prefix_pages = tail_raw > 0 ? (int) (tail_raw >> 6) : 0;
    if (prefix_pages > a.fmm.page_limit) prefix_pages = a.fmm.page_limit;
    const int64_t tail_lo = max((int64_t) 64, (int64_t) prefix_pages * 64);
    const int my_tok = row0 + warp * 2 + (lane >> 4);
    const bool my_ok = my_tok < rows;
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
    const int pair = tid & 7, plane = tid >> 6, keyA = (tid >> 3) & 7;
    uint2 raw_cw[2];
    uint32_t raw_sc[2];
    bool raw_ok[2];
    auto cell_of = [&](int64_t cell) {
        if (cell >= cap || cell < 0) cell %= cap;
        if (cell < 0) cell += cap;
        return cell;
    };
    auto fetch_n4 = [&](int64_t kb, const int32_t* tab, int64_t lo, int64_t hi) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int64_t kp = kb + keyA + pass * 8;
            const bool ok = kp >= lo && kp <= hi;
            raw_ok[pass] = ok;
            if (ok) {
                int64_t cell = cell_of(tab ? tree_cell(tab, kp) : kp);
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
    auto load_exact = [&](const int32_t* tab, int64_t kb, int64_t lo, int64_t hi) {
        if constexpr (KVKIND == 3) {
            fetch_n4(kb, tab, lo, hi);
            store_n4();
        } else {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int key = keyA + pass * 8;
                const int64_t kp = kb + key;
                uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
                if (kp >= lo && kp <= hi) {
                    int64_t cell = cell_of(tab ? tree_cell(tab, kp) : kp);
                    const char* p = static_cast<const char*>(plane ? cache.v : cache.k) + cell * (plane ? vcs : cs);
                    load_kv_pair<KVKIND>(p, n_kv, kvh, pair, lut, o0, o1);
                }
                uint4* dst = reinterpret_cast<uint4*>(&KVsh[plane * 16 + key][pair * 8]);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
    };
    auto load_pages = [&](int pb, int limit) {
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int key = keyA + pass * 8;
            const int page = pb + key;
            uint4 o0 = make_uint4(0u, 0u, 0u, 0u), o1 = o0;
            if (page >= 1 && page < limit) {
                const __half* row = reinterpret_cast<const __half*>(plane ? a.fmm.vmean : a.fmm.mu) +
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
    const int cols[4] = {col_base + 0, col_base + 1, col_base + 4, col_base + 5};
    const int idx_lo[4] = {0, 1, 4, 5}, idx_hi[4] = {2, 3, 6, 7};
    const bool is_hi = (lane & 2) != 0;
    const bool warp_active = __any_sync(0xffffffffu, my_ok);
    auto update_state = [&](float (&d0)[8], float (&d1)[8], bool valid_d) {
        float m_lo = -1.0e30f, m_hi = -1.0e30f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            m_lo = fmaxf(m_lo, fmaxf(d0[idx_lo[c]], d1[idx_lo[c]]));
            m_hi = fmaxf(m_hi, fmaxf(d0[idx_hi[c]], d1[idx_hi[c]]));
        }
        m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
        m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
        const float old_m_lo = __shfl_sync(0xffffffffu, my_m, lane & ~2);
        const float old_m_hi = __shfl_sync(0xffffffffu, my_m, (lane & ~2) | 2);
        const float new_m_lo = fmaxf(old_m_lo, m_lo), new_m_hi = fmaxf(old_m_hi, m_hi);
        float sum_lo = 0.f, sum_hi = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            d0[idx_lo[c]] = (d0[idx_lo[c]] > -1.0e29f) ? attn_ex2((d0[idx_lo[c]] - new_m_lo) * kLog2e) : 0.f;
            d0[idx_hi[c]] = (d0[idx_hi[c]] > -1.0e29f) ? attn_ex2((d0[idx_hi[c]] - new_m_hi) * kLog2e) : 0.f;
            d1[idx_lo[c]] = (d1[idx_lo[c]] > -1.0e29f) ? attn_ex2((d1[idx_lo[c]] - new_m_lo) * kLog2e) : 0.f;
            d1[idx_hi[c]] = (d1[idx_hi[c]] > -1.0e29f) ? attn_ex2((d1[idx_hi[c]] - new_m_hi) * kLog2e) : 0.f;
            sum_lo += d0[idx_lo[c]] + d1[idx_lo[c]];
            sum_hi += d0[idx_hi[c]] + d1[idx_hi[c]];
        }
        sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, 2);
        sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, 2);
        const float new_m = is_hi ? new_m_hi : new_m_lo;
        const float rsum = is_hi ? sum_hi : sum_lo;
        const float alpha = (my_m > -1.0e29f && new_m > -1.0e29f) ? attn_ex2((my_m - new_m) * kLog2e) : 0.f;
        const float a_lo = __shfl_sync(0xffffffffu, alpha, lane & ~2);
        const float a_hi = __shfl_sync(0xffffffffu, alpha, (lane & ~2) | 2);
        my_l = my_l * alpha + rsum;
        my_m = new_m;
        half2 pf0[4], pf1[4];
        attn_softmax_to_half2(pf0, d0);
        attn_softmax_to_half2(pf1, d1);
        const bool any_rescale = __any_sync(0xffffffffu, a_lo != 1.f || a_hi != 1.f);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 vf[4];
            if (any_rescale) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    o_f32[dt][idx_lo[c]] *= a_lo;
                    o_f32[dt][idx_hi[c]] *= a_hi;
                }
            }
            attn_load_v(vf, &KVsh[16][dt * 4], LD);
            attn_mma_pv8_f32(o_f32[dt], pf0, vf);
            attn_load_v(vf, &KVsh[24][dt * 4], LD);
            attn_mma_pv8_f32(o_f32[dt], pf1, vf);
        }
        (void) valid_d;
    };
    auto compute_exact = [&](int64_t kb, int64_t lo, int64_t hi, int tail_tr) {
        if (!warp_active) return;
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            attn_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            attn_load_k_u4(kf, &KVsh[0][dt * 4], LD);
            attn_mma_qk8(d0, qf, kf);
            attn_load_k_u4(kf, &KVsh[8][dt * 4], LD);
            attn_mma_qk8(d1, qf, kf);
        }
        bool tok_ok = my_ok;
        if (tail_tr >= 0) tok_ok = tok_ok && (my_tok == row0 + tail_tr);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t kp0 = kb + cols[c], kp1 = kp0 + 8;
            const bool ok0 = tok_ok && kp0 >= lo && kp0 <= hi;
            const bool ok1 = tok_ok && kp1 >= lo && kp1 <= hi;
            d0[idx_lo[c]] = ok0 ? d0[idx_lo[c]] : -1.0e30f;
            d0[idx_hi[c]] = ok0 ? d0[idx_hi[c]] : -1.0e30f;
            d1[idx_lo[c]] = ok1 ? d1[idx_lo[c]] : -1.0e30f;
            d1[idx_hi[c]] = ok1 ? d1[idx_hi[c]] : -1.0e30f;
        }
        update_state(d0, d1, true);
    };
    const float log64 = 1.3862943611198906f;
    auto compute_pages = [&](int pb, int limit) {
        if (!warp_active) return;
        float d0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float d1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            half2 qf[4], kf[4];
            attn_load_qp_u4(qf, &Qsh[warp][0][dt * 4], LD);
            attn_load_k_u4(kf, &KVsh[0][dt * 4], LD);
            attn_mma_qk8(d0, qf, kf);
            attn_load_k_u4(kf, &KVsh[8][dt * 4], LD);
            attn_mma_qk8(d1, qf, kf);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int p0 = pb + cols[c], p1 = p0 + 8;
            const bool ok0 = p0 >= 1 && p0 < limit && (!(n_sel > 0) || ((bm[p0 >> 5] >> (p0 & 31)) & 1u) == 0);
            const bool ok1 = p1 >= 1 && p1 < limit && (!(n_sel > 0) || ((bm[p1 >> 5] >> (p1 & 31)) & 1u) == 0);
            const float b0 = ok0 ? log64 + fminf(a.fmm.var_gain * a.fmm.trace[(size_t) p0 * n_kv + kvh], a.fmm.var_clamp) : 0.f;
            const float b1 = ok1 ? log64 + fminf(a.fmm.var_gain * a.fmm.trace[(size_t) p1 * n_kv + kvh], a.fmm.var_clamp) : 0.f;
            d0[idx_lo[c]] = ok0 ? d0[idx_lo[c]] + b0 : -1.0e30f;
            d0[idx_hi[c]] = ok0 ? d0[idx_hi[c]] + b0 : -1.0e30f;
            d1[idx_lo[c]] = ok1 ? d1[idx_lo[c]] + b1 : -1.0e30f;
            d1[idx_hi[c]] = ok1 ? d1[idx_hi[c]] + b1 : -1.0e30f;
        }
        update_state(d0, d1, true);
    };
    // far-field page means (all pages not selected)
    const int npt = prefix_pages > 1 ? (prefix_pages - 1 + 15) / 16 : 0;
    for (int u = ch; u < npt; u += kc) {
        const int pb = 1 + u * 16;
        load_pages(pb, prefix_pages);
        __syncthreads();
        compute_pages(pb, prefix_pages);
        __syncthreads();
    }
    // exact sink
    for (int u = ch; u < 4; u += kc) {
        const int64_t kb = (int64_t) u * 16;
        load_exact(nullptr, kb, kb, kb + 15);
        __syncthreads();
        compute_exact(kb, kb, kb + 15, -1);
        __syncthreads();
    }
    // exact common local tail
    if (base_pos > tail_lo) {
        const int nt = (int) ((base_pos - tail_lo + 15) / 16);
        for (int i = ch; i < nt; i += kc) {
            const int64_t kb = tail_lo + (int64_t) i * 16;
            load_exact(nullptr, kb, tail_lo, base_pos - 1);
            __syncthreads();
            compute_exact(kb, tail_lo, base_pos - 1, -1);
            __syncthreads();
        }
    }
    // exact selected pages
    const int nst = n_sel * 4;
    for (int u = ch; u < nst; u += kc) {
        const int page = (int) sel[u >> 2];
        const int64_t kb = (int64_t) page * 64 + (int64_t) ((u & 3) * 16);
        load_exact(nullptr, kb, kb, kb + 15);
        __syncthreads();
        compute_exact(kb, kb, kb + 15, -1);
        __syncthreads();
    }
    // exact tree / chain tail of each row (one tile of <=16 positions)
    for (int tr = 0; tr < 8; ++tr) {
        const int r = row0 + tr;
        if (r >= rows || ch != (tr % kc)) continue;
        const int64_t pos_r = (int64_t) a.pos[r];
        if (pos_r < base_pos) continue;
        const int32_t* tab = a.tree ? a.tree + (size_t) r * kTreeSlots : nullptr;
        load_exact(tab, base_pos, base_pos, pos_r);
        __syncthreads();
        if (warp == (tr >> 1)) compute_exact(base_pos, base_pos, pos_r, tr);
        __syncthreads();
    }
    float* ml_base = a.out + part_ml(rows, a.sh.n_head);
    if (my_ok) {
        const size_t at_ml = ((size_t) my_tok * (size_t) a.sh.n_head + (size_t) (kvh * G + (lane & 15))) *
                                 (size_t) kMaxChunks +
                             (size_t) ch;
        *reinterpret_cast<float2*>(ml_base + 2 * at_ml) = make_float2(my_m, my_l);
        const int rl = lane & ~2, rh = rl | 2;
        const int head_lo = kvh * G + (rl & 15), head_hi = kvh * G + (rh & 15);
        const int tok_o = row0 + warp * 2 + (rl >> 4);
        const size_t at_lo = ((size_t) tok_o * (size_t) a.sh.n_head + (size_t) head_lo) * (size_t) kMaxChunks + (size_t) ch;
        const size_t at_hi = ((size_t) tok_o * (size_t) a.sh.n_head + (size_t) head_hi) * (size_t) kMaxChunks + (size_t) ch;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int dim = dt * 8 + cols[c];
                a.out[at_lo * HD_ + (size_t) dim] = o_f32[dt][idx_lo[c]];
                a.out[at_hi * HD_ + (size_t) dim] = o_f32[dt][idx_hi[c]];
            }
        }
    }
}


template<int KVKIND>
__global__ void __launch_bounds__(128, 3) decode_wmma_shared_kernel(MmaArgs a, int rows) {
    using namespace nvcuda;
    constexpr int HD_ = 128, LD = HD_ + 8;
    __shared__ __align__(32) __half Qsh[4][16][LD];
    __shared__ __align__(32) __half KVsh[2][16][LD];
    __shared__ __align__(32) float Ssh[4][16][16];
    __shared__ float alpha_sh[4][16];
    __shared__ uint32_t lut[256];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 256; i += 128) {
        const uint32_t lo = dec_wmma_e2m1_bits((uint32_t) i & 15u);
        const uint32_t hi = dec_wmma_e2m1_bits((uint32_t) i >> 4);
        lut[i] = lo | (hi << 16);
    }
    const int rowg = (int) blockIdx.y / a.sh.n_kv, kvh = (int) blockIdx.y % a.sh.n_kv;
    const int ch = (int) blockIdx.x;
    const int G = 16;
    int row[4];
    bool act[4] = {false, false, false, false};
    int64_t cstart[4] = {0, 0, 0, 0}, cend[4] = {-1, -1, -1, -1};
    int64_t kmin = INT64_MAX, kmax = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        row[j] = rowg * 4 + j;
        if (row[j] < rows) {
            const Split sp = split_of(a.pos[row[j]], a.sh.window);
            if (ch < sp.chunks) {
                const int64_t cs = sp.lo + (int64_t) ch * sp.len;
                const int64_t ce = min(cs + sp.len, sp.lo + sp.n) - 1;
                cstart[j] = cs;
                cend[j] = ce;
                act[j] = true;
                kmin = min(kmin, cs);
                kmax = max(kmax, ce);
            }
        }
    }
    if (kmax < 0) return;
    // Q for the rows of this group (j unrolled so act/row stay registers)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        for (int idx = tid; idx < 16 * HD_; idx += 128) {
            const int hh = idx >> 7, d = idx & 127;
            const int head = kvh * G + hh;
            float v = 0.f;
            if (act[j] && head < a.sh.n_head)
                v = a.q[((size_t) row[j] * (size_t) a.sh.n_head + (size_t) head) * HD_ + (size_t) d];
            Qsh[j][hh][d] = __float2half_rn(v);
        }
    }
    const SegKv cache = a.kv.c[0];
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, a.sh.n_kv, HD_);
    const int64_t cs = cache.cs ? cache.cs : cb;
    const int64_t vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    const int32_t* tt[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) tt[j] = a.tree ? a.tree + (size_t) row[j] * kTreeSlots : nullptr;
    const int64_t w0 = (a.tree && tt[0]) ? (int64_t) tt[0][0] : INT64_MAX;
    const bool wact = warp == 0 ? act[0] : warp == 1 ? act[1] : warp == 2 ? act[2] : act[3];
    const int64_t wcs = warp == 0 ? cstart[0] : warp == 1 ? cstart[1] : warp == 2 ? cstart[2] : cstart[3];
    const int64_t wce = warp == 0 ? cend[0] : warp == 1 ? cend[1] : warp == 2 ? cend[2] : cend[3];
    const int wrow = rowg * 4 + warp;
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> O[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(O[f], 0.f);
    float m_r = -INFINITY, l_r = 0.f;
    const int64_t kb0 = (kmin >> 4) << 4, kb1 = (kmax >> 4) << 4;
    const auto cell_of = [&](const int32_t* tab, int64_t key) {
        int64_t cell = tab ? tree_cell(tab, key) : key;
        if (cell >= cap || cell < 0) cell %= cap;
        if (cell < 0) cell += cap;
        return cell;
    };
    const auto load_tile = [&](const int32_t* tab, int64_t kb, int64_t lo, int64_t hi) {
        const int j = tid >> 3, pair = tid & 7;
        const int64_t key = kb + j;
        uint4 k0 = make_uint4(0u, 0u, 0u, 0u), k1 = k0, v0 = k0, v1 = k0;
        if (key >= lo && key <= hi) {
            const int64_t cell = cell_of(tab, key);
            const char* kp = static_cast<const char*>(cache.k) + cell * cs;
            const char* vp = static_cast<const char*>(cache.v) + cell * vcs;
            load_kv_pair<KVKIND>(kp, a.sh.n_kv, kvh, pair, lut, k0, k1);
            load_kv_pair<KVKIND>(vp, a.sh.n_kv, kvh, pair, lut, v0, v1);
        }
        *reinterpret_cast<uint4*>(&KVsh[0][j][16 * pair]) = k0;
        *reinterpret_cast<uint4*>(&KVsh[0][j][16 * pair + 8]) = k1;
        *reinterpret_cast<uint4*>(&KVsh[1][j][16 * pair]) = v0;
        *reinterpret_cast<uint4*>(&KVsh[1][j][16 * pair + 8]) = v1;
    };
    const int prow = 4 * ((lane >> 4) & 1) + 8 * ((lane >> 2) & 1) + (lane & 3);
    const auto softmax_warp = [&](const int64_t kb, const int64_t clo, const int64_t chi) {
        float rowbuf[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int64_t key = kb + j;
            rowbuf[j] = (key >= clo && key <= chi) ? Ssh[warp][prow][j] : -INFINITY;
        }
        float rmax = -INFINITY;
#pragma unroll
        for (int j = 0; j < 16; ++j) rmax = fmaxf(rmax, rowbuf[j]);
        const float new_m = fmaxf(m_r, rmax);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        float alpha = 0.f, sum = 0.f;
        if (new_m != -INFINITY) {
            alpha = (m_r == -INFINITY) ? 0.f : __expf(m_r - new_m);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float p = (rowbuf[j] == -INFINITY) ? 0.f : __expf(rowbuf[j] - new_m);
                sum += p;
                pa.x[j] = __float2half_rn(p);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) pa.x[j] = __float2half_rn(0.f);
        }
        m_r = new_m;
        l_r = l_r * alpha + sum;
        const bool writer = (lane & 8) == 0;
        if (writer) alpha_sh[warp][prow] = alpha;
        const bool rescale = alpha != 1.0f;
        const bool any_rescale = __any_sync(0xffffffffu, rescale);
        __syncwarp();
        if (any_rescale) {
#pragma unroll
            for (int f = 0; f < 8; ++f) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + (e & 2);
                    O[f].x[e] *= alpha_sh[warp][r];
                }
            }
        }
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
            wmma::load_matrix_sync(vb, &KVsh[1][0][f * 16], LD);
            wmma::mma_sync(O[f], pa, vb, O[f]);
        }
        __syncwarp();
    };
    const auto qk_warp = [&](const int64_t kb) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.f);
#pragma unroll 2
        for (int ds = 0; ds < 8; ++ds) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &Qsh[warp][0][ds * 16], LD);
            wmma::load_matrix_sync(fb, &KVsh[0][0][ds * 16], LD);
            wmma::mma_sync(sc, fa, fb, sc);
        }
        wmma::store_matrix_sync(&Ssh[warp][0][0], sc, 16, wmma::mem_row_major);
        __syncwarp();
    };
    const auto pv_warp = [&](const int64_t kb) {
        (void) kb;
    };
    for (int64_t kb = kb0; kb <= kb1; kb += 16) {
        const bool prefix = !a.tree || (kb + 15 < w0);
        if (prefix) {
            load_tile(nullptr, kb, kmin, kmax);
            __syncthreads();
            const bool inter = wact && kb + 15 >= wcs && kb <= wce;
            if (inter) {
                qk_warp(kb);
                softmax_warp(kb, wcs, wce);
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (!act[j] || kb + 15 < cstart[j] || kb > cend[j]) continue;
                load_tile(tt[j], kb, cstart[j], cend[j]);
                __syncthreads();
                if (warp == j) {
                    qk_warp(kb);
                    softmax_warp(kb, cstart[j], cend[j]);
                }
                __syncthreads();
            }
        }
    }
    if (wact) {
        float* ml_base = a.out + part_ml(rows, a.sh.n_head);
        if ((lane & 8) == 0) {
            const size_t at = ((size_t) wrow * (size_t) a.sh.n_head + (size_t) (kvh * G + prow)) *
                              (size_t) kMaxChunks + (size_t) ch;
            *reinterpret_cast<float2*>(ml_base + 2 * at) = make_float2(m_r, l_r);
        }
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            wmma::store_matrix_sync(&Ssh[warp][0][0], O[f], 16, wmma::mem_row_major);
            __syncwarp();
            for (int idx = lane; idx < 256; idx += 32) {
                const int hh = idx >> 4, c = idx & 15, d = f * 16 + c;
                const int head = kvh * G + hh;
                if (head < a.sh.n_head) {
                    const size_t at = ((size_t) wrow * (size_t) a.sh.n_head + (size_t) head) *
                                      (size_t) kMaxChunks + (size_t) ch;
                    a.out[at * (size_t) HD_ + (size_t) d] = Ssh[warp][hh][c];
                }
            }
            __syncwarp();
        }
    }
}

template<int KVKIND>
__global__ void __launch_bounds__(128) decode_wmma_chunks_kernel(MmaArgs a, int rows) {
    using namespace nvcuda;
    constexpr int HD_ = 128;
    constexpr int LD = HD_ + 8;
    alignas(32) __shared__ __half Qsh[16][LD];
    alignas(32) __shared__ __half KVsh[4][16][LD];
    alignas(32) __shared__ float Ssh[4][16][16];
    alignas(16) __shared__ float alpha_sh[4][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row = (int) blockIdx.y / a.sh.n_kv;
    const int kvh = (int) blockIdx.y % a.sh.n_kv;
    const int G = 16;
    if (row >= rows) return;
    // Q: the 16 query heads of this KV group, as fp16 rows of a 16x128 matrix
    for (int idx = tid; idx < 16 * HD_; idx += 128) {
        const int hh = idx >> 7, d = idx & 127;
        const int head = kvh * G + hh;
        const float v = head < a.sh.n_head ? a.q[((size_t) row * (size_t) a.sh.n_head + (size_t) head) * HD_ + (size_t) d] : 0.f;
        Qsh[hh][d] = __float2half_rn(v);
    }
    __syncthreads();
    const Split sp = split_of(a.pos[row], a.sh.window);
    const int ch = (int) blockIdx.x * 4 + warp;
    if (ch >= sp.chunks) return;
    const int64_t cstart = sp.lo + (int64_t) ch * sp.len;
    const int64_t cend = min(cstart + sp.len, sp.lo + sp.n) - 1;
    const SegKv cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, row) : 0];
    const int64_t cb = kv_cell_bytes((KvType) KVKIND, a.sh.n_kv, HD_);
    const int64_t cs = cache.cs ? cache.cs : cb;
    const int64_t vcs = cache.vcs ? cache.vcs : cb;
    const int64_t cap = cache.cap > 0 ? cache.cap : (int64_t) 1 << 62;
    const int32_t* tt = a.tree ? a.tree + (size_t) row * kTreeSlots : nullptr;
    __half* KVw = &KVsh[warp][0][0];
    auto load_tile = [&](int64_t kb, bool is_v) {
        const void* plane = is_v ? cache.v : cache.k;
        const int64_t stride = is_v ? vcs : cs;
        const int n_kv = a.sh.n_kv;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = lane + it * 32;
            const int j = idx >> 4, g8 = idx & 15;
            const int64_t key = kb + j;
            uint4 out = make_uint4(0, 0, 0, 0);
            if (key >= cstart && key <= cend) {
                int64_t cell = tt ? tree_cell(tt, key) : key;
                if (cell >= cap || cell < 0) cell %= cap;
                if (cell < 0) cell += cap;
                const char* cellp = static_cast<const char*>(plane) + cell * stride;
                if constexpr (KVKIND == 0) {
                    out = *reinterpret_cast<const uint4*>(cellp + ((size_t) kvh * HD_ + (size_t) 8 * g8) * 2);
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
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                } else if constexpr (KVKIND == 2) {
                    const uint2 w = *reinterpret_cast<const uint2*>(cellp + (size_t) kvh * HD_ + (size_t) 8 * g8);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint32_t codes = *reinterpret_cast<const uint32_t*>(cellp + (size_t) kvh * (HD_ / 2) + (size_t) 4 * g8);
                    const uint8_t scode = *reinterpret_cast<const uint8_t*>(cellp + (size_t) n_kv * (HD_ / 2) +
                                                                          (size_t) kvh * (HD_ / kKvGroup4) + (size_t) (g8 >> 1));
                    out = dec_wmma_kv4_8(codes, scode);
                }
            }
            *reinterpret_cast<uint4*>(&KVw[j * LD + 8 * g8]) = out;
        }
        __syncwarp();
    };
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> O[8];
#pragma unroll
    for (int f = 0; f < 8; ++f) wmma::fill_fragment(O[f], 0.f);
    float m_r = -INFINITY, l_r = 0.f;
    for (int64_t kb = cstart; kb <= cend; kb += 16) {
        load_tile(kb, false);
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> sc;
        wmma::fill_fragment(sc, 0.f);
#pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &Qsh[0][ds * 16], LD);
            wmma::load_matrix_sync(fb, &KVw[ds * 16], LD);
            wmma::mma_sync(sc, fa, fb, sc);
        }
        wmma::store_matrix_sync(&Ssh[warp][0][0], sc, 16, wmma::mem_row_major);
        __syncwarp();
        float rowbuf[16];
        if (lane < 16) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int64_t key = kb + j;
                rowbuf[j] = (key >= cstart && key <= cend) ? Ssh[warp][lane][j] : -INFINITY;
            }
        }
        __syncwarp();
        __half* P = reinterpret_cast<__half*>(&Ssh[warp][0][0]);
        if (lane < 16) {
            float rmax = -INFINITY;
#pragma unroll
            for (int j = 0; j < 16; ++j) rmax = fmaxf(rmax, rowbuf[j]);
            const float new_m = fmaxf(m_r, rmax);
            float alpha = 0.f, sum = 0.f;
            if (new_m != -INFINITY) {
                alpha = (m_r == -INFINITY) ? 0.f : __expf(m_r - new_m);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float p = (rowbuf[j] == -INFINITY) ? 0.f : __expf(rowbuf[j] - new_m);
                    sum += p;
                    P[lane * 16 + j] = __float2half_rn(p);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 16; ++j) P[lane * 16 + j] = __float2half_rn(0.f);
            }
            m_r = new_m;
            l_r = l_r * alpha + sum;
            alpha_sh[warp][lane] = alpha;
        }
        __syncwarp();
#pragma unroll
        for (int f = 0; f < 8; ++f) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1) + (e & 2);
                O[f].x[e] *= alpha_sh[warp][r];
            }
        }
        load_tile(kb, true);
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, P, 16);
#pragma unroll
        for (int f = 0; f < 8; ++f) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
            wmma::load_matrix_sync(vb, &KVw[f * 16], LD);
            wmma::mma_sync(O[f], pa, vb, O[f]);
        }
        __syncwarp();
    }
    float* ml_base = a.out + part_ml(rows, a.sh.n_head);
    if (lane < 16) {
        const size_t at = ((size_t) row * (size_t) a.sh.n_head + (size_t) (kvh * G + lane)) * (size_t) kMaxChunks + (size_t) ch;
        *reinterpret_cast<float2*>(ml_base + 2 * at) = make_float2(m_r, l_r);
    }
#pragma unroll
    for (int f = 0; f < 8; ++f) {
        wmma::store_matrix_sync(&Ssh[warp][0][0], O[f], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int hh = idx >> 4, c = idx & 15, d = f * 16 + c;
            const int head = kvh * G + hh;
            if (head < a.sh.n_head) {
                const size_t at = ((size_t) row * (size_t) a.sh.n_head + (size_t) head) * (size_t) kMaxChunks + (size_t) ch;
                a.out[at * (size_t) HD_ + (size_t) d] = Ssh[warp][hh][c];
            }
        }
        __syncwarp();
    }
}

template <int RG, int KF>
void launch_kf(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using C = Cfg<RG, kDecKeys>;
    const auto kernel = attn_mma_kernel<RG, KF>;
    const size_t smem = C::smem(KF == (int) KvType::F16, RawLayout<RG, KF, kDecKeys>::kFrag);
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), smem, st, a, rows);
}

template <int RG>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    if (a.kv_type == KvType::N4) launch_kf<RG, (int) KvType::N4>(a, rows, grid, st);
    else if (a.kv_type == KvType::F8) launch_kf<RG, (int) KvType::F8>(a, rows, grid, st);
    else if (a.kv_type == KvType::I8) launch_kf<RG, (int) KvType::I8>(a, rows, grid, st);
    else launch_kf<RG, (int) KvType::F16>(a, rows, grid, st);
}

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != HD || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup || (G & (G - 1)) || sh.rot < 0 || sh.rot > sh.hd / 2)
        throw std::invalid_argument("museglimmer attention: unsupported shape");
}

}  // namespace

template<int KVKIND>
void launch_hmma_shared_kernel(const dim3& grd, cudaStream_t st, const MmaArgs& a, int rows) {
    bk::launch_pdl(decode_hmma_shared_kernel<KVKIND>, grd, dim3(128), 0, st, a, rows);
}

void attn_fmm_chunks(const Attn& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.kv_type = d.kv_type, a.tree = d.tree;
    a.out = d.scratch;
    a.fmm = d.fmm;
    decode_fmm_rank_kernel<<<dim3((unsigned) d.sh.n_kv, (unsigned) ((rows + 7) / 8)), 128, 0, st>>>(a, rows);
    const dim3 grid((unsigned) d.fmm.chunks, (unsigned) (((rows + 7) / 8) * d.sh.n_kv));
    if (d.kv_type == KvType::N4) decode_fmm_shared_kernel<3><<<grid, 128, 0, st>>>(a, rows);
    else if (d.kv_type == KvType::F8) decode_fmm_shared_kernel<2><<<grid, 128, 0, st>>>(a, rows);
    else if (d.kv_type == KvType::I8) decode_fmm_shared_kernel<1><<<grid, 128, 0, st>>>(a, rows);
    else decode_fmm_shared_kernel<0><<<grid, 128, 0, st>>>(a, rows);
    check("attn_fmm");
}

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.kv_type = d.kv_type, a.tree = d.tree;
    a.out = d.scratch;
    a.fmm = d.fmm;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    // a window's rows share their tiles: kDecRows rows of one segment a block (a tree's rows each read their own keys)
    const int rg = rows > 1 && !d.tree && d.kv.at.n == 0 ? kDecRows : 1;
    const int G = d.sh.n_head / d.sh.n_kv;
    if (G == 16 && d.sh.hd == HD) {
        const int kc = (int) chunk_bound(keys);
        if (d.kv.at.n == 0) {
            if (d.kv_type == KvType::N4 && keys > kLongChunkKeys) {
                const dim3 sgrid((unsigned) kc, (unsigned) (((rows + 7) / 8) * d.sh.n_kv));
                launch_hmma_shared_kernel<3>(sgrid, st, a, rows);
                check("attn_chunks_hmma_shared");
                return;
            }
            const dim3 sgrid((unsigned) kc, (unsigned) (((rows + 3) / 4) * d.sh.n_kv));
            switch (d.kv_type) {
                case KvType::F16: bk::launch_pdl(decode_wmma_shared_kernel<0>, sgrid, dim3(128), 0, st, a, rows); break;
                case KvType::I8: bk::launch_pdl(decode_wmma_shared_kernel<1>, sgrid, dim3(128), 0, st, a, rows); break;
                case KvType::F8: bk::launch_pdl(decode_wmma_shared_kernel<2>, sgrid, dim3(128), 0, st, a, rows); break;
                case KvType::N4: bk::launch_pdl(decode_wmma_shared_kernel<3>, sgrid, dim3(128), 0, st, a, rows); break;
            }
            check("attn_chunks_wmma_shared");
            return;
        }
        const dim3 wgrid((unsigned) ((kc + 3) / 4), (unsigned) (rows * d.sh.n_kv));
        switch (d.kv_type) {
            case KvType::F16: bk::launch_pdl(decode_wmma_chunks_kernel<0>, wgrid, dim3(128), 0, st, a, rows); break;
            case KvType::I8: bk::launch_pdl(decode_wmma_chunks_kernel<1>, wgrid, dim3(128), 0, st, a, rows); break;
            case KvType::F8: bk::launch_pdl(decode_wmma_chunks_kernel<2>, wgrid, dim3(128), 0, st, a, rows); break;
            case KvType::N4: bk::launch_pdl(decode_wmma_chunks_kernel<3>, wgrid, dim3(128), 0, st, a, rows); break;
        }
        check("attn_chunks_wmma");
        return;
    }
    const dim3 grid((unsigned) chunk_bound(keys), (unsigned) ((rows + rg - 1) / rg * d.sh.n_kv));
    if (rg > 1) launch<kDecRows>(a, rows, grid, st);
    else launch<1>(a, rows, grid, st);
    check("attn_chunks");
}

}  // namespace basalt::models::museglimmer
