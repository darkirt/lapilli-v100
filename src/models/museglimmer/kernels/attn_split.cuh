// src/models/museglimmer/kernels/attn_split.cuh - how the decode attention splits a row's keys (attn.cu, attn_mma.cu): in
// chunks by the row's own key count, so a row's bits do not depend on the other rows of its call; each chunk's
// unnormalized output per query head goes to the scratch [row][head][chunk][hd], its (max, sum) after those of every row of
// the call ([row][head][chunk][2] at part_ml), merged by attn.cu. A warp's stores fill whole 32-byte sectors.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::museglimmer {

constexpr int kMaxChunks = 35;     // chunks a row's keys split into at most (35-chunk target -> 35-chunk bound)
constexpr int kMinChunk = 16;      // keys a chunk holds at least

// Where a call of `rows` rows keeps its chunks' (max, sum) pairs in the scratch, in floats.
__host__ __device__ __forceinline__ size_t part_ml(int rows, int n_head) { return (size_t) rows * n_head * kMaxChunks * kHeadDim; }

// A row's split: its first key and key count, its chunk length and count, from its own position only.
struct Split {
    int64_t lo, n;
    int64_t len;
    int chunks;
};
constexpr int64_t kLongChunkKeys = 12000;   // above this the long-context 35-chunk split (m8n8k4 kernel) pays off
__host__ __device__ __forceinline__ int64_t chunk_len(int64_t n) {
    // Short windows keep the 26-chunk split (22 chunks at 2048 keys): 26 x 8 CTAs = 208 blocks = one wave at the old
    // WMMA kernel's 3 blocks/SM. Long contexts use 35 chunks: 35 x 4 CTAs = 140 blocks = one wave at the m8n8k4
    // kernel's 2 blocks/SM. Every 32-multiple chunk size bounds chunks at 26 / 35 respectively.
    const int64_t len = n <= kLongChunkKeys ? (n + 25) / 26 : (n + 34) / 35;
    return len < kMinChunk ? kMinChunk : (len + 31) / 32 * 32;
}
// The most chunks any row of at most n keys splits into (a launch's grid).
inline int64_t chunk_bound(int64_t n) {
    const int64_t b = (n + kMinChunk - 1) / kMinChunk;
    const int64_t cap = n <= kLongChunkKeys ? 26 : kMaxChunks;
    return b < cap ? b : cap;
}
__device__ __forceinline__ Split split_of(int pos, int window) {
    Split s;
    s.lo = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
    s.n = pos - s.lo + 1;
    s.len = chunk_len(s.n);
    s.chunks = (int) ((s.n + s.len - 1) / s.len);
    return s;
}

// The chunks of every row (`a.max_keys` bounds the grid) into a.scratch, on the tensor cores (attn_mma.cu).
void attn_chunks(const Attn& a, int rows, cudaStream_t st);
// (Lapilli, V100) The long-context decode FMM page-reader chunks (N4 caches): ranks pages, attends their means
// unless selected, adds sink/local/tail and the selected pages' tokens exactly; fills the same fixed kMaxChunks slots.
void attn_fmm_chunks(const Attn& a, int rows, cudaStream_t st);

}  // namespace basalt::models::museglimmer
