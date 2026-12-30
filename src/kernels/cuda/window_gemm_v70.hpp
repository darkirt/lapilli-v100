// src/kernels/cuda/window_gemm_v70.hpp - (Lapilli, V100) window_gemm.hpp's Format::Q8Cols (window_gemm_v70.cu).
#pragma once

#include "basalt/kernels/window_gemm.hpp"

namespace basalt::kernels::wgemm::v70 {

/// gemm() of a Format::Q8Cols call.
void gemm(const Call& c, const void* act, int T, void* stream);

/// (Lapilli, V100) gemm() of a Format::Nvfp4 call: converts each matrix NVFP4->Q8Cols into scratch, then runs gemm().
void gemm_nvfp4(const Call& c, const void* act, int T, void* stream);
/// (Lapilli, V100) gemm() of a Format::Nvfp4Direct call (direct HMMA.884 layout of nvfp4_planes_to_direct).
void gemm_nvfp4_direct(const Call& c, const void* act, int T, void* stream);
void transcode_nvfp4_direct(const void* planes, int64_t rows, int64_t K, void* out, void* stream);
void dequant_nvfp4_direct(const void* direct, int64_t rows, int64_t K, uint16_t* out, void* stream);
void transcode_bf16_to_f16_direct(const void* bf16, int64_t rows, int64_t K, void* out, void* stream);
void gemm_f16_direct(const Call& c, const void* act, int T, void* stream);
void prepare_v70_nvfp4_scratch(size_t bytes);

/// For q8_cols_window_test: the plan of many rows (1) or of few (2) whatever the call's; 0: the call's.
void force_plan(int plan);

}  // namespace basalt::kernels::wgemm::v70
