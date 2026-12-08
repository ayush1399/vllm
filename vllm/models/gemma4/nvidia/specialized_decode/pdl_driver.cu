// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <cuda.h>
#include <cuda_runtime.h>

#include "full_chain.cuh"
#include "pdl_gemm.cuh"

namespace {
struct Params {
  CUtensorMap weight, input, scales, output;
  __nv_bfloat16* out;
  float* weight_scales;
  int rows, sms;
};

template <int N, int BN, int Stages, int SplitK = 1>
auto kernel() {
  using namespace deep_gemm;
  using Scheduler = NormalSchedulerSwapAB<N, 64, BN, 1, 1>;
  return gemma4_pdl_gemm_kernel<N, 5376 / SplitK, 64, BN, 128, 1, Stages, 128,
                                128, 1, Scheduler, NormalSchedulerInputSwapAB,
                                5376>;
}

template <int BN, int Stages>
constexpr int smem_size() {
  return 64 * BN * 2 + Stages * (64 * 128 + BN * 128 + 128) + 168 +
         2 * Stages * sizeof(cutlass::arch::ClusterTransactionBarrier);
}

template <int N, int BN, int Stages, int SplitK = 1>
int initialize_kernel() {
  return int(cudaFuncSetAttribute(kernel<N, BN, Stages, SplitK>(),
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smem_size<BN, Stages>()));
}

int encode(CUtensorMap* map, void* data, CUtensorMapDataType dtype,
           uint64_t cols, uint64_t rows, uint64_t stride, uint32_t tile_cols,
           uint32_t tile_rows, CUtensorMapSwizzle swizzle) {
  uint64_t dims[] = {cols, rows};
  uint32_t tile[] = {tile_cols, tile_rows}, step[] = {1, 1};
  return int(cuTensorMapEncodeTiled(map, dtype, 2, data, dims, &stride, tile,
                                    step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                    swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template <int N, int BN, int Stages, int SplitK = 1>
int launch(Params& p, cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(SplitK == 1 ? p.sms : (N / 64) * ((p.rows + BN - 1) / BN),
                     SplitK, 1);
  cfg.blockDim = 256;
  cfg.dynamicSmemBytes = smem_size<BN, Stages>();
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {1, 1, 1};
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  deep_gemm::NormalSchedulerInputSwapAB input{uint32_t(p.rows), nullptr};
  return int(cudaLaunchKernelEx(&cfg, kernel<N, BN, Stages, SplitK>(), p.out,
                                p.weight_scales, input, p.weight, p.input,
                                p.scales, p.output));
}

template <int N>
constexpr bool gate_up = N == 5376 || N == 10752 || N == 21504;

template <int N>
int initialize_shape() {
  int e = initialize_kernel<N, 16, 16>();
  if constexpr (gate_up<N>) {
    if (!e) e = initialize_kernel<N, 32, 8>();
    if constexpr (N == 10752) {
      if (!e) e = initialize_kernel<N, 16, 9>();
      if (!e) e = initialize_kernel<N, 32, 9>();
    }
  } else {
    if (!e) e = initialize_kernel<N, 16, 7, 6>();
  }
  return e;
}

template <int N>
int launch_shape(Params& p, cudaStream_t stream, bool split_k,
                 bool fused_gate_producer) {
  if constexpr (gate_up<N>) {
    if (split_k) return int(cudaErrorInvalidValue);
    if constexpr (N == 10752) {
      if (fused_gate_producer && p.sms == 132) {
        // TP4 gate/up on H100 at the measured MTP verification sizes.
        if (p.rows == 5) {
          p.sms = 84;
          return launch<N, 16, 9>(p, stream);
        }
        if (p.rows == 20) {
          p.sms = 84;
          return launch<N, 32, 9>(p, stream);
        }
      }
    }
    if (p.rows > 16) return launch<N, 32, 8>(p, stream);
  } else {
    if (split_k) return launch<N, 16, 7, 6>(p, stream);
  }
  return launch<N, 16, 16>(p, stream);
}

// Sliding/global QKV and gate/up shards for TP8, TP4 and TP2.
#define PROJECTION_SIZES(F) \
  F(2048) F(3072) F(4096) F(5120) F(8192) F(10240) F(5376) F(10752) F(21504)
}  // namespace

extern "C" int initialize_pdl() {
  int e = 0;
#define INIT(N) \
  if (!e) e = initialize_shape<N>();
  PROJECTION_SIZES(INIT)
#undef INIT
  return e;
}

static int launch_norm_gemm_impl(
    const __nv_bfloat16* x, const void* residual, const __nv_bfloat16* post,
    const __nv_bfloat16* pre, const __nv_bfloat16* scalar, void* carry, void* q,
    float* scales, void* weight, float* weight_scales, __nv_bfloat16* output,
    int rows, int n, int mode, int sms, cudaStream_t stream, bool split_k) {
  bool valid_shape = false;
  switch (n) {
#define VALID(N)        \
  case N:               \
    valid_shape = true; \
    break;
    PROJECTION_SIZES(VALID)
#undef VALID
  }
  const bool is_gate_up = n == 5376 || n == 10752 || n == 21504;
  if (rows < 1 || rows >= 32 || !valid_shape || mode < 0 ||
      (mode > 2 && mode != 11 && mode != 12) || sms < 1)
    return int(cudaErrorInvalidValue);
  if (split_k && (is_gate_up || rows > 8)) return int(cudaErrorInvalidValue);
  const int pitch = (rows + 3) / 4 * 4;
  const int bn = is_gate_up && rows > 16 ? 32 : 16;
  Params p{};
  p.rows = rows;
  p.sms = sms;
  p.out = output;
  p.weight_scales = weight_scales;
  int e = encode(&p.weight, weight, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5376, n,
                 5376, 128, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = encode(&p.input, q, CU_TENSOR_MAP_DATA_TYPE_UINT8, 5376, rows, 5376,
               128, bn, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = encode(&p.scales, scales, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, pitch, 42,
               pitch * 4, bn, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!e)
    e = encode(&p.output, output, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, rows,
               n * 2, 64, bn < rows ? bn : rows, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (e) return e;

#define NORM(F, S, I, B)                                                  \
  chain<8, F, S, true, I, true, true, true, B><<<rows, 672, 0, stream>>>( \
      x, residual, post, pre, carry, q, scales, pitch, 1e-6f, scalar)
  // A null producer input consumes the fused collective's activation buffers.
  if (x != nullptr) {
    if (mode == 0) {
      NORM(false, false, false, false);
    } else if (mode == 1) {
      NORM(true, false, false, false);
    } else if (mode == 11) {
      NORM(false, false, false, true);
    } else if (mode == 12) {
      NORM(true, true, true, true);
    } else {
      NORM(true, true, true, false);
    }
  }
#undef NORM
  e = int(cudaGetLastError());
  if (e) return e;
  switch (n) {
#define LAUNCH(N) \
  case N:         \
    return launch_shape<N>(p, stream, split_k, x == nullptr && mode == 11);
    PROJECTION_SIZES(LAUNCH)
#undef LAUNCH
  }
  return int(cudaErrorInvalidValue);
}
#undef PROJECTION_SIZES

extern "C" int launch_norm_gemm(
    const __nv_bfloat16* x, const void* residual, const __nv_bfloat16* post,
    const __nv_bfloat16* pre, const __nv_bfloat16* scalar, void* carry, void* q,
    float* scales, void* weight, float* weight_scales, __nv_bfloat16* output,
    int rows, int n, int mode, int sms, cudaStream_t stream) {
  return launch_norm_gemm_impl(x, residual, post, pre, scalar, carry, q, scales,
                               weight, weight_scales, output, rows, n, mode,
                               sms, stream, false);
}

extern "C" int launch_norm_gemm_split(
    const __nv_bfloat16* x, const void* residual, const __nv_bfloat16* post,
    const __nv_bfloat16* pre, const __nv_bfloat16* scalar, void* carry, void* q,
    float* scales, void* weight, float* weight_scales, __nv_bfloat16* output,
    int rows, int n, int mode, int sms, cudaStream_t stream) {
  return launch_norm_gemm_impl(x, residual, post, pre, scalar, carry, q, scales,
                               weight, weight_scales, output, rows, n, mode,
                               sms, stream, true);
}
