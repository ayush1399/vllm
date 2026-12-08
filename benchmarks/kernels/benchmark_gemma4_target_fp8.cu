// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>

#include "../../vllm/models/gemma4/nvidia/specialized_decode/pdl_gemm.cuh"

namespace deep_gemm {
template <>
struct Gemma4MMASelector<8, false> {
  struct type {
    static constexpr int M = 64, N = 8, K = 32, kNumAccum = 4;
    __device__ static void wgmma(uint64_t a, uint64_t b, float* d, bool scale) {
      cute::SM90::GMMA::MMA_64x8x32_F32E4M3E4M3_SS_TN<>::fma(
          a, b, d[0], d[1], d[2], d[3],
          static_cast<cute::SM90::GMMA::ScaleOut>(scale));
    }
  };
};
}  // namespace deep_gemm

namespace {
template <int K>
constexpr int stages = K == 2688                 ? 7
                       : K == 5376 || K == 10752 ? 14
                                                 : 8;

template <int N, int K, int Stages = stages<K>>
auto kernel() {
  using namespace deep_gemm;
  using Scheduler = NormalSchedulerSwapAB<N, 64, 8, 1, 1>;
  return gemma4_pdl_gemm_kernel<N, K, 64, 8, 128, 1, Stages, 128, 128, 1,
                                Scheduler, NormalSchedulerInputSwapAB>;
}

template <int K, int Stages = stages<K>>
constexpr int smem() {
  using Barrier = cutlass::arch::ClusterTransactionBarrier;
  return 1024 + Stages * (64 * 128 + 8 * 128 + 128) +
         ((K / 128 * 4 + sizeof(Barrier) - 1) / sizeof(Barrier)) *
             sizeof(Barrier) +
         2 * Stages * sizeof(Barrier);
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

template <int N, int K, int Stages = stages<K>>
int launch(void* x, void* a, void* w, void* s, void* y, int rows, int pitch,
           int sms, cudaStream_t stream) {
  CUtensorMap weight{}, input{}, scales{}, output{};
  int e = encode(&weight, w, CU_TENSOR_MAP_DATA_TYPE_UINT8, K, N, K, 128, 64,
                 CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = encode(&input, x, CU_TENSOR_MAP_DATA_TYPE_UINT8, K, rows, K, 128, 8,
               CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = encode(&scales, a, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, pitch, K / 128,
               pitch * 4, 8, 1, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (!e)
    e = encode(&output, y, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, N, rows, N * 2, 64,
               std::min(8, rows), CU_TENSOR_MAP_SWIZZLE_NONE);
  if (e) return e;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(sms);
  cfg.blockDim = 256;
  cfg.dynamicSmemBytes = smem<K, Stages>();
  cfg.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  deep_gemm::NormalSchedulerInputSwapAB params{uint32_t(rows), nullptr};
  return int(cudaLaunchKernelEx(
      &cfg, kernel<N, K, Stages>(), static_cast<__nv_bfloat16*>(y),
      static_cast<float*>(s), params, weight, input, scales, output));
}

#define SHAPES(F) \
  F(5376, 1024)   \
  F(5376, 2048)   \
  F(5376, 2688)   \
  F(5376, 4096)   \
  F(5376, 5376)   \
  F(5376, 8192)   \
  F(5376, 10752)  \
  F(2048, 5376)   \
  F(3072, 5376)   \
  F(4096, 5376)   \
  F(5120, 5376)   \
  F(8192, 5376)   \
  F(10240, 5376)  \
  F(10752, 5376)  \
  F(21504, 5376)

template <int Stages>
int initialize_stages() {
  int e = 0;
#define INIT(N, K)                                                            \
  if (!e)                                                                     \
    e = int(cudaFuncSetAttribute(kernel<N, K, Stages>(),                      \
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                 smem<K, Stages>()));
  SHAPES(INIT)
#undef INIT
  return e;
}

template <int Stages>
int launch_stages(void* x, void* a, void* w, void* s, void* y, int rows, int n,
                  int k, int pitch, int sms, cudaStream_t stream) {
#define RUN(N, K)       \
  if (n == N && k == K) \
    return launch<N, K, Stages>(x, a, w, s, y, rows, pitch, sms, stream);
  SHAPES(RUN)
#undef RUN
  return int(cudaErrorInvalidValue);
}
}  // namespace

extern "C" int initialize_target() {
  int e = 0;
#define INIT(N, K)                                                            \
  if (!e)                                                                     \
    e = int(cudaFuncSetAttribute(kernel<N, K>(),                              \
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                 smem<K>()));
  SHAPES(INIT)
#undef INIT
  return e;
}

extern "C" int launch_target(void* x, void* a, void* w, void* s, void* y,
                             int rows, int n, int k, int pitch, int sms,
                             cudaStream_t stream) {
  if (rows <= 0 || rows > 8 || pitch < rows || pitch % 4 || sms <= 0)
    return int(cudaErrorInvalidValue);
#define LAUNCH(N, K)    \
  if (n == N && k == K) \
    return launch<N, K>(x, a, w, s, y, rows, pitch, sms, stream);
  SHAPES(LAUNCH)
#undef LAUNCH
  return int(cudaErrorInvalidValue);
}
#undef SHAPES

extern "C" int initialize_target_stages(int stages) {
#define INIT(S) \
  if (stages == S) return initialize_stages<S>();
  INIT(2);
  INIT(4);
  INIT(7);
  INIT(8);
  INIT(14);
  INIT(16);
#undef INIT
  return int(cudaErrorInvalidValue);
}

extern "C" int launch_target_stages(void* x, void* a, void* w, void* s, void* y,
                                    int rows, int n, int k, int pitch, int sms,
                                    int stages, cudaStream_t stream) {
  if (rows <= 0 || rows > 8 || pitch < rows || pitch % 4 || sms <= 0)
    return int(cudaErrorInvalidValue);
#define RUN(S)     \
  if (stages == S) \
    return launch_stages<S>(x, a, w, s, y, rows, n, k, pitch, sms, stream);
  RUN(2);
  RUN(4);
  RUN(7);
  RUN(8);
  RUN(14);
  RUN(16);
#undef RUN
  return int(cudaErrorInvalidValue);
}
