// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>

#include "pdl_gemm.cuh"

namespace {
template <int N, int BN, int Stages, int SplitK>
auto bf16_kernel() {
  using namespace deep_gemm;
  using Scheduler = NormalSchedulerSwapAB<N, 64, BN, 1, 1>;
  return gemma4_pdl_gemm_kernel<N, 5376 / SplitK, 64, BN, 64, 1, Stages, 128,
                                128, 1, Scheduler, NormalSchedulerInputSwapAB,
                                5376, true>;
}

template <int BN, int Stages>
constexpr int bf16_smem() {
  return 64 * BN * 2 + Stages * (64 * 64 + BN * 64) * 2 +
         2 * Stages * sizeof(cutlass::arch::ClusterTransactionBarrier);
}

template <int N, int BN, int Stages, int SplitK>
int init_bf16_kernel() {
  return int(cudaFuncSetAttribute(bf16_kernel<N, BN, Stages, SplitK>(),
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  bf16_smem<BN, Stages>()));
}

template <int N>
constexpr bool qkv = N != 5376 && N != 10752 && N != 21504;

template <int N>
int init_bf16_shape() {
  int e = init_bf16_kernel<N, 16, 16, 1>();
  if (!e) e = init_bf16_kernel<N, 32, 16, 1>();
  if (!e) e = init_bf16_kernel<N, 16, 14, 2>();
  if (!e) e = init_bf16_kernel<N, 32, 14, 2>();
  if constexpr (qkv<N>) {
    if (!e) e = init_bf16_kernel<N, 16, 14, 6>();
    if (!e) e = init_bf16_kernel<N, 32, 14, 6>();
  }
  return e;
}

int bf16_encode(CUtensorMap* map, void* data, uint64_t cols, uint64_t rows,
                uint32_t tile_cols, uint32_t tile_rows,
                CUtensorMapSwizzle swizzle) {
  uint64_t dims[] = {cols, rows}, stride = cols * 2;
  uint32_t tile[] = {tile_cols, tile_rows}, step[] = {1, 1};
  return int(cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, data, dims, &stride, tile, step,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

template <int N, int BN, int Stages, int SplitK>
int bf16_launch(void* activation, void* weight, void* output, int rows, int sms,
                cudaStream_t stream) {
  CUtensorMap a{}, b{}, d{}, unused{};
  int e = bf16_encode(&a, weight, 5376, N, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = bf16_encode(&b, activation, 5376, rows, 64, BN,
                    CU_TENSOR_MAP_SWIZZLE_128B);
  if (!e)
    e = bf16_encode(&d, output, N, rows, 64, std::min(BN, rows),
                    CU_TENSOR_MAP_SWIZZLE_NONE);
  if (e) return e;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim =
      dim3(SplitK == 1 ? sms : (N / 64) * ((rows + BN - 1) / BN), SplitK, 1);
  cfg.blockDim = 256;
  cfg.dynamicSmemBytes = bf16_smem<BN, Stages>();
  cfg.stream = stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim = {1, 1, 1};
  attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  deep_gemm::NormalSchedulerInputSwapAB input{uint32_t(rows), nullptr};
  return int(cudaLaunchKernelEx(&cfg, bf16_kernel<N, BN, Stages, SplitK>(),
                                static_cast<__nv_bfloat16*>(output),
                                static_cast<float*>(nullptr), input, a, b,
                                unused, d));
}

template <int N>
int bf16_launch_shape(void* a, void* w, void* y, int rows, int sms, int split,
                      cudaStream_t stream) {
  if (split == 6) {
    if constexpr (qkv<N>) {
      if (rows > 16)
        return bf16_launch<N, 32, 14, 6>(a, w, y, rows, sms, stream);
      return bf16_launch<N, 16, 14, 6>(a, w, y, rows, sms, stream);
    }
    return int(cudaErrorInvalidValue);
  }
  if (split == 2) {
    if (rows > 16) return bf16_launch<N, 32, 14, 2>(a, w, y, rows, sms, stream);
    return bf16_launch<N, 16, 14, 2>(a, w, y, rows, sms, stream);
  }
  if (rows > 16) return bf16_launch<N, 32, 16, 1>(a, w, y, rows, sms, stream);
  return bf16_launch<N, 16, 16, 1>(a, w, y, rows, sms, stream);
}

#define BF16_SIZES(F) \
  F(2048) F(3072) F(4096) F(5120) F(8192) F(10240) F(5376) F(10752) F(21504)
}  // namespace

extern "C" int initialize_bf16_pdl() {
  int e = 0;
#define INIT(N) \
  if (!e) e = init_bf16_shape<N>();
  BF16_SIZES(INIT)
#undef INIT
  return e;
}

extern "C" int launch_bf16_projection(void* a, void* w, void* y, int rows,
                                      int n, int sms, int split,
                                      cudaStream_t stream) {
  if (rows <= 0 || rows >= 32 || sms <= 0 ||
      (split != 1 && split != 2 && split != 6))
    return int(cudaErrorInvalidValue);
  switch (n) {
#define LAUNCH(N) \
  case N:         \
    return bf16_launch_shape<N>(a, w, y, rows, sms, split, stream);
    BF16_SIZES(LAUNCH)
#undef LAUNCH
  }
  return int(cudaErrorInvalidValue);
}
#undef BF16_SIZES
