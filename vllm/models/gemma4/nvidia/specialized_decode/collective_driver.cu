// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include "flashinfer/comm/trtllm_mnnvl_allreduce.cuh"
#include "full_chain.cuh"
namespace fi = flashinfer::trtllm_mnnvl_allreduce;
template <int World, int Mode, bool Quant>
__global__ void fused_chain(const __nv_bfloat16* x, const void* residual,
                            const __nv_bfloat16* post, const __nv_bfloat16* pre,
                            const __nv_bfloat16* scalar, void* carry,
                            void* output, float* scales, void** peers,
                            void* multicast, uint32_t* flags, int rank,
                            int rows) {
  constexpr int E = 8, Threads = 672;
  const int tid = threadIdx.x, row = blockIdx.x, offset = row * 5376 + tid * E;
  // Let dependent projections stage weights while the reduction waits.
  if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
  cudaGridDependencySynchronize();
  fi::LamportFlags<float4, false> state(flags, 1);
  auto* mc = static_cast<__nv_bfloat16*>(state.getCurLamportBuf(multicast));
  auto* local =
      static_cast<__nv_bfloat16*>(state.getCurLamportBuf(peers[rank]));
  fi::PackedVec<float4, __nv_bfloat16> contribution;
  contribution.packed = fi::loadPacked<float4>(x + offset);
  fi::sanitizeLamportPayload<float4, __nv_bfloat16>(contribution);
  reinterpret_cast<float4*>(mc + row * 5376 * World + rank * 5376)[tid] =
      contribution.packed;
  state.ctaArrive();
  state.clearDirtyLamportBuf(peers[rank], -1);
  auto reduced =
      fi::utils::reduceLamportRanksChunked<World, World, __nv_bfloat16, float4,
                                           E>(local, row, 5376, tid * E);
  float value[E], sum = 0.f;
  BVec<E> pw = reinterpret_cast<const BVec<E>*>(post)[tid];
  BVec<E> nw = reinterpret_cast<const BVec<E>*>(pre)[tid];
  FVec<E> rv;
  if constexpr (Mode == 2)
    rv = reinterpret_cast<const FVec<E>*>(residual)[row * Threads + tid];
  else {
    auto r = reinterpret_cast<const BVec<E>*>(residual)[row * Threads + tid];
#pragma unroll
    for (int j = 0; j < E; ++j) rv.v[j] = __bfloat162float(r.v[j]);
  }
#pragma unroll
  for (int j = 0; j < E; ++j) {
    value[j] = __bfloat162float(reduced.elements[j]);
    sum += value[j] * value[j];
  }
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float inverse;
  float total = Reduce(temp).Sum(sum);
  if (tid == 0) inverse = rsqrtf(total / 5376 + 1e-6f);
  __syncthreads();
  float post_inverse = inverse;
  sum = 0.f;
  FVec<E> cr;
#pragma unroll
  for (int j = 0; j < E; ++j) {
    value[j] =
        fmaf(value[j] * post_inverse, __bfloat162float(pw.v[j]), rv.v[j]);
    if constexpr (Mode == 2) value[j] *= __bfloat162float(*scalar);
    sum += value[j] * value[j];
    if constexpr (Mode == 2)
      value[j] = __bfloat162float(__float2bfloat16_rn(value[j]));
    cr.v[j] = value[j];
  }
  if constexpr (Mode == 2) {
    BVec<E> c;
#pragma unroll
    for (int j = 0; j < E; ++j) c.v[j] = __float2bfloat16_rn(cr.v[j]);
    reinterpret_cast<BVec<E>*>(carry)[row * Threads + tid] = c;
  } else
    reinterpret_cast<FVec<E>*>(carry)[row * Threads + tid] = cr;
  __syncthreads();
  total = Reduce(temp).Sum(sum);
  if (tid == 0) inverse = rsqrtf(total / 5376 + 1e-6f);
  __syncthreads();
  float maximum = 0.f;
  BVec<E> norm;
#pragma unroll
  for (int j = 0; j < E; ++j) {
    value[j] = __bfloat162float(
        __float2bfloat16_rn(value[j] * inverse * __bfloat162float(nw.v[j])));
    norm.v[j] = __float2bfloat16_rn(value[j]);
    maximum = fmaxf(maximum, fabsf(value[j]));
  }
  if constexpr (!Quant)
    reinterpret_cast<BVec<E>*>(output)[row * Threads + tid] = norm;
  else {
#pragma unroll
    for (int mask = 8; mask; mask /= 2)
      maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, mask, 16));
    float scale, inv;
    if (rows < 32) {
      inv = maximum != 0.f ? __fdividef(448.f, maximum) : 1.f;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(inv));
    } else {
      scale = fmaxf(fmaxf(maximum, 1e-10f) / 448.f, 1e-10f);
      unsigned bits = __float_as_uint(scale);
      scale = __uint_as_float((((bits >> 23) & 255) + ((bits & 0x7fffff) != 0))
                              << 23);
      inv = 1.f / scale;
    }
    if (tid % 16 == 0) scales[(tid / 16) * ((rows + 3) / 4 * 4) + row] = scale;
    QVec<E> q;
#pragma unroll
    for (int j = 0; j < E; ++j) q.v[j] = __nv_fp8_e4m3(value[j] * inv);
    reinterpret_cast<QVec<E>*>(output)[row * Threads + tid] = q;
  }
  state.waitAndUpdate(
      {static_cast<uint32_t>(rows * 5376 * World * 2), 0, 0, 0});
}
template <int World, int Mode, bool Quant>
int launch(const void* x, const void* r, const void* p, const void* n,
           const void* s, void* c, void* y, void* a, void** peers, void* mc,
           uint32_t* flags, int rank, int rows, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows);
  config.blockDim = 672;
  config.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  config.attrs = &attr;
  config.numAttrs = 1;
  return int(cudaLaunchKernelEx(&config, fused_chain<World, Mode, Quant>,
                                static_cast<const __nv_bfloat16*>(x), r,
                                static_cast<const __nv_bfloat16*>(p),
                                static_cast<const __nv_bfloat16*>(n),
                                static_cast<const __nv_bfloat16*>(s), c, y,
                                static_cast<float*>(a), peers, mc, flags, rank,
                                rows));
}
extern "C" int launch_chain_collective(const void* x, const void* r,
                                       const void* p, const void* n,
                                       const void* s, void* c, void* y, void* a,
                                       void** peers, void* mc, uint32_t* flags,
                                       int world, int rank, int rows, int mode,
                                       int quant, cudaStream_t stream) {
  if (rows < 1 || rows > 128 || rank < 0 || rank >= world || mode < 0 ||
      mode > 2)
    return int(cudaErrorInvalidValue);
#define RUN(W, M)                                                              \
  if (quant)                                                                   \
    return launch<W, M, true>(x, r, p, n, s, c, y, a, peers, mc, flags, rank,  \
                              rows, stream);                                   \
  else                                                                         \
    return launch<W, M, false>(x, r, p, n, s, c, y, a, peers, mc, flags, rank, \
                               rows, stream)
#define WORLD(W)     \
  if (world == W) {  \
    if (mode == 0) { \
      RUN(W, 0);     \
    }                \
    if (mode == 1) { \
      RUN(W, 1);     \
    }                \
    if (mode == 2) { \
      RUN(W, 2);     \
    }                \
  }
  WORLD(2);
  WORLD(4);
  WORLD(8);
#undef WORLD
#undef RUN
  return int(cudaErrorInvalidValue);
}
