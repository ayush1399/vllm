// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include "flashinfer/comm/trtllm_mnnvl_allreduce.cuh"
#include "full_chain.cuh"
namespace fi = flashinfer::trtllm_mnnvl_allreduce;
template <int World, int Mode, bool Quant, int E, bool EarlyLaunch = true>
__global__ void fused_chain(const __nv_bfloat16* x, const void* residual,
                            const __nv_bfloat16* post, const __nv_bfloat16* pre,
                            const __nv_bfloat16* scalar, void* carry,
                            void* output, float* scales, void** peers,
                            void* multicast, uint32_t* flags, int rank,
                            int rows) {
  constexpr int Active = 5376 / E, Threads = ((Active + 31) / 32) * 32;
  constexpr int GroupThreads = 128 / E;
  const int tid = threadIdx.x, row = blockIdx.x, offset = row * 5376 + tid * E;
  if constexpr (EarlyLaunch) {
    if (tid == 0) cudaTriggerProgrammaticLaunchCompletion();
  }
  fi::LamportFlags<float4, false> state(flags, 2);
  auto* broadcast = static_cast<__nv_bfloat16*>(
      state.getCurLamportBuf(peers[rank], fi::MNNVLTwoShotStage::BROADCAST));
  state.ctaArrive();
  float value[E], sum = 0.f;
  BVec<E> pw, nw;
  FVec<E> rv;
  if ((E == 8 || tid < Active)) {
    auto* ptr = reinterpret_cast<float4*>(broadcast + offset);
#pragma unroll
    for (int chunk = 0; chunk < E / 8; ++chunk) {
      fi::PackedVec<float4, __nv_bfloat16> reduced;
      auto loaded = fi::loadPackedVolatile<float4>(ptr + chunk);
      while (fi::isLamportDirty(loaded))
        loaded = fi::loadPackedVolatile<float4>(ptr + chunk);
      reduced.packed = loaded.packed;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        value[chunk * 8 + j] = __bfloat162float(reduced.elements[j]);
        sum += value[chunk * 8 + j] * value[chunk * 8 + j];
      }
    }
    pw = reinterpret_cast<const BVec<E>*>(post)[tid];
    nw = reinterpret_cast<const BVec<E>*>(pre)[tid];
    if constexpr (Mode == 2)
      rv = reinterpret_cast<const FVec<E>*>(residual)[row * Active + tid];
    else {
      auto r = reinterpret_cast<const BVec<E>*>(residual)[row * Active + tid];
#pragma unroll
      for (int j = 0; j < E; ++j) rv.v[j] = __bfloat162float(r.v[j]);
    }
  }
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float inverse;
  float total = Reduce(temp).Sum(sum);
  if (tid == 0) inverse = rsqrtf(total / 5376 + 1e-6f);
  __syncthreads();
  float post_inverse = inverse;
  sum = 0.f;
  if ((E == 8 || tid < Active)) {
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
      reinterpret_cast<BVec<E>*>(carry)[row * Active + tid] = c;
    } else
      reinterpret_cast<FVec<E>*>(carry)[row * Active + tid] = cr;
  }
  __syncthreads();
  total = Reduce(temp).Sum(sum);
  if (tid == 0) inverse = rsqrtf(total / 5376 + 1e-6f);
  __syncthreads();
  const unsigned active_lanes =
      E == 8 ? 0xffffffff : __ballot_sync(0xffffffff, tid < Active);
  if ((E == 8 || tid < Active)) {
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
      reinterpret_cast<BVec<E>*>(output)[row * Active + tid] = norm;
    else {
#pragma unroll
      for (int mask = GroupThreads / 2; mask; mask /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(active_lanes, maximum, mask,
                                                 GroupThreads));
      float scale, inv;
      if (rows < 32) {
        inv = maximum != 0.f ? __fdividef(448.f, maximum) : 1.f;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(scale) : "f"(inv));
      } else {
        scale = fmaxf(fmaxf(maximum, 1e-10f) / 448.f, 1e-10f);
        unsigned bits = __float_as_uint(scale);
        scale = __uint_as_float(
            (((bits >> 23) & 255) + ((bits & 0x7fffff) != 0)) << 23);
        inv = 1.f / scale;
      }
      if (tid % GroupThreads == 0)
        scales[(tid / GroupThreads) * ((rows + 3) / 4 * 4) + row] = scale;
      QVec<E> q;
#pragma unroll
      for (int j = 0; j < E; ++j) q.v[j] = __nv_fp8_e4m3(value[j] * inv);
      reinterpret_cast<QVec<E>*>(output)[row * Active + tid] = q;
    }
  }
  state.waitAndUpdate(
      {static_cast<uint32_t>(((rows + World - 1) / World) * World * 5376 * 2),
       static_cast<uint32_t>(rows * 5376 * 2), 0, 0});
}
template <int World, int Mode, bool Quant, int E>
int launch(const void* x, const void* r, const void* p, const void* n,
           const void* s, void* c, void* y, void* a, void** peers, void* mc,
           uint32_t* flags, int rank, int rows, cudaStream_t stream) {
  fi::AllReduceKernelParams<__nv_bfloat16> params{};
  params.shardPtr = static_cast<const __nv_bfloat16*>(x);
  params.inputPtrs = reinterpret_cast<__nv_bfloat16**>(peers);
  params.mcastPtr = static_cast<__nv_bfloat16*>(mc);
  params.bufferFlags = flags;
  params.nRanks = World;
  params.rank = rank;
  params.numTokens = rows;
  params.tokenDim = 5376;

  cudaLaunchConfig_t scatter{};
  scatter.gridDim = dim3(rows, (5376 / 8 + 127) / 128);
  scatter.blockDim = 128;
  scatter.stream = stream;
  auto rc = cudaLaunchKernelEx(
      &scatter, fi::twoshotAllreduceKernel<World, __nv_bfloat16, false>,
      params);
  if (rc != cudaSuccess) return int(rc);

  // Finish the scatter/broadcast before the epilogue acquires its Lamport slot.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(rows);
  config.blockDim = ((5376 / E + 31) / 32) * 32;
  config.stream = stream;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 0;
  config.attrs = &attr;
  config.numAttrs = 1;
  auto kernel = fused_chain<World, Mode, Quant, E>;
  if constexpr (E == 16 && Quant && (World == 4 || World == 8)) {
    if (rows == 160) kernel = fused_chain<World, Mode, Quant, E, false>;
  }
  return int(
      cudaLaunchKernelEx(&config, kernel, static_cast<const __nv_bfloat16*>(x),
                         r, static_cast<const __nv_bfloat16*>(p),
                         static_cast<const __nv_bfloat16*>(n),
                         static_cast<const __nv_bfloat16*>(s), c, y,
                         static_cast<float*>(a), peers, mc, flags, rank, rows));
}
template <int E>
int launch_by_shape(const void* x, const void* r, const void* p, const void* n,
                    const void* s, void* c, void* y, void* a, void** peers,
                    void* mc, uint32_t* flags, int world, int rank, int rows,
                    int mode, int quant, cudaStream_t stream) {
  if (rows < 1 || rows > 160 || rank < 0 || rank >= world || mode < 0 ||
      mode > 2)
    return int(cudaErrorInvalidValue);
#define RUN(W, M)                                                           \
  if (quant)                                                                \
    return launch<W, M, true, E>(x, r, p, n, s, c, y, a, peers, mc, flags,  \
                                 rank, rows, stream);                       \
  else                                                                      \
    return launch<W, M, false, E>(x, r, p, n, s, c, y, a, peers, mc, flags, \
                                  rank, rows, stream)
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

extern "C" int launch_chain_two_shot(const void* x, const void* r,
                                     const void* p, const void* n,
                                     const void* s, void* c, void* y, void* a,
                                     void** peers, void* mc, uint32_t* flags,
                                     int world, int rank, int rows, int mode,
                                     int quant, int elements,
                                     cudaStream_t stream) {
  switch (elements) {
    case 8:
      return launch_by_shape<8>(x, r, p, n, s, c, y, a, peers, mc, flags, world,
                                rank, rows, mode, quant, stream);
    case 16:
      return launch_by_shape<16>(x, r, p, n, s, c, y, a, peers, mc, flags,
                                 world, rank, rows, mode, quant, stream);
    case 32:
      return launch_by_shape<32>(x, r, p, n, s, c, y, a, peers, mc, flags,
                                 world, rank, rows, mode, quant, stream);
    default:
      return int(cudaErrorInvalidValue);
  }
}
