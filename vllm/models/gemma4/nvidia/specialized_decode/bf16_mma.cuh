// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include "mma_utils.cuh"

#include <type_traits>
#include <utility>
#include <cute/arch/mma_sm90_gmma.hpp>

namespace deep_gemm {
template <int Width>
struct Gemma4BF16MMA {
  static_assert(Width == 16 || Width == 32);
  static constexpr int M = 64, N = Width, K = 16;
  static constexpr int kNumAccum = M * N / 128;
  using Instruction = std::conditional_t<
      N == 16,
      cute::SM90::GMMA::MMA_64x16x16_F32BF16BF16_SS<cute::SM90::GMMA::Major::K,
                                                    cute::SM90::GMMA::Major::K>,
      cute::SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<
          cute::SM90::GMMA::Major::K, cute::SM90::GMMA::Major::K>>;

  template <size_t... I>
  __device__ static void apply(uint64_t a, uint64_t b, float* d, bool scale,
                               std::index_sequence<I...>) {
    Instruction::fma(a, b, d[I]...,
                     static_cast<cute::SM90::GMMA::ScaleOut>(scale));
  }

  __device__ static void wgmma(uint64_t a, uint64_t b, float* d, bool scale) {
    apply(a, b, d, scale, std::make_index_sequence<kNumAccum>{});
  }
};

template <int N, bool BF16>
struct Gemma4MMASelector;

template <int N>
struct Gemma4MMASelector<N, false> : FP8MMASelector<N> {};

template <int N>
struct Gemma4MMASelector<N, true> {
  using type = Gemma4BF16MMA<N>;
};
}  // namespace deep_gemm
