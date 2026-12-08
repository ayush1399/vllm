# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""BF16 target projections with independent weight staging on Hopper."""

import functools

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from .full_chain import allocate, full_chain
from .pdl import PDL_OUTPUT_SIZES, QKV_OUTPUT_SIZES, _bf16_library, _sms

logger = init_logger(__name__)


@functools.cache
def initialize(device: torch.device) -> bool:
    if not current_platform.is_device_capability(90):
        return False
    try:
        with torch.accelerator.device_index(device.index):
            rc = _bf16_library().initialize_bf16_pdl()
        if rc:
            raise RuntimeError(f"CUDA initialization failed ({rc})")
    except (RuntimeError, OSError) as exc:
        logger.warning("Gemma4 BF16 PDL unavailable; using existing GEMMs: %s", exc)
        return False
    return True


@triton.jit
def _reduce_kernel(Partial, Output, SIZE: tl.constexpr, SPLIT_K: tl.constexpr):
    index = tl.program_id(0) * 256 + tl.arange(0, 256)
    accum = tl.full((256,), 0.0, tl.float32)
    for split in range(SPLIT_K):
        accum += tl.load(Partial + split * SIZE + index, index < SIZE, 0.0)
    tl.store(Output + index, accum, index < SIZE)


def norm_gemm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    scalar: torch.Tensor,
    weight: torch.Tensor,
    mode: int,
    compact_carry: bool = False,
    split_k: int = 1,
    all_reduce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    if (
        mode not in (0, 1, 2)
        or hidden != 5376
        or rows <= 0
        or weight.ndim != 2
        or weight.shape[1] != hidden
        or weight.shape[0] not in PDL_OUTPUT_SIZES
        or weight.dtype != torch.bfloat16
        or weight.device != x.device
        or not weight.is_contiguous()
        or split_k not in (1, 2, 6)
        or (split_k == 6 and weight.shape[0] not in QKV_OUTPUT_SIZES)
        or (split_k > 1 and rows >= 32)
    ):
        raise ValueError("Unsupported Gemma4 BF16 normalization/projection")
    carry, activation, _ = full_chain(
        x, residual, post, pre, scalar, mode, 1e-6, compact_carry, False, all_reduce
    )
    if rows >= 32:
        return carry, torch.nn.functional.linear(activation, weight)
    width = weight.shape[0]
    output = x.new_empty((rows, width))
    partial = (
        output
        if split_k == 1
        else torch.empty((split_k, rows, width), device=x.device, dtype=torch.float32)
    )
    if not initialize(x.device):
        raise RuntimeError("Gemma4 BF16 PDL was not initialized")
    with torch.accelerator.device_index(x.device.index):
        rc = _bf16_library().launch_bf16_projection(
            activation.data_ptr(),
            weight.data_ptr(),
            partial.data_ptr(),
            rows,
            width,
            _sms(x.device),
            split_k,
            torch.cuda.current_stream().cuda_stream,
        )
    if rc:
        raise RuntimeError(f"Gemma4 BF16 PDL launch failed ({rc})")
    if split_k == 6:
        return carry, partial
    if split_k > 1:
        _reduce_kernel[(triton.cdiv(rows * width, 256),)](
            partial, output, rows * width, split_k
        )
    return carry, output


def norm_gemm_fake(
    x,
    residual,
    post,
    pre,
    scalar,
    weight,
    mode,
    compact_carry=False,
    split_k=1,
    all_reduce=False,
):
    carry, _, _ = allocate(x, mode, compact_carry, False)
    shape = (
        (6, x.shape[0], weight.shape[0])
        if split_k == 6
        else (x.shape[0], weight.shape[0])
    )
    return carry, x.new_empty(shape, dtype=torch.float32 if split_k == 6 else x.dtype)


direct_register_custom_op("gemma4_bf16_norm_gemm", norm_gemm, fake_impl=norm_gemm_fake)


def norm_qkv_prep(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    pre: torch.Tensor,
    scalar: torch.Tensor,
    weight: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope: torch.Tensor,
    positions: torch.Tensor,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    round_before_weight: bool,
    layer_name: str,
    all_reduce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from .attention import prepare_cached

    if x.shape[0] <= 8:
        carry, qkv = norm_gemm(
            x, residual, post, pre, scalar, weight, 2, True, 6, all_reduce
        )
    else:
        carry, activation, _ = full_chain(
            x, residual, post, pre, scalar, 2, 1e-6, True, False, all_reduce
        )
        qkv = torch.nn.functional.linear(activation, weight)
    return carry, prepare_cached(
        qkv,
        q_weight,
        k_weight,
        rope,
        positions,
        q_heads,
        kv_heads,
        head_dim,
        round_before_weight,
        layer_name,
    )


def norm_qkv_prep_fake(
    x,
    residual,
    post,
    pre,
    scalar,
    weight,
    q_weight,
    k_weight,
    rope,
    positions,
    q_heads,
    kv_heads,
    head_dim,
    round_before_weight,
    layer_name,
    all_reduce=False,
):
    return x.new_empty(x.shape), x.new_empty((x.shape[0], q_heads * head_dim))


direct_register_custom_op(
    "gemma4_bf16_norm_qkv_prep", norm_qkv_prep, fake_impl=norm_qkv_prep_fake
)
