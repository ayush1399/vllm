# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Reuse immutable zero residual storage for the Gemma4 assistant."""

import torch
from torch import fx
from torch.fx.experimental.symbolic_shapes import statically_known_true

from vllm.compilation.passes.fusion import allreduce_rms_fusion as fusion
from vllm.compilation.passes.inductor_pass import InductorPass
from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

HIDDEN = 1024
ROW_CAP = 5
DTYPE = torch.bfloat16
PATTERN = fusion.ar_fusion_patterns.kARResidualRMSNorm
ORIGINAL = fusion.flashinfer_trtllm_fused_allreduce_norm
ZERO_LIKE = torch.ops.aten.zeros_like.default
FULL = torch.ops.aten.full.default
ZEROS = torch.ops.aten.zeros.default
BUFFERS = {}


def reserve(device):
    assert device.type == "cuda" and device.index is not None
    if device not in BUFFERS:
        with torch.accelerator.device_index(device.index):
            zero = torch.zeros((ROW_CAP, HIDDEN), device=device, dtype=DTYPE)
            torch.accelerator.current_stream(device.index).synchronize()
        BUFFERS[device] = zero


def allreduce_rms_cached_zero(
    allreduce_in: torch.Tensor,
    norm_out: torch.Tensor,
    rms_gamma: torch.Tensor,
    rms_eps: float,
    world_size: int,
    launch_with_pdl: bool,
    fp32_acc: bool,
    max_token_num: int,
) -> None:
    cached = BUFFERS.get(allreduce_in.device)
    rows, hidden = allreduce_in.shape
    if (
        cached is not None
        and 0 < rows <= cached.size(0)
        and hidden == cached.size(1)
        and allreduce_in.dtype == cached.dtype
        and allreduce_in.is_contiguous()
    ):
        residual = cached.narrow(0, 0, rows)
    else:
        residual = torch.zeros_like(allreduce_in)
    fusion.call_trtllm_fused_allreduce_norm(
        allreduce_in,
        residual,
        rms_gamma,
        rms_eps,
        world_size,
        launch_with_pdl,
        fp32_acc,
        max_token_num,
        PATTERN,
        norm_out=norm_out,
    )


direct_register_custom_op(
    "gemma4_draft_allreduce_rms_cached_zero",
    allreduce_rms_cached_zero,
    mutates_args=["allreduce_in", "norm_out"],
)
CACHED = torch.ops.vllm.gemma4_draft_allreduce_rms_cached_zero.default


def eligible_zero(x, residual):
    if not isinstance(x, fx.Node) or not isinstance(residual, fx.Node):
        return False
    if residual.op != "call_function":
        return False
    x_value = x.meta.get("val")
    if (
        x_value is None
        or x_value.dtype != DTYPE
        or x_value.ndim != 2
        or not statically_known_true(x_value.size(1) == HIDDEN)
        or statically_known_true(x_value.size(0) > ROW_CAP)
    ):
        return False
    if residual.target == ZERO_LIKE:
        return residual.args == (x,) and not residual.kwargs
    if residual.target == FULL:
        if len(residual.args) != 2 or type(residual.args[1]) not in (int, float):
            return False
        if residual.args[1] != 0:
            return False
    elif residual.target != ZEROS:
        return False
    zero_value = residual.meta.get("val")
    return (
        zero_value is not None
        and zero_value.ndim == x_value.ndim
        and zero_value.device == x_value.device
        and zero_value.dtype == x_value.dtype
        and zero_value.is_contiguous()
        and all(
            statically_known_true(a == b)
            for a, b in zip(zero_value.shape, x_value.shape, strict=True)
        )
    )


def rewrite_after_defunctionalization(graph):
    replaced = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != ORIGINAL or node.args:
            continue
        params = dict(node.kwargs)
        x, residual = params.get("allreduce_in"), params.get("residual")
        if (
            params.get("pattern_code") != PATTERN
            or params.get("norm_out") is None
            or any(
                params.get(key) is not None
                for key in ("quant_out", "scale_out", "scale_factor")
            )
            or params.get("weight_bias", 0.0) != 0.0
            or not isinstance(residual, fx.Node)
            or not eligible_zero(x, residual)
            or tuple(residual.users) != (node,)
        ):
            continue
        for name in (
            "residual",
            "pattern_code",
            "quant_out",
            "scale_out",
            "scale_factor",
            "weight_bias",
        ):
            params.pop(name, None)
        # Preserve the stock in-place data dependencies and the two output buffers.
        node.target = CACHED
        node.kwargs = params
        graph.erase_node(residual)
        replaced += 1
    return replaced


class CachedZeroPostPass(InductorPass):
    def __init__(self, stock):
        self.stock = stock

    def __call__(self, graph):
        self.stock(graph)
        rewrite_after_defunctionalization(graph)

    def uuid(self):
        return self.hash_source(
            self.stock.uuid(),
            f"{HIDDEN}:{ROW_CAP}:{DTYPE}",
            type(self),
            rewrite_after_defunctionalization,
            eligible_zero,
            allreduce_rms_cached_zero,
        )


def enabled(config: VllmConfig) -> bool:
    additional = config.additional_config
    spec = config.speculative_config
    draft = config.model_config
    if (
        not current_platform.is_cuda()
        or not isinstance(additional, dict)
        or additional.get("gemma4_cached_draft_zero") is not True
        or config.scheduler_config.max_num_seqs != 1
        or config.parallel_config.tensor_parallel_size != 8
        or spec is None
        or spec.method != "mtp"
        or spec.num_speculative_tokens != 4
        or draft is None
        or draft.hf_config.model_type != "gemma4_assistant"
        or draft.dtype != DTYPE
        or draft.quantization is not None
    ):
        return False
    target = spec.target_model_config
    return target is not None and target.dtype == DTYPE and target.quantization is None
