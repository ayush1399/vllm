# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Specialized target execution over the stock Gemma4 backbone."""

from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm.model_executor.kernels.linear.scaled_mm.BlockScaledMMLinearKernel import (
    FP8BlockParams,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

from . import full_chain  # noqa: F401
from .activation import SpecializedGemma4MLP
from .attention import SpecializedGemma4Attention, can_prepare_cached, supported
from .config import fused_allreduce_enabled
from .linear import SpecializedUnquantizedLinearMethod
from .norm import _maybe_gemma4_hybrid_norm_quant

if TYPE_CHECKING:
    from vllm.model_executor.models.gemma4 import Gemma4Model


class SpecializedGemma4DecoderLayer(Gemma4DecoderLayer):
    attention_layer_cls = SpecializedGemma4Attention
    mlp_layer_cls = SpecializedGemma4MLP

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for linear in (self.self_attn.qkv_proj, self.mlp.gate_up_proj):
            if type(linear.quant_method) is UnquantizedLinearMethod:
                linear.quant_method = SpecializedUnquantizedLinearMethod()
        self._fuse_norm_quant = (
            not self.enable_moe_block and not self.self_attn.is_kv_shared_layer
        )
        self._fused_collective_enabled = False
        if fused_allreduce_enabled() and self.input_layernorm.weight.is_cuda:
            from .collective import initialize

            self._fused_collective_enabled = initialize(
                self.input_layernorm.weight.device
            )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        hidden_states = _maybe_gemma4_hybrid_norm_quant(
            self.input_layernorm, residual, self.self_attn.qkv_proj
        )
        hidden_states = self.self_attn(
            positions=positions, hidden_states=hidden_states, **kwargs
        )
        hidden_states = self.post_attention_layernorm(hidden_states) + residual
        residual = hidden_states
        hidden_states = _maybe_gemma4_hybrid_norm_quant(
            self.pre_feedforward_layernorm, hidden_states, self.mlp.gate_up_proj
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states) + residual
        return hidden_states * self.layer_scalar, None


def _gemma4_full_chain_norm_supported(norm: RMSNorm, device) -> bool:
    return (
        type(norm) is RMSNorm
        and norm.has_weight
        and norm.pass_weight
        and norm.variance_size_override is None
        and norm.hidden_size == 5376
        and norm.variance_epsilon == 1e-6
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.shape == (5376,)
        and norm.weight.is_contiguous()
        and norm.weight.device == device
    )


def _gemma4_full_chain_linear_supported(linear: nn.Module) -> bool:
    if type(linear.quant_method) in (
        UnquantizedLinearMethod,
        SpecializedUnquantizedLinearMethod,
    ):
        return (
            linear.weight.dtype == torch.bfloat16
            and linear.weight.ndim == 2
            and linear.weight.shape[1] == 5376
            and linear.weight.is_contiguous()
        )
    return (
        get_input_quant_key(linear) == kFp8Dynamic128Sym
        and getattr(linear, "_flashinfer_fp8_input_ue8m0", False) is True
    )


def _gemma4_can_run_full_chain(
    model: "Gemma4Model",
    hidden_states: torch.Tensor,
    per_layer_inputs: torch.Tensor | None,
) -> bool:
    if (
        not model._full_chain_config_supported
        or model.fast_prefill_enabled
        or model.aux_hidden_state_layers
        or per_layer_inputs is not None
        or model.start_layer != 0
        or model.end_layer != 60
        or len(model.layers) != 60
        or hidden_states.ndim != 2
        or hidden_states.shape[-1] != 5376
        or hidden_states.shape[0] == 0
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.device.type != "cuda"
        or not hidden_states.is_contiguous()
        or not _gemma4_full_chain_norm_supported(model.norm, hidden_states.device)
    ):
        return False
    quant_key = get_input_quant_key(model.layers[0].self_attn.qkv_proj)
    for layer in model.layers:
        if (
            type(layer) is not SpecializedGemma4DecoderLayer
            or type(layer.self_attn) is not SpecializedGemma4Attention
            or type(layer.mlp) is not SpecializedGemma4MLP
            or not layer._fuse_norm_quant
            or layer.enable_moe_block
            or layer.self_attn.is_kv_shared_layer
            or layer.per_layer_input_gate is not None
            or layer.per_layer_projection is not None
            or layer.post_per_layer_input_norm is not None
            or not _gemma4_full_chain_linear_supported(layer.self_attn.qkv_proj)
            or not _gemma4_full_chain_linear_supported(layer.mlp.gate_up_proj)
            or get_input_quant_key(layer.self_attn.qkv_proj) != quant_key
            or get_input_quant_key(layer.mlp.gate_up_proj) != quant_key
            or layer.layer_scalar.dtype != torch.bfloat16
            or layer.layer_scalar.numel() != 1
            or not layer.layer_scalar.is_contiguous()
            or layer.layer_scalar.device != hidden_states.device
        ):
            return False
        for norm in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.pre_feedforward_layernorm,
            layer.post_feedforward_layernorm,
        ):
            if not _gemma4_full_chain_norm_supported(norm, hidden_states.device):
                return False
    return True


def _gemma4_full_chain_activation(
    data: torch.Tensor, scale: torch.Tensor
) -> QuantizedActivation:
    return QuantizedActivation(
        data=data,
        scale=scale,
        orig_dtype=torch.bfloat16,
        orig_shape=data.shape,
        quant_key=kFp8Dynamic128Sym,
    )


def _norm_projection(x, residual, post, pre, scalar, linear, mode, all_reduce=False):
    from . import pdl  # noqa: F401

    params = FP8BlockParams.from_layer(linear)
    return torch.ops.vllm.gemma4_norm_gemm(
        x,
        residual,
        post.weight,
        pre.weight,
        scalar,
        params.weight,
        params.block_scale,
        mode,
        True,
        all_reduce,
    )


def _norm_next_qkv(x, residual, layer, next_attention, positions, all_reduce=False):
    from vllm import ir

    from .norm import preserve_bf16_intermediates

    params = FP8BlockParams.from_layer(next_attention.self_attn.qkv_proj)
    return torch.ops.vllm.gemma4_norm_qkv_prep(
        x,
        residual,
        layer.post_feedforward_layernorm.weight,
        next_attention.input_layernorm.weight,
        layer.layer_scalar,
        params.weight,
        params.block_scale,
        next_attention.self_attn.q_norm.weight,
        next_attention.self_attn.k_norm.weight,
        next_attention.self_attn.rotary_emb.cos_sin_cache,
        positions,
        next_attention.self_attn.num_heads,
        next_attention.self_attn.num_kv_heads,
        next_attention.self_attn.head_dim,
        ir.ops.rms_norm.get_priority()[0] == "native" and preserve_bf16_intermediates(),
        next_attention.self_attn.attn.layer_name,
        all_reduce,
    )


def _gemma4_run_full_chain(
    model: "Gemma4Model",
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    **kwargs,
) -> torch.Tensor:
    if get_input_quant_key(model.layers[0].self_attn.qkv_proj) is None:
        return _gemma4_run_bf16_full_chain(model, positions, hidden_states, **kwargs)
    fuse_collective = _collective_enabled(model, positions)
    first = model.layers[0]
    activation = _maybe_gemma4_hybrid_norm_quant(
        first.input_layernorm, hidden_states, first.self_attn.qkv_proj
    )
    assert isinstance(activation, QuantizedActivation)
    carry = hidden_states
    projected_qkv = None
    prepared_q = None
    for index, layer in enumerate(model.layers):
        attention_out = layer.self_attn(
            positions=positions,
            hidden_states=activation,
            projected_qkv=projected_qkv,
            prepared_q=prepared_q,
            partial_output=fuse_collective,
            **kwargs,
        )
        if getattr(layer.mlp.gate_up_proj, "_gemma4_pdl", False):
            residual, gate_up = _norm_projection(
                attention_out,
                carry,
                layer.post_attention_layernorm,
                layer.pre_feedforward_layernorm,
                layer.layer_scalar,
                layer.mlp.gate_up_proj,
                0 if index == 0 else 1,
                fuse_collective,
            )
            feedforward_out = layer.mlp.forward_gate_up(gate_up, fuse_collective)
        else:
            residual, data, scale = torch.ops.vllm.gemma4_full_chain(
                attention_out,
                carry,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.layer_scalar,
                0 if index == 0 else 1,
                1e-6,
                True,
                True,
                fuse_collective,
            )
            feedforward_out = layer.mlp(
                _gemma4_full_chain_activation(data, scale), fuse_collective
            )
        if index + 1 == len(model.layers):
            _, normalized, _ = torch.ops.vllm.gemma4_full_chain(
                feedforward_out,
                residual,
                layer.post_feedforward_layernorm.weight,
                model.norm.weight,
                layer.layer_scalar,
                5,
                1e-6,
                True,
                True,
                fuse_collective,
            )
            return normalized
        next_layer = model.layers[index + 1]
        if getattr(next_layer.self_attn.qkv_proj, "_gemma4_pdl", False) and supported(
            next_layer.self_attn, positions
        ):
            if can_prepare_cached(next_layer.self_attn):
                carry, prepared_q = _norm_next_qkv(
                    feedforward_out,
                    residual,
                    layer,
                    next_layer,
                    positions,
                    fuse_collective,
                )
                projected_qkv = None
            else:
                carry, projected_qkv = _norm_projection(
                    feedforward_out,
                    residual,
                    layer.post_feedforward_layernorm,
                    next_layer.input_layernorm,
                    layer.layer_scalar,
                    next_layer.self_attn.qkv_proj,
                    2,
                    fuse_collective,
                )
                prepared_q = None
            activation = None
        else:
            carry, data, scale = torch.ops.vllm.gemma4_full_chain(
                feedforward_out,
                residual,
                layer.post_feedforward_layernorm.weight,
                next_layer.input_layernorm.weight,
                layer.layer_scalar,
                2,
                1e-6,
                True,
                True,
                fuse_collective,
            )
            projected_qkv = None
            prepared_q = None
            activation = _gemma4_full_chain_activation(data, scale)
    raise AssertionError("Full-chain eligibility requires 60 decoder layers")


def _gemma4_run_bf16_full_chain(model, positions, hidden_states, **kwargs):
    from . import bf16  # noqa: F401

    activation = model.layers[0].input_layernorm(hidden_states)
    fuse_collective = _collective_enabled(model, positions)
    carry = hidden_states
    prepared_q = None
    for index, layer in enumerate(model.layers):
        attention_out = layer.self_attn(
            positions=positions,
            hidden_states=activation,
            prepared_q=prepared_q,
            partial_output=fuse_collective,
            **kwargs,
        )
        if getattr(layer.mlp.gate_up_proj, "_gemma4_bf16_pdl", False):
            residual, gate_up = torch.ops.vllm.gemma4_bf16_norm_gemm(
                attention_out,
                carry,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.layer_scalar,
                layer.mlp.gate_up_proj.weight,
                0 if index == 0 else 1,
                True,
                1,
                fuse_collective,
            )
            feedforward_out = layer.mlp.forward_gate_up(gate_up, fuse_collective)
        else:
            residual, normalized, _ = torch.ops.vllm.gemma4_full_chain(
                attention_out,
                carry,
                layer.post_attention_layernorm.weight,
                layer.pre_feedforward_layernorm.weight,
                layer.layer_scalar,
                0 if index == 0 else 1,
                1e-6,
                True,
                False,
                fuse_collective,
            )
            feedforward_out = layer.mlp(normalized, fuse_collective)
        final = index + 1 == len(model.layers)
        next_layer = None if final else model.layers[index + 1]
        if (
            next_layer is not None
            and getattr(next_layer.self_attn.qkv_proj, "_gemma4_bf16_pdl", False)
            and supported(next_layer.self_attn, positions)
            and can_prepare_cached(next_layer.self_attn)
        ):
            carry, prepared_q = _norm_next_bf16_qkv(
                feedforward_out,
                residual,
                layer,
                next_layer,
                positions,
                fuse_collective,
            )
            activation = None
            continue
        next_norm = model.norm
        if next_layer is not None:
            next_norm = next_layer.input_layernorm
        carry, activation, _ = torch.ops.vllm.gemma4_full_chain(
            feedforward_out,
            residual,
            layer.post_feedforward_layernorm.weight,
            next_norm.weight,
            layer.layer_scalar,
            5 if final else 2,
            1e-6,
            True,
            False,
            fuse_collective,
        )
        prepared_q = None
    return activation


def _norm_next_bf16_qkv(x, residual, layer, next_layer, positions, all_reduce=False):
    from vllm import ir

    from .norm import preserve_bf16_intermediates

    attention = next_layer.self_attn
    return torch.ops.vllm.gemma4_bf16_norm_qkv_prep(
        x,
        residual,
        layer.post_feedforward_layernorm.weight,
        next_layer.input_layernorm.weight,
        layer.layer_scalar,
        attention.qkv_proj.weight,
        attention.q_norm.weight,
        attention.k_norm.weight,
        attention.rotary_emb.cos_sin_cache,
        positions,
        attention.num_heads,
        attention.num_kv_heads,
        attention.head_dim,
        ir.ops.rms_norm.get_priority()[0] == "native" and preserve_bf16_intermediates(),
        attention.attn.layer_name,
        all_reduce,
    )


def _collective_enabled(model, positions):
    return all(
        layer._fused_collective_enabled
        and layer.self_attn.o_proj.reduce_results
        and layer.mlp.down_proj.reduce_results
        and supported(layer.self_attn, positions)
        for layer in model.layers
    )
