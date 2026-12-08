# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma4 MTP (Multi-Token Prediction) speculator for speculative decoding.

The Gemma4 assistant model runs all decoder layers per draft step
(producing one token), and all its attention layers share KV cache
with the target model via cross-model KV sharing.
"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace as replace_metadata
from typing import Any

import torch
import torch.nn as nn

from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.gemma4.compact_prepare import CompactPreparation
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

logger = init_logger(__name__)


def _has_block_fp8_weights(model) -> bool:
    if model is None or model.quantization != "compressed-tensors":
        return False
    quant = getattr(model.hf_config, "quantization_config", None)
    if not isinstance(quant, dict) or quant.get("format") != "float-quantized":
        return False
    groups = quant.get("config_groups", {})
    return bool(groups) and all(
        (weights := group.get("weights")) is not None
        and weights.get("num_bits") == 8
        and weights.get("type") == "float"
        and weights.get("block_structure") == [128, 128]
        for group in groups.values()
    )


def _copy_target_kv_scales(attn: nn.Module, target_attn: nn.Module) -> None:
    """Copy target KV scales while preserving their tensor representation.

    Default attention scales are scalar buffers, while some quantization
    methods replace them with length-one or per-head parameters. Preserve the
    draft layer's registration type so the shared KV cache is interpreted with
    the target's values and shapes without aliasing target parameters.
    """
    for scale_name in ("_k_scale", "_v_scale"):
        draft_scale = getattr(attn, scale_name)
        target_scale = getattr(target_attn, scale_name)
        scale = target_scale.detach().clone()
        if isinstance(draft_scale, nn.Parameter):
            scale = nn.Parameter(scale, requires_grad=False)
        setattr(attn, scale_name, scale)
    for scale_name in ("_k_scale_float", "_v_scale_float"):
        setattr(attn, scale_name, getattr(target_attn, scale_name))
    for scale_name in ("_k_scale_cpu", "_v_scale_cpu"):
        getattr(attn, scale_name).copy_(getattr(target_attn, scale_name))


class Gemma4Speculator(TargetDependentARSpeculator):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        super().__init__(vllm_config, device)
        extra = vllm_config.additional_config
        enabled = (
            extra.get("gemma4_fused_dense_head", False)
            if isinstance(extra, dict)
            else False
        )
        if not isinstance(enabled, bool):
            raise ValueError("gemma4_fused_dense_head must be a boolean")
        self._dense_head_geometries: dict[int, tuple[int, int]] = {}
        if enabled and self.num_speculative_steps == 4:
            from vllm.models.gemma4.nvidia.specialized_decode.config import (
                specialized_decode_enabled,
            )

            if specialized_decode_enabled(vllm_config):
                tp = vllm_config.parallel_config.tensor_parallel_size
                eight_rows = {2: (2048, 8), 4: (1024, 4), 8: (1024, 8)}.get(tp)
                if eight_rows is not None:
                    self._dense_head_geometries[8] = eight_rows
                if tp == 4 and all(
                    _has_block_fp8_weights(model)
                    for model in (
                        vllm_config.model_config,
                        self.speculative_config.draft_model_config,
                    )
                ):
                    self._dense_head_geometries[4] = (2048, 8)

    def sample_draft(
        self,
        hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits: torch.Tensor | None,
        spec_step_idx: int = 0,
        num_steps: int = 1,
    ) -> torch.Tensor:
        geometry = (
            self._dense_head_geometries.get(hidden_states.shape[0])
            if hidden_states.ndim == 2 and type(hidden_states.shape[0]) is int
            else None
        )
        if (
            geometry is not None
            and draft_logits is None
            and not self.use_local_argmax_reduction
            and self.acceptance_estimator is None
            and self.draft_watermarker is None
            and not self.speculative_config.use_heterogeneous_vocab
            and hidden_states.shape[1] == 1024
            and hidden_states.dtype is torch.bfloat16
        ):
            model = self.model
            head, processor = model.lm_head, model.logits_processor
            if (
                self.vocab_size == 262144
                and model.masked_embedding is None
                and model._suppress_idx is None
                and head.weight.dtype is torch.bfloat16
                and processor.scale > 0.0
            ):
                from vllm.models.gemma4.nvidia.specialized_decode.draft_head import (
                    fused_processor_top_tokens,
                )

                return fused_processor_top_tokens(
                    processor, head, hidden_states, *geometry
                )
        return super().sample_draft(
            hidden_states,
            sample_src_positions,
            idx_mapping,
            temperature,
            seeds,
            draft_step,
            draft_logits,
            spec_step_idx,
            num_steps,
        )

    def _full_prefill_capture_fn(self) -> Callable | None:
        additional = self.vllm_config.additional_config
        if (
            not current_platform.is_cuda()
            or not isinstance(additional, dict)
            or not (batches := additional.get("gemma4_compact_first_draft_batches"))
        ):
            return None
        if not isinstance(batches, (list, tuple)) or not all(
            type(batch) is int and batch in (32, 40) for batch in batches
        ):
            return None
        tp = self.vllm_config.parallel_config.tensor_parallel_size
        target = self.vllm_config.model_config
        draft = self.speculative_config.draft_model_config
        if tp not in (2, 4, 8) or target is None or draft is None:
            return None
        if target.dtype != torch.bfloat16 or draft.dtype != torch.bfloat16:
            return None
        supported_quantization = {None, "fp8", "compressed-tensors"}
        if (
            target.quantization not in supported_quantization
            or draft.quantization not in supported_quantization
            or (target.quantization is None) != (draft.quantization is None)
        ):
            return None
        if 40 in batches and (tp != 8 or target.quantization is None):
            return None
        self._compact_batches = frozenset(batches)
        return self._compact_full_prefill

    def _compact_global_attention_metadata(
        self, metadata: dict[str, Any] | None, num_reqs: int
    ) -> dict[str, Any] | None:
        additional = self.vllm_config.additional_config
        if not isinstance(additional, dict):
            return metadata
        splits = additional.get("gemma4_compact_global_splits")
        tp = self.vllm_config.parallel_config.tensor_parallel_size
        if (
            metadata is None
            or num_reqs != 32
            or self.max_model_len != 4096
            or not isinstance(splits, int)
            or (tp, splits) not in ((2, 2), (4, 4))
        ):
            return metadata
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        result = metadata.copy()
        updated = {}
        for groups in self.attn_groups:
            for group in groups:
                if getattr(group.kv_cache_spec, "head_size", None) != 512:
                    continue
                for name in group.layer_names:
                    original = metadata[name]
                    if (
                        not isinstance(original, FlashAttentionMetadata)
                        or original.max_query_len != 1
                        or not 1 <= original.max_seq_len <= self.max_model_len
                    ):
                        return metadata
                    key = id(original)
                    if key not in updated:
                        updated[key] = replace_metadata(original, max_num_splits=splits)
                    result[name] = updated[key]
        return result

    def _compact_full_prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
    ) -> None:
        if (
            num_reqs not in self._compact_batches
            or num_reqs > self.max_num_reqs
            or num_tokens != 5 * num_reqs
            or self.num_speculative_steps != 4
            or num_tokens_across_dp is not None
            or self.dp_size != 1
            or self.dcp_size != 1
            or self.pcp_manager is not None
            or mm_inputs is not None
            or skip_sample
            or attn_metadata is None
        ):
            return self._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )
        if not hasattr(self, "_compact_preparation"):
            assert not torch.cuda.is_current_stream_capturing()
            self._compact_preparation = CompactPreparation(
                self.hidden_states,
                self.input_buffers.positions,
                self.input_buffers.input_ids,
                min(self.max_num_reqs, max(self._compact_batches)),
            )
        positions, sampling_positions = self._compact_preparation(
            self.hidden_states,
            self.input_buffers.positions,
            self.input_buffers.input_ids,
            self.last_token_indices[:num_reqs],
            self.idx_mapping[:num_reqs],
            self.input_buffers.query_start_loc,
            self.input_buffers.seq_lens,
            num_reqs,
        )
        compact_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.FULL,
            num_tokens=num_reqs,
            num_reqs=num_reqs,
            uniform_token_count=1,
            max_query_len=1,
        )
        mapped = self.block_tables.compute_slot_mappings(
            self.idx_mapping[:num_reqs],
            self.input_buffers.query_start_loc[: num_reqs + 1],
            self.input_buffers.positions[:num_reqs],
            num_reqs,
        )
        compact_slots = build_slot_mappings_by_layer(mapped, self.kv_cache_config)
        upper_bound = torch.full(
            (num_reqs,), self.max_model_len, device="cpu", dtype=torch.int32
        )
        compact_metadata = self._build_uniform_attn_metadata(
            compact_desc, num_reqs, 1, upper_bound, step=0
        )
        compact_metadata = self._compact_global_attention_metadata(
            compact_metadata, num_reqs
        )
        logits_hidden, feedback_hidden = self._run_model(
            num_reqs,
            compact_metadata,
            compact_slots,
            num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.FULL,
        )
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            logits_hidden,
            sampling_positions,
            self.idx_mapping[:num_reqs],
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        self.hidden_states[:num_reqs].copy_(feedback_hidden)
        self.input_buffers.positions[:num_reqs].copy_(positions)
        self.sample_src_positions[:num_reqs].copy_(sampling_positions)

    @property
    def advance_draft_positions(self) -> bool:
        # Gemma4 MTP is Q-only and reads K/V from the target's existing cache.
        # No new KV slots are written, so positions and seq_lens stay fixed.
        return False

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_vllm_config = self._create_draft_vllm_config()
        additional = draft_vllm_config.additional_config
        if isinstance(additional, dict) and additional.get("gemma4_cached_draft_zero"):
            from vllm.models.gemma4.nvidia.specialized_decode.draft_zero import (
                enabled,
                reserve,
            )

            if enabled(draft_vllm_config):
                reserve(self.device)
        with set_model_tag("eagle_head"):
            draft_model = get_model(
                vllm_config=draft_vllm_config,
                model_config=self.speculative_config.draft_model_config,
                load_config=get_draft_load_config(draft_vllm_config),
            )
        self._setup_gemma4_kv_sharing(draft_model, target_attn_layer_names)
        self._share_embeddings(draft_model, target_model)
        return draft_model

    def _create_draft_vllm_config(self) -> VllmConfig:
        """Preserve the target's forced TRITON_ATTN backend for draft layers.

        Gemma4 forces TRITON_ATTN due to heterogeneous head dimensions
        (head_dim=256 sliding, global_head_dim=512 full). The base class
        resets attention_config.backend to None for draft models, causing
        sliding layers to fall back to FLASH_ATTN which cannot handle
        KV-shared cache. Override to carry the target's backend through.
        """
        draft_model_config = self.speculative_config.draft_model_config
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=draft_model_config,
        )
        target_backend = self.vllm_config.attention_config.backend
        if target_backend is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                attention_config=replace(
                    draft_vllm_config.attention_config,
                    backend=target_backend,
                ),
            )
        return draft_vllm_config

    def _setup_gemma4_kv_sharing(
        self,
        model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> None:
        """Wire draft layers to share KV and KV scales with the target model.

        Each draft decoder layer is mapped to the last non-KV-shared
        target layer of the same attention type (sliding or full).
        """
        draft_config = self.speculative_config.draft_model_config.hf_config
        draft_text_config = draft_config.get_text_config()
        target_config = self.vllm_config.model_config.hf_config
        target_text_config = target_config.get_text_config()
        target_layer_types = getattr(target_text_config, "layer_types", [])

        if not (hasattr(model, "model") and hasattr(model.model, "layers")):
            return

        target_num_kv_shared = getattr(target_text_config, "num_kv_shared_layers", 0)
        target_num_layers = getattr(
            target_text_config, "num_hidden_layers", len(target_layer_types)
        )
        num_non_shared = target_num_layers - target_num_kv_shared
        type_to_target_indices: dict[str, list[int]] = defaultdict(list)
        for idx, lt in enumerate(target_layer_types[:num_non_shared]):
            type_to_target_indices[lt].append(idx)

        target_prefix = "model.layers"
        for name in target_attn_layer_names:
            if ".layers." in name:
                target_prefix = name.split(".layers.")[0] + ".layers"
                break

        draft_layer_types = getattr(draft_text_config, "layer_types", [])
        for draft_idx, layer in enumerate(model.model.layers):
            if not hasattr(layer, "self_attn"):
                continue
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None:
                continue

            draft_layer_type = (
                draft_layer_types[draft_idx]
                if draft_idx < len(draft_layer_types)
                else "full_attention"
            )
            candidates = type_to_target_indices.get(draft_layer_type, [])
            if not candidates:
                logger.warning(
                    "No target layer of type '%s' for draft layer %d",
                    draft_layer_type,
                    draft_idx,
                )
                continue

            target_idx = candidates[-1]
            target_layer_name = f"{target_prefix}.{target_idx}.self_attn.attn"
            attn.kv_sharing_target_layer_name = target_layer_name

            # KV-cache sharing aliases the cache tensor during allocation, but
            # the quantization scales live on the Attention modules themselves.
            # The BF16 draft model has no quantization config, so its K/V scales
            # otherwise remain at the default 1.0 while it reads the target's
            # calibrated FP8 cache.
            target_attn = self.vllm_config.compilation_config.static_forward_context[
                target_layer_name
            ]
            _copy_target_kv_scales(attn, target_attn)

            logger.info(
                "Gemma4 MTP: draft layer %d (%s) -> %s",
                draft_idx,
                draft_layer_type,
                target_layer_name,
            )

    def _share_embeddings(
        self,
        draft_model: nn.Module,
        target_model: nn.Module,
    ) -> None:
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        if get_pp_group().world_size == 1:
            target_embed = getattr(target_language_model.model, "embed_tokens", None)
            if target_embed is not None:
                del draft_model.model.embed_tokens
                draft_model.model.embed_tokens = target_embed
