# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expose Gemma4's fallback all-reduce only in oversized compile ranges."""

import torch
from torch import fx

from vllm.compilation.passes.inductor_pass import get_pass_context
from vllm.distributed import get_tp_group


def collective_guard_ranges(config) -> tuple[int, tuple[int, ...]] | None:
    from .collective import _parse_wide_routes
    from .config import specialized_decode_enabled

    extra = config.additional_config
    if (
        not isinstance(extra, dict)
        or extra.get("gemma4_collective_range_guard") is not True
        or extra.get("gemma4_fused_allreduce") is not True
        or not specialized_decode_enabled(config)
    ):
        return None
    max_rows = _max_one_shot_rows(config.parallel_config.tensor_parallel_size)
    wide_rows = {rows for (rows, _, _), _ in _parse_wide_routes(extra)}
    return max_rows, tuple(sorted(rows for rows in wide_rows if rows > max_rows))


def _max_one_shot_rows(tp_size: int) -> int:
    from flashinfer.comm.trtllm_mnnvl_ar import MNNVL_ONE_SHOT_THRESHOLD

    return min(128, MNNVL_ONE_SHOT_THRESHOLD // (5376 * tp_size * 2))


def expose_oversize_collectives(graph: fx.Graph, protected_rows=()) -> None:
    tp = get_tp_group()
    max_rows = _max_one_shot_rows(tp.world_size)
    compile_range = get_pass_context().compile_range
    if compile_range.end <= max_rows:
        return
    if any(compile_range.start <= rows <= compile_range.end for rows in protected_rows):
        return

    reductions = {
        "vllm::gemma4_full_chain",
        "vllm::gemma4_norm_gemm",
        "vllm::gemma4_norm_qkv_prep",
        "vllm::gemma4_bf16_norm_gemm",
        "vllm::gemma4_bf16_norm_qkv_prep",
    }
    for node in graph.nodes:
        if node.op != "call_function" or not isinstance(
            node.target, torch._ops.OpOverload
        ):
            continue
        schema = node.target._schema
        if schema.name not in reductions:
            continue
        assert schema.arguments[-1].name == "all_reduce"
        args = list(node.args)
        kwargs = dict(node.kwargs)
        positional = len(args) == len(schema.arguments)
        enabled = args[-1] if positional else kwargs.get("all_reduce", False)
        if enabled is not True:
            continue
        assert compile_range.start > max_rows, (compile_range, max_rows)
        with graph.inserting_before(node):
            reduced = graph.call_function(
                torch.ops.vllm.all_reduce.default,
                (args[0], tp.unique_name),
            )
            reduced.meta["val"] = torch.empty_like(args[0].meta["val"])
        args[0] = reduced
        if positional:
            args[-1] = False
        else:
            kwargs["all_reduce"] = False
        node.args = tuple(args)
        node.kwargs = kwargs
