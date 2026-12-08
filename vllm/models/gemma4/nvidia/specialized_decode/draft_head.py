# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense local argmax for the Gemma4 MTP drafter."""

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.triton_utils import tl, triton


@triton.jit
def local_pairs(
    Logits,
    Pairs,
    N: tl.constexpr,
    VALID: tl.constexpr,
    STRIDE: tl.constexpr,
    START: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    row, chunk = program // CHUNKS, program % CHUNKS
    index = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = index < VALID
    value = tl.load(
        Logits + row.to(tl.int64) * STRIDE + index, index < N, other=-float("inf")
    ).to(tl.float32)
    nan = (value != value) & valid
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    selected = valid & tl.where(has_nan, nan, value == maximum)
    token = tl.min(tl.where(selected, index + START, 16777215), 0)
    maximum = tl.where(has_nan, float("nan"), maximum)
    offset = (row.to(tl.int64) * CHUNKS + chunk) * 2
    tl.store(Pairs + offset, maximum)
    tl.store(Pairs + offset + 1, token.to(tl.float32))


@triton.jit
def reduce_pairs(
    Pairs, Output, COUNT: tl.constexpr, BLOCK: tl.constexpr, TOKEN_ONLY: tl.constexpr
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    value = tl.load(
        Pairs + (row.to(tl.int64) * COUNT + i) * 2, i < COUNT, other=-float("inf")
    )
    token = tl.load(
        Pairs + (row.to(tl.int64) * COUNT + i) * 2 + 1, i < COUNT, other=16777215
    ).to(tl.int32)
    valid = (i < COUNT) & (token < 16777215)
    nan = (value != value) & valid
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    selected = valid & tl.where(has_nan, nan, value == maximum)
    winner = tl.min(tl.where(selected, token, 16777215), 0)
    if TOKEN_ONLY:
        tl.store(Output + row, winner.to(tl.int64))
    else:
        tl.store(Output + row * 2, tl.where(has_nan, float("nan"), maximum))
        tl.store(Output + row * 2 + 1, winner.to(tl.float32))


def select_local(logits, valid, vocab_start, block, warps):
    assert logits.ndim == 2 and logits.stride(1) == 1
    assert logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
    batch, width = logits.shape
    assert 0 <= valid <= width and vocab_start >= 0
    assert vocab_start + valid < 16777215
    block = triton.next_power_of_2(width) if block == 0 else block
    assert block > 0 and block & (block - 1) == 0
    chunks = triton.cdiv(width, block)
    pairs = torch.empty((batch, chunks, 2), device=logits.device, dtype=torch.float32)
    local_pairs[(batch * chunks,)](
        logits,
        pairs,
        width,
        valid,
        logits.stride(0),
        vocab_start,
        chunks,
        block,
        num_warps=warps,
    )
    if chunks == 1:
        return pairs.view(batch, 2)
    output = torch.empty((batch, 2), device=logits.device, dtype=torch.float32)
    reduce_pairs[(batch,)](
        pairs, output, chunks, triton.next_power_of_2(chunks), False, num_warps=4
    )
    return output


def fused_processor_top_tokens(
    processor, head, hidden, block=0, warps=8, embedding_bias=None
):
    if processor.scale <= 0.0:
        raise ValueError("Local argmax requires a positive logit scale")
    logits = processor._apply_head(head, hidden, embedding_bias)
    if processor.soft_cap is not None:
        logits = torch.tanh(logits / processor.soft_cap) * processor.soft_cap
    if processor.scale != 1.0:
        logits = logits * processor.scale
    pair = select_local(
        logits,
        logits.shape[-1] - head.shard_indices.num_org_vocab_padding,
        head.shard_indices.org_vocab_start_index,
        block,
        warps,
    )
    gathered = (
        tensor_model_parallel_all_gather(pair, dim=-1) if head.tp_size > 1 else pair
    )
    assert gathered.is_contiguous()
    output = torch.empty(hidden.shape[0], device=hidden.device, dtype=torch.int64)
    reduce_pairs[(hidden.shape[0],)](
        gathered,
        output,
        head.tp_size,
        triton.next_power_of_2(head.tp_size),
        True,
        num_warps=4,
    )
    return output
