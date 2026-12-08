# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gather and publish compact Gemma4 first-draft inputs."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _gather(
    Hidden,
    Positions,
    Ids,
    Selected,
    ScratchHidden,
    ScratchPositions,
    ScratchIds,
    SamplingPositions,
    H: tl.constexpr,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // H
    cols = offsets % H
    selected = tl.load(Selected + rows, rows < B, other=0).to(tl.int64)
    values = tl.load(Hidden + selected * H + cols, rows < B, other=0)
    tl.store(ScratchHidden + offsets, values, rows < B)
    if tl.program_id(0) == 0:
        r = tl.arange(0, R)
        source = tl.load(Selected + r, r < B, other=0).to(tl.int64)
        positions = tl.load(Positions + source, r < B, other=0)
        ids = tl.load(Ids + source, r < B, other=0)
        tl.store(ScratchPositions + r, positions, r < B)
        tl.store(ScratchIds + r, ids, r < B)
        tl.store(SamplingPositions + r, positions + 1, r < B)


@triton.jit
def _scatter(
    Hidden,
    Positions,
    Ids,
    Mapping,
    QueryStarts,
    SeqLens,
    ScratchHidden,
    ScratchPositions,
    ScratchIds,
    H: tl.constexpr,
    B: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
    Q: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(ScratchHidden + offsets, offsets < B * H, other=0)
    tl.store(Hidden + offsets, values, offsets < B * H)
    if tl.program_id(0) == 0:
        r = tl.arange(0, R)
        positions = tl.load(ScratchPositions + r, r < B, other=0)
        ids = tl.load(ScratchIds + r, r < B, other=0)
        active = tl.load(Mapping + r, r < B, other=-1) >= 0
        tl.store(Positions + r, positions, r < B)
        tl.store(Ids + r, ids, r < B)
        tl.store(SeqLens + r, tl.where(active, positions + 1, 0), r < B)
        q = tl.arange(0, Q)
        tl.store(QueryStarts + q, q, q <= B)


class CompactPreparation:
    """Own graph-stable scratch; allocate before capture and retain with graphs."""

    def __init__(self, hidden, positions, ids, capacity):
        assert hidden.ndim == 2 and hidden.is_contiguous()
        assert 1 <= capacity <= hidden.shape[0]
        self.capacity = capacity
        self.hidden_size = hidden.shape[1]
        self.hidden = torch.empty(
            (capacity, self.hidden_size), device=hidden.device, dtype=hidden.dtype
        )
        self.positions = torch.empty(
            capacity, device=positions.device, dtype=positions.dtype
        )
        self.ids = torch.empty(capacity, device=ids.device, dtype=ids.dtype)
        self.sampling_positions = torch.empty_like(self.positions)

    def __call__(
        self,
        hidden,
        positions,
        ids,
        selected,
        mapping,
        query_starts,
        seq_lens,
        batch,
        block=1024,
        warps=4,
    ):
        assert 1 <= batch <= self.capacity
        assert hidden.is_contiguous() and hidden.shape[1] == self.hidden_size
        assert all(
            x.is_contiguous()
            for x in (positions, ids, selected, mapping, query_starts, seq_lens)
        )
        grid = (triton.cdiv(batch * self.hidden_size, block),)
        r = max(8, triton.next_power_of_2(batch))
        q = max(16, triton.next_power_of_2(batch + 1))
        _gather[grid](
            hidden,
            positions,
            ids,
            selected,
            self.hidden,
            self.positions,
            self.ids,
            self.sampling_positions,
            self.hidden_size,
            batch,
            block,
            r,
            num_warps=warps,
        )
        _scatter[grid](
            hidden,
            positions,
            ids,
            mapping,
            query_starts,
            seq_lens,
            self.hidden,
            self.positions,
            self.ids,
            self.hidden_size,
            batch,
            block,
            r,
            q,
            num_warps=warps,
        )
        return self.positions[:batch], self.sampling_positions[:batch]
