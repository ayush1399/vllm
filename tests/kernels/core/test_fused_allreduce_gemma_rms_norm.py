# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for GemmaRMSNorm and Gemma4 full-chain all-reduce fusion.

``fused_allreduce_gemma_rms_norm`` must match the unfused model path, i.e.
``GemmaRMSNorm(all_reduce(partial), residual)``, both on the flashinfer fast
path (TP>1 with flashinfer + NVSwitch) and on the eager fallback (TP==1, or when
flashinfer is unavailable / the GPU has no NVSwitch).
"""

import pytest
import torch
from torch.multiprocessing import spawn

from tests.utils import (
    ensure_current_vllm_config,
    init_test_distributed_environment,
    multi_gpu_marks,
)
from vllm.distributed import cleanup_dist_env_and_memory
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
    fused_allreduce_gemma_rms_norm,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_random_seed


@ensure_current_vllm_config()
def _worker_fused_ar_norm(
    local_rank,
    world_size,
    port,
    num_tokens,
    hidden_size,
    dtype,
    seed,
    eps,
):
    """Per-rank worker: compare the fused helper vs all_reduce + GemmaRMSNorm."""
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )

    # Norm weights are identical across ranks (replicated GemmaRMSNorm).
    set_random_seed(seed)
    norm = GemmaRMSNorm(hidden_size, eps=eps).cuda().to(dtype)
    with torch.no_grad():
        norm.weight.normal_(mean=0.0, std=0.1)

    # Residual is shared across ranks; the partial o_proj output differs per rank
    # (each rank holds a partial sum that all_reduce combines).
    torch.manual_seed(seed + 7)
    residual = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)
    torch.manual_seed(seed + 1000 + local_rank)
    partial = torch.randn(num_tokens, hidden_size, dtype=dtype, device=device)

    # Reference: the unfused model path.
    reduced = tensor_model_parallel_all_reduce(partial.clone())
    ref_out, ref_res = norm(reduced, residual.clone())

    # Fused helper (flashinfer fast path when available, else fallback).
    out, res = fused_allreduce_gemma_rms_norm(partial.clone(), residual.clone(), norm)
    torch.accelerator.synchronize()

    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(res, ref_res, atol=2e-2, rtol=2e-2)

    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_cuda(),
    reason="CUDA required",
)
# world_size=1 exercises the TP==1 identity branch on a single GPU; >1 exercises
# the all_reduce + GemmaRMSNorm equivalence (flashinfer kernel or fallback).
@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("num_tokens", [1, 128, 333])
@pytest.mark.parametrize("hidden_size", [2048, 4096])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("eps", [1e-6])
@pytest.mark.parametrize("seed", [42])
def test_fused_allreduce_gemma_rms_norm(
    world_size,
    num_tokens,
    hidden_size,
    dtype,
    eps,
    seed,
):
    num_gpus = current_platform.device_count()
    if num_gpus < world_size:
        pytest.skip(f"Need >= {world_size} GPUs, have {num_gpus}")
    port = str(get_open_port())
    spawn(
        _worker_fused_ar_norm,
        args=(
            world_size,
            port,
            num_tokens,
            hidden_size,
            dtype,
            seed,
            eps,
        ),
        nprocs=world_size,
        join=True,
    )


@ensure_current_vllm_config()
def _worker_gemma4_collective(local_rank, world_size, port):
    import vllm._custom_ops  # noqa: F401
    from vllm.models.gemma4.nvidia.specialized_decode import collective
    from vllm.models.gemma4.nvidia.specialized_decode.full_chain import full_chain

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    init_test_distributed_environment(
        world_size, 1, local_rank, port, local_rank=local_rank
    )
    assert collective.initialize(device)
    set_random_seed(714)
    post = RMSNorm(5376, 1e-6).to(device=device, dtype=torch.bfloat16)
    pre = RMSNorm(5376, 1e-6).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        post.weight.normal_(1.0, 0.1)
        pre.weight.normal_(1.0, 0.1)
    scalar = torch.full((1,), 0.875, device=device, dtype=torch.bfloat16)
    for rows in (1, 5, 40, 129):
        for mode in (0, 1, 2):
            for quantize in (False, True):
                x = torch.zeros(rows, 5376, device=device, dtype=torch.bfloat16)
                residual = torch.zeros_like(
                    x, dtype=torch.float32 if mode == 2 else x.dtype
                )
                args = (
                    x,
                    residual,
                    post.weight,
                    pre.weight,
                    scalar,
                    mode,
                    1e-6,
                    True,
                    quantize,
                )
                full_chain(*args, True)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    carry, normalized, scales = torch.ops.vllm.gemma4_full_chain(
                        *args, True
                    )
                torch.cuda.current_stream().wait_stream(stream)
                for iteration in range(3):
                    set_random_seed(714 + iteration + local_rank)
                    x.normal_()
                    set_random_seed(719 + iteration)
                    residual.normal_()
                    graph.replay()
                    expected_carry, expected, expected_scales = full_chain(
                        tensor_model_parallel_all_reduce(x.clone()), *args[1:]
                    )
                    actual = normalized.float()
                    expected = expected.float()
                    if quantize:
                        actual = (
                            actual.reshape(rows, 42, 128) * scales[:, :, None]
                        ).reshape(rows, 5376)
                        expected = (
                            expected.reshape(rows, 42, 128)
                            * expected_scales[:, :, None]
                        ).reshape(rows, 5376)
                    for value, reference in (
                        (carry, expected_carry),
                        (actual, expected),
                    ):
                        relative = (value.float() - reference.float()).abs().sum(-1)
                        relative /= reference.float().abs().sum(-1).clamp_min(1e-12)
                        assert torch.isfinite(value).all()
                        assert relative.max().item() <= 1e-3, (rows, mode, quantize)
                del graph
    torch.accelerator.synchronize()
    cleanup_dist_env_and_memory()


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="Gemma4 collective requires SM90",
)
@pytest.mark.parametrize(
    "world_size",
    [pytest.param(tp, marks=multi_gpu_marks(num_gpus=tp)) for tp in (2, 4, 8)],
)
def test_gemma4_full_chain_collective_graph_replay(world_size):
    """Fused reduction preserves carry and normalized values after input changes."""
    spawn(
        _worker_gemma4_collective,
        args=(world_size, str(get_open_port())),
        nprocs=world_size,
        join=True,
    )
