# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare MNNVL all-reduce plus Gemma4 production with the fused epilogue.

Launch with torchrun on 2/4/8 SM90 GPUs. The default 32 calls per captured
graph amortize rank launch skew; cold L2 is applied once per graph batch.
Use --replay-batch 1 for the per-call cold-L2 control. Add --projection gate-up
or qkv to include the dependent PDL GEMM; otherwise timing excludes GEMMs.
Use --timing events for a control with a captured device barrier excluded
from the measured interval. Events are amortized across --replay-batch calls.
"""

import argparse
import hashlib
import json
import os
import statistics
from pathlib import Path

import torch
import torch.distributed as dist
from flashinfer.comm import AllReduceFusionPattern, allreduce_fusion
from flashinfer.testing import bench_gpu_time_with_cupti

import vllm._custom_ops  # noqa: F401
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import cleanup_dist_env_and_memory, get_tp_group
from vllm.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.models.gemma4.nvidia.specialized_decode import bf16, collective, pdl
from vllm.models.gemma4.nvidia.specialized_decode import linear as _linear  # noqa: F401
from vllm.models.gemma4.nvidia.specialized_decode.full_chain import full_chain


def relative_error(actual, expected):
    return (
        (
            (actual.float() - expected.float()).abs().sum(-1)
            / expected.float().abs().sum(-1).clamp_min(1e-12)
        )
        .max()
        .item()
    )


def bench_synchronized_graph(fn, workspace, args, device):
    barrier_input = torch.zeros(1, 5376, device=device, dtype=torch.bfloat16)
    barrier_output = torch.empty_like(barrier_input)
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=stream):
        allreduce_fusion(
            barrier_input,
            workspace,
            AllReduceFusionPattern.kAllReduce,
            output=barrier_output,
            launch_with_pdl=False,
            fp32_acc=True,
        )
        start.record()
        fn()
        end.record()
    torch.cuda.current_stream().wait_stream(stream)
    flush = torch.empty(
        2 * torch.cuda.get_device_properties(device).L2_cache_size,
        device=device,
        dtype=torch.uint8,
    )
    times = []
    for iteration in range(10 + args.samples):
        flush.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        if iteration >= 10:
            times.append(start.elapsed_time(end) * 1000 / args.replay_batch)
    return times


def run_case(rows, mode, quantize, workspace, args):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    rank, world = dist.get_rank(), dist.get_world_size()
    group = get_tp_group().cpu_group
    torch.manual_seed(714)
    post = (1 + 0.1 * torch.randn(5376, device=device)).bfloat16()
    pre = (1 + 0.1 * torch.randn(5376, device=device)).bfloat16()
    scalar = torch.full((1,), 0.875, device=device, dtype=post.dtype)
    x = torch.zeros(rows, 5376, device=device, dtype=post.dtype)
    residual = torch.zeros_like(x, dtype=torch.float32 if mode == 2 else x.dtype)
    reduced = torch.empty_like(x)
    projection = args.projection != "none"
    bf16_staged = (args.projection == "gate-up" and world == 2 and rows < 32) or (
        args.projection == "qkv" and world == 8 and rows <= 8
    )
    if projection:
        width = (43008 if args.projection == "gate-up" else 16384) // world
        dtype = torch.float8_e4m3fn if quantize else torch.bfloat16
        weight_bytes = width * 5376 * (1 if quantize else 2)
        l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
        pool_size = 2 * l2_bytes // weight_bytes + 1
        weights = [
            (0.125 * torch.randn(width, 5376, device=device)).to(dtype)
            for _ in range(pool_size)
        ]
        weight_scale = torch.full((width // 128, 42), 0.5, device=device)
        split_k = 6 if args.projection == "qkv" and rows <= 8 else 1
        if quantize or bf16_staged:
            assert (pdl if quantize else bf16).initialize(device)

    def project(value, all_reduce, index):
        weight = weights[index % len(weights)]
        if quantize:
            return pdl._norm_gemm(
                value,
                residual,
                post,
                pre,
                scalar,
                weight,
                weight_scale,
                mode,
                True,
                split_k,
                all_reduce,
            )
        if not bf16_staged:
            carry, activation, _ = full_chain(
                value, residual, post, pre, scalar, mode, 1e-6, True, False, all_reduce
            )
            return carry, torch.nn.functional.linear(activation, weight)
        return bf16.norm_gemm(
            value,
            residual,
            post,
            pre,
            scalar,
            weight,
            mode,
            True,
            split_k,
            all_reduce,
        )

    def native(index=0):
        allreduce_fusion(
            x,
            workspace,
            AllReduceFusionPattern.kAllReduce,
            output=reduced,
            launch_with_pdl=True,
            fp32_acc=True,
        )
        if projection:
            return project(reduced, False, index)
        return full_chain(
            reduced, residual, post, pre, scalar, mode, 1e-6, True, quantize
        )

    def candidate(index=0):
        if projection:
            return project(x, True, index)
        return torch.ops.vllm.gemma4_full_chain(
            x, residual, post, pre, scalar, mode, 1e-6, True, quantize, True
        )

    def unpack(result):
        if projection:
            carry, value = result
            if value.ndim == 3:
                value = value.sum(0)
            return carry, value, None
        return result

    candidate()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        candidate_result = candidate()
    torch.cuda.current_stream().wait_stream(stream)
    error = 0.0
    for iteration in range(4):
        torch.manual_seed(714 + rank + iteration)
        x.normal_()
        torch.manual_seed(719 + iteration)
        residual.normal_()
        graph.replay()
        carry, value, scales = unpack(candidate_result)
        reference_carry, reference, reference_scales = unpack(native())
        actual = value.float()
        reference = reference.float()
        if quantize and not projection:
            actual = (actual.reshape(rows, 42, 128) * scales[:, :, None]).reshape(
                rows, 5376
            )
            reference = (
                reference.reshape(rows, 42, 128) * reference_scales[:, :, None]
            ).reshape(rows, 5376)
        assert torch.isfinite(actual).all() and torch.isfinite(carry).all()
        error = max(
            error,
            relative_error(carry, reference_carry),
            relative_error(actual, reference),
        )
        assert error <= 1e-3
    del graph
    errors = [None] * world
    dist.all_gather_object(errors, error, group=group)
    samples = {"native": [], "candidate": []}
    for names in (("native", "candidate"), ("candidate", "native")):
        for name in names:
            dist.barrier(group=group)
            fn = native if name == "native" else candidate

            def batch(fn=fn):
                for index in range(args.replay_batch):
                    fn(index)

            if args.timing == "events":
                samples[name].extend(
                    bench_synchronized_graph(batch, workspace, args, device)
                )
            else:
                samples[name].extend(
                    float(t) * 1000 / args.replay_batch
                    for t in bench_gpu_time_with_cupti(
                        batch,
                        dry_run_iters=10,
                        repeat_iters=args.samples,
                        use_cuda_graph=True,
                        cold_l2_cache=True,
                        aggregate_op=lambda values: values[rank],
                    )
                )
    rank_samples = [None] * world
    dist.all_gather_object(rank_samples, samples, group=group)
    times = {
        name: statistics.median(
            max(values[name][i] for values in rank_samples)
            for i in range(2 * args.samples)
        )
        for name in samples
    }
    return {
        "rows": rows,
        "mode": mode,
        "quantize": quantize,
        "projection": args.projection,
        "projection_backend": (
            ("pdl" if rows < 32 else "hybrid")
            if quantize
            else ("pdl" if bf16_staged else "torch_linear")
        )
        if projection
        else None,
        "weight_pool_bytes": pool_size * weight_bytes if projection else 0,
        "max_relative_l1": max(errors),
        "median_max_rank_us": times,
        "speedup": times["native"] / times["candidate"],
        "rank_samples_us": rank_samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[5, 40])
    parser.add_argument(
        "--projection", choices=["none", "gate-up", "qkv"], default="none"
    )
    parser.add_argument(
        "--modes", type=int, choices=[0, 1, 2], nargs="+", default=[0, 1, 2]
    )
    parser.add_argument(
        "--formats", choices=["bf16", "fp8"], nargs="+", default=["bf16", "fp8"]
    )
    parser.add_argument("--timing", choices=["cupti", "events"], default="cupti")
    parser.add_argument("--replay-batch", type=int, default=32)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        any(not 0 < m <= 128 for m in args.rows)
        or args.replay_batch < 1
        or args.samples < 1
    ):
        parser.error("Use rows 1..128 and positive replay/sample counts")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if world not in (2, 4, 8):
        parser.error("Launch torchrun with 2, 4 or 8 ranks")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.accelerator.set_device_index(device.index)
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=world))
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=world,
            rank=rank,
            local_rank=device.index,
            distributed_init_method="env://",
            backend="gloo",
        )
        initialize_model_parallel(tensor_model_parallel_size=world, backend="gloo")
        assert collective.initialize(device)
        group = get_tp_group().cpu_group
        workspace = collective._workspace(device, group)
        source = Path(collective.__file__)
        result = {
            "tp_size": world,
            "gpu": torch.cuda.get_device_name(device),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "seed": 714,
            "replay_batch": args.replay_batch,
            "timing": args.timing,
            "start_barrier": "Captured device barrier, excluded"
            if args.timing == "events"
            else "Host barrier; launch skew amortized over replay batch",
            "cache_policy": (
                "Cold L2 once per captured graph batch; projection weights rotate "
                "over a pool larger than twice L2"
            ),
            "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "boundary": (
                "All-reduce, postnorm, residual/scalar, prenorm, BF16/FP8 output"
                + (
                    " and dependent PDL " + args.projection
                    if args.projection != "none"
                    else ""
                )
            ),
            "reference": (
                "FlashInfer MNNVL AUTO strategy plus current full-chain producer"
            ),
            "source_sha256": {
                name: hashlib.sha256(source.with_name(name).read_bytes()).hexdigest()
                for name in (
                    "collective.py",
                    "collective_driver.cu",
                    "full_chain.py",
                    "full_chain.cuh",
                    "pdl.py",
                    "pdl_driver.cu",
                    "pdl_gemm.cuh",
                    "bf16.py",
                    "bf16_driver.cu",
                )
            },
            "cases": [],
        }
        if rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
        for rows in args.rows:
            for mode in args.modes:
                for quantize in [fmt == "fp8" for fmt in args.formats]:
                    case = run_case(rows, mode, quantize, workspace, args)
                    result["cases"].append(case)
                    if rank == 0:
                        args.output.write_text(json.dumps(result, indent=2) + "\n")
                        print(
                            {k: v for k, v in case.items() if k != "rank_samples_us"},
                            flush=True,
                        )
        torch.accelerator.synchronize()
        dist.barrier(group=group)
        workspace.destroy()
        collective._workspace.cache_clear()
        collective._initialize.cache_clear()
        cleanup_dist_env_and_memory()


if __name__ == "__main__":
    main()
