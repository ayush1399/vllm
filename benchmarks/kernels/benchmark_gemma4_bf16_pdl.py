# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time BF16 target producers/projections, including the QKV partial consumer."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

import vllm._custom_ops  # noqa: F401
from vllm.models.gemma4.nvidia.specialized_decode import bf16
from vllm.models.gemma4.nvidia.specialized_decode.full_chain import full_chain
from vllm.models.gemma4.nvidia.specialized_decode.pdl import PDL_OUTPUT_SIZES

QKV_HEADS = {
    2048: (4, 2, 256),
    3072: (4, 1, 512),
    4096: (8, 4, 256),
    5120: (8, 1, 512),
    8192: (16, 8, 256),
    10240: (16, 2, 512),
}


def benchmark_case(m, n, gate_split, profile_arm=None):
    x = torch.randn(m, 5376, device="cuda", dtype=torch.bfloat16)
    qkv = n in QKV_HEADS
    mode = 2 if qkv else 1
    residual = torch.randn_like(x, dtype=torch.float32 if qkv else x.dtype)
    post = torch.randn(5376, device="cuda", dtype=x.dtype)
    pre = torch.randn_like(post)
    scalar = torch.full((1,), 0.875, device=x.device, dtype=x.dtype)
    weight = torch.randn(n, 5376, device=x.device, dtype=x.dtype)
    split = (6 if qkv else gate_split) if m < 32 else 1
    if qkv:
        q_heads, kv_heads, head_dim = QKV_HEADS[n]
        qw = torch.randn(head_dim, device=x.device, dtype=x.dtype)
        kw = torch.randn_like(qw)
        rope = torch.randn(m + 1, head_dim, device=x.device, dtype=x.dtype)
        positions = torch.arange(m, device=x.device, dtype=torch.int64)
        slots = positions.clone()
        query = x.new_empty((m, q_heads * head_dim))
        key = x.new_zeros(((m + 15) // 16, 16, kv_heads, head_dim))
        value = torch.zeros_like(key)

    def finish(projected):
        if not qkv:
            return projected
        torch.ops._C.gemma4_attention_prep_cache_out(
            projected,
            qw,
            kw,
            rope,
            positions,
            slots,
            query,
            key,
            value,
            q_heads,
            kv_heads,
            head_dim,
            False,
        )
        return query

    def native():
        carry, activation, _ = full_chain(
            x, residual, post, pre, scalar, mode, 1e-6, True, False
        )
        return carry, finish(torch.nn.functional.linear(activation, weight))

    def candidate():
        carry, projected = bf16.norm_gemm(
            x, residual, post, pre, scalar, weight, mode, True, split
        )
        return carry, finish(projected)

    expected_carry, expected = native()
    expected = expected.clone()
    expected_cache = (key.clone(), value.clone()) if qkv else ()
    carry, actual = candidate()
    carry_error = (carry.float() - expected_carry.float()).abs().sum(
        -1
    ) / expected_carry.float().abs().sum(-1).clamp_min(1e-12)
    assert torch.isfinite(carry).all() and carry_error.max().item() <= 1e-3
    relative = (actual.float() - expected.float()).abs().sum(
        -1
    ) / expected.float().abs().sum(-1).clamp_min(1e-12)
    assert torch.isfinite(actual).all() and relative.max().item() <= 1e-3
    if qkv:
        for actual_cache, reference in zip((key, value), expected_cache):
            error = (
                actual_cache.float() - reference.float()
            ).abs().sum() / reference.float().abs().sum().clamp_min(1e-12)
            assert error.item() <= 1e-3
    if profile_arm is not None:
        fn = native if profile_arm == "native" else candidate
        for _ in range(20):
            fn()
        torch.accelerator.synchronize()
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push("gemma4_bf16_" + profile_arm)
        fn()
        torch.accelerator.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        return {
            "m": m,
            "n": n,
            "k": 5376,
            "split_k": split,
            "profile_arm": profile_arm,
            "relative_l1_max": relative.max().item(),
            "carry_relative_l1_max": carry_error.max().item(),
        }
    samples = {"native": [], "candidate": []}
    for order in [("native", "candidate"), ("candidate", "native")]:
        for arm in order:
            fn = native if arm == "native" else candidate
            samples[arm].extend(
                float(t) * 1000
                for t in bench_gpu_time_with_cupti(
                    fn,
                    dry_run_iters=10,
                    repeat_iters=50,
                    use_cuda_graph=True,
                    cold_l2_cache=True,
                )
            )
    times = {arm: statistics.median(values) for arm, values in samples.items()}
    case = {
        "m": m,
        "n": n,
        "k": 5376,
        "qkv": qkv,
        "split_k": split,
        "relative_l1_max": relative.max().item(),
        "carry_relative_l1_max": carry_error.max().item(),
        "native_us": times["native"],
        "candidate_us": times["candidate"],
        "speedup": times["native"] / times["candidate"],
        "candidate_weight_gbps": weight.numel()
        * weight.element_size()
        / (times["candidate"] * 1000),
        "samples_us": samples,
    }
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--widths", type=int, nargs="+", default=list(PDL_OUTPUT_SIZES))
    parser.add_argument("--gate-split", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--profile-arm",
        choices=("native", "candidate"),
        help="Profile one prewarmed boundary with CUDA Profiler API; skip timing",
    )
    args = parser.parse_args()
    if args.profile_arm and (len(args.rows) != 1 or len(args.widths) != 1):
        parser.error("--profile-arm requires exactly one row count and width")
    if any(m <= 0 for m in args.rows) or any(
        n not in PDL_OUTPUT_SIZES for n in args.widths
    ):
        parser.error("Use positive rows and TP2/4/8 projection widths")
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "kernel_sha256": {
            name: hashlib.sha256(
                Path(bf16.__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in ("bf16.py", "bf16_driver.cu", "bf16_mma.cuh", "pdl_gemm.cuh")
        },
        "boundary": (
            "Compact BF16 producer and local projection; QKV includes "
            "norm/RoPE/cache insertion; TP collectives excluded"
        ),
        "timing": (
            "Profiler capture only; no latency measurement"
            if args.profile_arm
            else "CUPTI, CUDA graph, cold L2, alternating arm order, two rounds"
        ),
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(714)
    for n in args.widths:
        for m in args.rows:
            case = benchmark_case(m, n, args.gate_split, args.profile_arm)
            result["cases"].append(case)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print({k: v for k, v in case.items() if k != "samples_us"}, flush=True)


if __name__ == "__main__":
    main()
