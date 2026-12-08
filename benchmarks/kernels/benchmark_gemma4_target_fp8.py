# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare tiny target GEMVs/GEMMs with the existing prequantized FP8 hybrid.

The hybrid uses production group128 scale layouts with activation quantization
outside timing. W8A16 variants read the original BF16 activations and use a
BF16-input/dequantized-weight reference. Timing excludes producers, collectives
and attention preparation; local wins still need a complete PDL comparison.
"""

import argparse
import ctypes
import functools
import hashlib
import json
import statistics
from pathlib import Path

import torch
from flashinfer.gemm.gemm_base import get_fp8_blockscale_gemm_runner_sm90
from flashinfer.testing import bench_gpu_time_with_cupti

import vllm._custom_ops  # noqa: F401
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
)
from vllm.models.gemma4.nvidia.specialized_decode import linear  # noqa: F401
from vllm.models.gemma4.nvidia.specialized_decode.mtp_kernels import _fp8_gemm_reduce
from vllm.models.gemma4.nvidia.specialized_decode.pdl import _load_library, _sms
from vllm.triton_utils import tl, triton


@triton.jit
def _gemv(
    X,
    A,
    W,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    ki = tl.arange(0, BK)
    x = tl.load(X + row * K + ki, ki < K, 0.0).to(tl.float32)
    w = tl.load(
        W + ni[:, None] * K + ki[None, :], (ni[:, None] < N) & (ki[None, :] < K), 0.0
    ).to(tl.float32)
    dots = tl.sum(tl.reshape(w * x[None, :], (BN, BK // 128, 128)), 2)
    groups = tl.arange(0, BK // 128)
    a = tl.load(A + row * AS0 + groups * AS1, groups < K // 128, 0)
    s = tl.load(
        S + (ni[:, None] // 128) * SS0 + groups[None, :] * SS1,
        (ni[:, None] < N) & (groups[None, :] < K // 128),
        0,
    )
    coefficient = a[None, :] * s
    accum = tl.full((BN,), 0.0, tl.float32)
    for group in tl.static_range(K // 128):
        index = tl.full((BN, 1), group, tl.int32)
        dot = tl.reshape(tl.gather(dots, index, 1), (BN,))
        scale = tl.reshape(tl.gather(coefficient, index, 1), (BN,))
        accum = tl.fma(dot, scale, accum)
    tl.store(Y + row * N + ni, accum, ni < N)


@triton.jit
def _gemv_shared(
    X,
    A,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    mi = tl.arange(0, BM)
    ni = tl.program_id(0) * BN + tl.arange(0, BN)
    ki = tl.arange(0, 128)
    accum = tl.full((BM, BN), 0.0, tl.float32)
    for group in tl.range(K // 128, num_stages=2):
        values = tl.load(
            X + mi[:, None] * K + group * 128 + ki[None, :],
            mi[:, None] < M,
            0.0,
        ).to(tl.float32)
        weight = tl.load(
            W + ni[:, None] * K + group * 128 + ki[None, :],
            ni[:, None] < N,
            0.0,
        ).to(tl.float32)
        dot = tl.sum(values[:, None, :] * weight[None, :, :], 2)
        activation_scale = tl.load(A + mi * AS0 + group * AS1, mi < M, 0.0)
        weight_scale = tl.load(
            S + (ni // 128) * SS0 + group * SS1,
            ni < N,
            0.0,
        )
        accum = tl.fma(dot, activation_scale[:, None] * weight_scale[None, :], accum)
    tl.store(
        Y + mi[:, None] * N + ni[None, :], accum, (mi[:, None] < M) & (ni[None, :] < N)
    )


@triton.jit
def _gemv_shared_registers(
    X,
    A,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    BN: tl.constexpr,
):
    ni = tl.program_id(0) * BN + tl.arange(0, BN)
    ki = tl.arange(0, 128)
    accumulators = ()
    for row in tl.static_range(M):
        accumulators += (tl.full((BN,), 0.0, tl.float32),)
    for group in range(K // 128):
        weight = tl.load(
            W + ni[:, None] * K + group * 128 + ki[None, :],
            ni[:, None] < N,
            0.0,
        ).to(tl.float32)
        weight_scale = tl.load(S + (ni // 128) * SS0 + group * SS1, ni < N, 0.0)
        updated = ()
        for row in tl.static_range(M):
            values = tl.load(X + row * K + group * 128 + ki).to(tl.float32)
            activation_scale = tl.load(A + row * AS0 + group * AS1)
            dot = tl.sum(weight * values[None, :], 1)
            updated += (
                tl.fma(dot, activation_scale * weight_scale, accumulators[row]),
            )
        accumulators = updated
    for row in tl.static_range(M):
        tl.store(Y + row * N + ni, accumulators[row], ni < N)


@triton.jit
def _gemm(
    X,
    A,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AS0: tl.constexpr,
    AS1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SPLIT: tl.constexpr,
    W8A16: tl.constexpr = False,
    BN: tl.constexpr = 64,
):
    mi = tl.program_id(0) * 16 + tl.arange(0, 16)
    ni = tl.program_id(1) * BN + tl.arange(0, BN)
    split = tl.program_id(2)
    accum = tl.full((16, BN), 0.0, tl.float32)
    for iteration in range(triton.cdiv(K // 128, SPLIT)):
        group = split * triton.cdiv(K // 128, SPLIT) + iteration
        ki = group * 128 + tl.arange(0, 128)
        x = tl.load(
            X + mi[:, None] * K + ki[None, :],
            (mi[:, None] < M) & (ki[None, :] < K),
            0.0,
        )
        w = tl.load(
            W + ni[None, :] * K + ki[:, None],
            (ni[None, :] < N) & (ki[:, None] < K),
            0.0,
        )
        s = tl.load(
            S + (ni // 128) * SS0 + group * SS1, (ni < N) & (group < K // 128), 0
        )
        if W8A16:
            dequantized = (w.to(tl.float32) * s[None, :]).to(tl.bfloat16)
            accum = tl.dot(x, dequantized, accum)
        else:
            a = tl.load(A + mi * AS0 + group * AS1, (mi < M) & (group < K // 128), 0)
            dot = tl.dot(x, w, out_dtype=tl.float32, max_num_imprecise_acc=0)
            accum = tl.fma(a[:, None] * s[None, :], dot, accum)
    tl.store(
        Y + (split * M + mi[:, None]) * N + ni[None, :],
        accum,
        (mi[:, None] < M) & (ni[None, :] < N),
    )


@functools.cache
def staged_library():
    lib = _load_library(str(Path(__file__).with_suffix(".cu")), "gemma4_target_fp8")
    pointer, integer = ctypes.c_void_p, ctypes.c_int
    lib.initialize_target.argtypes = []
    lib.initialize_target.restype = integer
    lib.launch_target.argtypes = [pointer] * 5 + [integer] * 5 + [pointer]
    lib.launch_target.restype = integer
    lib.initialize_target_stages.argtypes = [integer]
    lib.initialize_target_stages.restype = integer
    lib.launch_target_stages.argtypes = [pointer] * 5 + [integer] * 6 + [pointer]
    lib.launch_target_stages.restype = integer
    rc = lib.initialize_target()
    if rc:
        raise RuntimeError(f"Target FP8 initialization failed ({rc})")
    return lib


@functools.cache
def staged_config(stages):
    lib = staged_library()
    if stages:
        rc = lib.initialize_target_stages(stages)
        if rc:
            raise RuntimeError(f"Target FP8 stage initialization failed ({rc})")
    return lib


@triton.jit
def _w8a16_swap(
    X,
    W,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    SPLIT: tl.constexpr,
    BK: tl.constexpr,
):
    mi = tl.program_id(0) * 8 + tl.arange(0, 8)
    ni = tl.program_id(1) * 64 + tl.arange(0, 64)
    split = tl.program_id(2)
    accum = tl.full((64, 8), 0.0, tl.float32)
    for iteration in range(triton.cdiv(triton.cdiv(K, BK), SPLIT)):
        block = split * triton.cdiv(triton.cdiv(K, BK), SPLIT) + iteration
        ki = block * BK + tl.arange(0, BK)
        weight = tl.load(
            W + ni[:, None] * K + ki[None, :],
            (ni[:, None] < N) & (ki[None, :] < K),
            0.0,
        )
        scale = tl.load(
            S + (ni[:, None] // 128) * SS0 + (ki[None, :] // 128) * SS1,
            (ni[:, None] < N) & (ki[None, :] < K),
            0.0,
        )
        weight = (weight.to(tl.float32) * scale).to(tl.bfloat16)
        values = tl.load(
            X + mi[None, :] * K + ki[:, None],
            (mi[None, :] < M) & (ki[:, None] < K),
            0.0,
        )
        accum = tl.dot(weight, values, accum)
    tl.store(
        Y + (split * M + mi[None, :]) * N + ni[:, None],
        accum,
        (mi[None, :] < M) & (ni[:, None] < N),
    )


def project(x, a, w, s, strategy, raw=None, sms=0):
    m, k = x.shape
    n = w.shape[0]
    if strategy == "hybrid" or (strategy.startswith(("staged", "shared")) and m > 8):
        return torch.ops.vllm.flashinfer_deepgemm_blockscale_gemm_fp8_input(x, a, w, s)
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    if strategy.startswith("staged"):
        stages = int(strategy.removeprefix("staged") or "0")
        lib = staged_config(stages)
        launch = lib.launch_target_stages if stages else lib.launch_target
        args = (
            x.data_ptr(),
            a.data_ptr(),
            w.data_ptr(),
            s.data_ptr(),
            out.data_ptr(),
            m,
            n,
            k,
            a.stride(1),
            sms or _sms(x.device),
        )
        if stages:
            args += (stages,)
        rc = launch(*args, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"Target FP8 projection failed ({rc})")
    elif strategy.startswith("sharedreg"):
        bn, warps = map(int, strategy.removeprefix("sharedreg").split("w"))
        _gemv_shared_registers[(triton.cdiv(n, bn),)](
            x,
            a,
            w,
            s,
            out,
            m,
            n,
            k,
            *a.stride(),
            *s.stride(),
            bn,
            num_warps=warps,
        )
    elif strategy.startswith("tiled"):
        bn, warps = map(int, strategy.removeprefix("tiled").split("w"))
        _gemm[(triton.cdiv(m, 16), triton.cdiv(n, bn), 1)](
            x,
            a,
            w,
            s,
            out,
            m,
            n,
            k,
            *a.stride(),
            *s.stride(),
            1,
            False,
            BN=bn,
            num_warps=warps,
            num_stages=2,
        )
    elif strategy.startswith("shared"):
        bn, warps = map(int, strategy.removeprefix("shared").split("w"))
        _gemv_shared[(triton.cdiv(n, bn),)](
            x,
            a,
            w,
            s,
            out,
            m,
            n,
            k,
            *a.stride(),
            *s.stride(),
            triton.next_power_of_2(m),
            bn,
            num_warps=warps,
        )
    elif strategy in ("gemv", "gemv_fma"):
        bn = min(4, max(1, 8192 // triton.next_power_of_2(k)))
        _gemv[(m, triton.cdiv(n, bn))](
            x,
            a,
            w,
            s,
            out,
            n,
            k,
            *a.stride(),
            *s.stride(),
            bn,
            triton.next_power_of_2(k),
            num_warps=8,
            enable_fp_fusion=strategy == "gemv_fma",
        )
    else:
        split = int(strategy[-1])
        partial = (
            out
            if split == 1
            else torch.empty((split, m, n), device=x.device, dtype=torch.float32)
        )
        if strategy.startswith("w8a16swap"):
            bk = int(strategy.split("_")[0].removeprefix("w8a16swap"))
            _w8a16_swap[(triton.cdiv(m, 8), triton.cdiv(n, 64), split)](
                raw,
                w,
                s,
                partial,
                m,
                n,
                k,
                *s.stride(),
                split,
                bk,
                num_warps=8 if bk >= 512 else 4,
                num_stages=1,
            )
        else:
            _gemm[(triton.cdiv(m, 16), triton.cdiv(n, 64), split)](
                raw if strategy.startswith("w8a16") else x,
                a,
                w,
                s,
                partial,
                m,
                n,
                k,
                *a.stride(),
                *s.stride(),
                split,
                strategy.startswith("w8a16"),
                num_warps=4,
                enable_fp_fusion=strategy == "gemv_fma",
            )
        if split > 1:
            _fp8_gemm_reduce[(triton.cdiv(m * n, 256),)](partial, out, m * n, split)
    return out


def benchmark(m, n, k, strategies, sms=0, profile_only=False):
    torch.manual_seed(714)
    raw = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x = torch.empty_like(raw, dtype=torch.float8_e4m3fn)
    storage = torch.empty(
        k // 128, triton.cdiv(m, 4) * 4, device="cuda", dtype=torch.float32
    )
    get_fp8_blockscale_gemm_runner_sm90().fp8_quantize_1x128(raw, x, storage, m >= 32)
    a = storage[:, :m].t()
    w = torch.randn(n, k, device="cuda").to(x.dtype)
    s = torch.rand(n // 128, k // 128, device="cuda") / k**0.5
    w, s = deepgemm_post_process_fp8_weight_block(w, s, (128, 128), use_e8m0=True)
    native = lambda: torch.ops.vllm.flashinfer_deepgemm_blockscale_gemm_fp8_input(
        x, a, w, s
    )
    expected = native()
    reference = None
    if any(strategy.startswith("w8a16") for strategy in strategies):
        dequantized = (
            (w.float().reshape(n // 128, 128, k // 128, 128) * s[:, None, :, None])
            .reshape(n, k)
            .bfloat16()
        )
        reference = torch.nn.functional.linear(raw, dequantized)
    result = {
        "m": m,
        "n": n,
        "k": k,
        "persistent_ctas": sms or _sms(x.device),
        "variants": {},
    }
    functions = {"hybrid": native}
    for strategy in strategies:
        actual = project(x, a, w, s, strategy, raw, sms)
        error = (actual.float() - expected.float()).abs().sum(-1)
        error /= expected.float().abs().sum(-1).clamp_min(1e-12)
        assert torch.isfinite(actual).all()
        if strategy.startswith("w8a16"):
            reference_error = (actual.float() - reference.float()).abs().sum(-1)
            reference_error /= reference.float().abs().sum(-1).clamp_min(1e-12)
            assert reference_error.max().item() <= 1e-3
        else:
            assert error.max().item() <= 1e-3
        result["variants"][strategy] = {
            "relative_l1_max": error.max().item(),
            "fallback_to_hybrid": strategy.startswith(("staged", "shared")) and m > 8,
        }
        if reference is not None:
            reference_error = (actual.float() - reference.float()).abs().sum(-1)
            reference_error /= reference.float().abs().sum(-1).clamp_min(1e-12)
            result["variants"][strategy]["bf16_reference_relative_l1_max"] = (
                reference_error.max().item()
            )
        functions[strategy] = lambda strategy=strategy: project(
            x, a, w, s, strategy, raw, sms
        )
    if reference is not None:
        reference_error = (expected.float() - reference.float()).abs().sum(-1)
        reference_error /= reference.float().abs().sum(-1).clamp_min(1e-12)
        result["variants"]["hybrid"] = {
            "bf16_reference_relative_l1_max": reference_error.max().item()
        }
    if profile_only:
        fn = functions[strategies[0]]
        for _ in range(20):
            fn()
        torch.accelerator.synchronize()
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push("gemma4_target_" + strategies[0])
        fn()
        torch.accelerator.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.profiler.stop()
        result["profile_only"] = True
        return result
    samples = {name: [] for name in functions}
    order = list(functions)
    for names in (order, order[::-1]):
        for name in names:
            samples[name].extend(
                float(t) * 1000
                for t in bench_gpu_time_with_cupti(
                    functions[name],
                    dry_run_iters=10,
                    repeat_iters=50,
                    use_cuda_graph=True,
                    cold_l2_cache=True,
                )
            )
    for name, values in samples.items():
        entry = result["variants"].setdefault(name, {})
        entry.update(median_us=statistics.median(values), samples_us=values)
    baseline = result["variants"]["hybrid"]["median_us"]
    for name, entry in result["variants"].items():
        entry["speedup"] = baseline / entry["median_us"]
        activation_bytes = (
            raw.numel() * 2 if name.startswith("w8a16") else x.numel() + a.numel() * 4
        )
        ideal_bytes = (
            w.numel() + s.numel() * s.element_size() + activation_bytes + m * n * 2
        )
        entry["ideal_bytes"] = ideal_bytes
        entry["effective_gbps"] = ideal_bytes / (entry["median_us"] * 1000)
        entry["effective_tflops"] = 2 * m * n * k / (entry["median_us"] * 1e6)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tp-size", type=int, choices=(2, 4, 8), default=8)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 5, 40])
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["qkv", "global_qkv", "o", "global_o", "gate", "down"],
        default=["qkv", "global_qkv", "o", "global_o", "gate", "down"],
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=[
            "hybrid",
            "gemv",
            "gemv_fma",
            *[f"shared{bn}w{warps}" for bn in (4, 8, 16) for warps in (4, 8)],
            *[f"sharedreg{bn}w{warps}" for bn in (4, 8, 16) for warps in (4, 8)],
            *[f"tiled{bn}w{warps}" for bn in (32, 64, 128) for warps in (4, 8)],
            "gemm1",
            "gemm3",
            "gemm6",
            "staged",
            *[f"staged{s}" for s in (2, 4, 7, 8, 14, 16)],
            "w8a161",
            "w8a163",
            "w8a166",
            *[
                f"w8a16swap{bk}_{split}"
                for bk in (128, 256, 512)
                for split in (1, 3, 6)
            ],
        ],
        default=["gemv", "gemm1", "gemm3", "gemm6"],
    )
    parser.add_argument(
        "--sms",
        type=int,
        nargs="+",
        default=[0],
        help="Persistent CTA counts; zero uses the device SM count",
    )
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Warm up, then mark one kernel call with cudaProfilerStart/Stop",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(m <= 0 for m in args.rows) or any(s < 0 for s in args.sms):
        parser.error("Use positive row counts and nonnegative CTA counts")
    if args.profile_only and any(
        len(items) != 1 for items in (args.rows, args.kinds, args.strategies, args.sms)
    ):
        parser.error(
            "--profile-only requires one row count, kind, strategy and CTA count"
        )
    tp = args.tp_size
    shapes = {
        "qkv": (16384 // tp, 5376),
        "global_qkv": ((16384 // tp) + 2 * max(1, 4 // tp) * 512, 5376),
        "o": (5376, 8192 // tp),
        "global_o": (5376, 16384 // tp),
        "gate": (43008 // tp, 5376),
        "down": (5376, 21504 // tp),
    }
    torch.manual_seed(714)
    result = {
        "tp_size": tp,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "input": (
            "Seed 714; BF16 inputs, FP8 weights; hybrid input quantized outside timing"
        ),
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).with_suffix(".cu"),
                Path(linear.__file__).with_name("pdl_gemm.cuh"),
                Path(linear.__file__).with_name("bf16_mma.cuh"),
            )
        },
        "boundary": "Prequantized local projection, no producer or TP collective",
        "timing": "CUPTI, CUDA graphs, cold L2, alternating arm order",
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds:
        n, k = shapes[kind]
        for m in args.rows:
            for sms in args.sms:
                case = benchmark(m, n, k, args.strategies, sms, args.profile_only)
                case["kind"] = kind
                result["cases"].append(case)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                print(
                    kind,
                    m,
                    case["persistent_ctas"],
                    {
                        name: round(v["median_us"], 3) if "median_us" in v else v
                        for name, v in case["variants"].items()
                    },
                    flush=True,
                )


if __name__ == "__main__":
    main()
