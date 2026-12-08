# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional one-shot MNNVL reduction and Gemma4 full-chain epilogue."""

import ctypes
import functools
import hashlib
from pathlib import Path

import torch
import torch.distributed as dist

from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.logger import init_logger

logger = init_logger(__name__)
_wide_by_group = {}


@functools.cache
def _library(two_shot=False):
    import flashinfer
    from torch.utils.cpp_extension import load

    driver = "two_shot_collective_driver.cu" if two_shot else "collective_driver.cu"
    source = Path(__file__).with_name(driver)
    data = Path(flashinfer.__file__).parent / "data"
    paths = (
        source,
        source.with_name("full_chain.cuh"),
        data / "include/flashinfer/comm/trtllm_mnnvl_allreduce.cuh",
        data / "include/flashinfer/comm/trtllm_allreduce_fusion.cuh",
    )
    digest = hashlib.sha256(torch.__version__.encode())
    for path in paths:
        digest.update(path.read_bytes())
    name = "gemma4_collective_" + digest.hexdigest()[:16]
    build = Path(envs.VLLM_CACHE_ROOT) / "gemma4_pdl" / name
    build.mkdir(parents=True, exist_ok=True)
    path = load(
        name=name,
        sources=[str(source)],
        extra_include_paths=[
            str(data / "include"),
            str(data / "cutlass/include"),
            str(data / "spdlog/include"),
        ],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
            "-gencode=arch=compute_90a,code=sm_90a",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(build),
        is_python_module=False,
    )
    lib = ctypes.CDLL(path)
    launch = lib.launch_chain_two_shot if two_shot else lib.launch_chain_collective
    launch.argtypes = (
        [ctypes.c_void_p] * 11
        + [ctypes.c_int] * (6 if two_shot else 5)
        + [ctypes.c_void_p]
    )
    launch.restype = ctypes.c_int
    return lib


@functools.cache
def _workspace(device, group):
    from flashinfer.comm import create_allreduce_fusion_workspace
    from flashinfer.comm.comm_backend import TorchDistBackend

    world = get_tensor_model_parallel_world_size()
    with torch.accelerator.device_index(device.index):
        return create_allreduce_fusion_workspace(
            backend="mnnvl",
            world_size=world,
            rank=dist.get_rank(group),
            max_token_num=128,
            hidden_dim=5376,
            dtype=torch.bfloat16,
            group=group,
            comm_backend=TorchDistBackend(group=group),
            force_oneshot_support=True,
        )


@functools.cache
def _initialize(device, group) -> bool:
    error = None
    try:
        workspace = _workspace(device, group)
        if workspace is None or workspace.backend != "mnnvl":
            raise RuntimeError("one-shot MNNVL workspace is unavailable")
        _library()
    except (ImportError, RuntimeError, OSError) as exc:
        error = str(exc)
    errors: list[str | None] = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    if any(item is not None for item in errors):
        logger.warning_once("Gemma4 collective fusion unavailable: %s", tuple(errors))
        return False
    return True


def _parse_wide_routes(extra):
    routes = extra.get("gemma4_wide_two_shot_routes", {})
    if not isinstance(routes, dict):
        raise ValueError("gemma4_wide_two_shot_routes must be a dictionary")
    parsed = {}
    for key, width in routes.items():
        rows, mode, dtype = key.split(":")
        if dtype not in ("bf16", "fp8"):
            raise ValueError("Unsupported Gemma4 wide collective output dtype")
        parsed[int(rows), int(mode), dtype == "fp8"] = width
    return tuple(sorted(parsed.items()))


@functools.cache
def _initialize_wide(device, group, routes):
    from .wide_collective_dispatch import initialize_wide_collective

    return initialize_wide_collective(
        device,
        group,
        dict(routes),
        lambda: _library(two_shot=True).launch_chain_two_shot,
    )


def initialize(device) -> bool:
    if get_tensor_model_parallel_world_size() not in (2, 4, 8):
        return False
    group = get_tp_group().cpu_group
    if not _initialize(device, group):
        return False
    config = get_current_vllm_config_or_none()
    extra = config.additional_config if config is not None else None
    if isinstance(extra, dict) and extra.get("gemma4_wide_two_shot_routes"):
        routes = _parse_wide_routes(extra)
        wide = _initialize_wide(device, group, routes)
        if wide is not None:
            _wide_by_group[device, group] = wide
    return True


def normalize(x, residual, post, pre, scalar, mode, compact_carry, quantize):
    from flashinfer.comm.trtllm_mnnvl_ar import (
        MNNVL_ONE_SHOT_THRESHOLD,
        MNNVLAllreduceFusionStrategy,
    )

    from .full_chain import allocate

    if _wide_by_group:
        group = get_tp_group().cpu_group
        wide = _wide_by_group.get((x.device, group))
        if wide is not None:
            output = wide.normalize(
                x, residual, post, pre, scalar, mode, compact_carry, quantize
            )
            if output is not None:
                return output

    if not compact_carry or mode not in (0, 1, 2) or not 0 < x.shape[0] <= 128:
        return None
    if (
        residual.shape != x.shape
        or residual.dtype != (torch.float32 if mode == 2 else torch.bfloat16)
        or post.shape != (5376,)
        or pre.shape != (5376,)
        or post.dtype != torch.bfloat16
        or pre.dtype != torch.bfloat16
        or scalar.dtype != torch.bfloat16
        or scalar.numel() != 1
        or any(t.data_ptr() % 16 for t in (x, residual, post, pre))
    ):
        raise ValueError("Invalid Gemma4 fused collective normalization inputs")
    world = get_tensor_model_parallel_world_size()
    if x.numel() * world * x.element_size() > MNNVL_ONE_SHOT_THRESHOLD:
        return None
    if not initialize(x.device):
        return None
    workspace = _workspace(x.device, get_tp_group().cpu_group)
    if workspace is None or not workspace.is_buffer_size_sufficient(
        world, x.shape[0], 5376, x.dtype, MNNVLAllreduceFusionStrategy.ONESHOT
    ):
        return None
    carry, output, storage = allocate(x, mode, compact_carry, quantize)
    with torch.accelerator.device_index(x.device.index):
        rc = _library().launch_chain_collective(
            x.data_ptr(),
            residual.data_ptr(),
            post.data_ptr(),
            pre.data_ptr(),
            scalar.data_ptr(),
            carry.data_ptr(),
            output.data_ptr(),
            storage.data_ptr(),
            workspace.uc_ptrs_dev,
            workspace.mc_ptr,
            workspace.buffer_flags.data_ptr(),
            world,
            workspace.rank,
            x.shape[0],
            mode,
            int(quantize),
            torch.cuda.current_stream().cuda_stream,
        )
    if rc:
        raise RuntimeError(f"Gemma4 fused collective launch failed ({rc})")
    return carry, output, storage[:, : x.shape[0]].t()
