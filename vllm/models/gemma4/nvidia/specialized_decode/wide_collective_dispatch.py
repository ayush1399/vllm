# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Host dispatch for the staged Gemma4 two-shot collective."""

import torch

from vllm.models.gemma4.nvidia.specialized_decode.full_chain import allocate

HIDDEN_SIZE = 5376
MAX_ROWS = 160
SUPPORTED_WORLD_SIZES = (2, 4, 8)
SUPPORTED_MODES = (0, 1, 2)
EPILOGUE_WIDTHS = (8, 16, 32)


class WideCollective:
    """Single TP workspace and the tuned routes selected for it."""

    def __init__(self, world, workspace, launch, routes):
        if world not in SUPPORTED_WORLD_SIZES:
            raise ValueError("Unsupported Gemma4 two-shot tensor parallel size")
        self.world = world
        self.workspace = workspace
        self.launch = launch
        self.routes = routes.copy()
        for (rows, mode, quantize), width in self.routes.items():
            if not (
                0 < rows <= MAX_ROWS
                and mode in SUPPORTED_MODES
                and type(quantize) is bool
                and width in EPILOGUE_WIDTHS
            ):
                raise ValueError("Invalid Gemma4 two-shot route")

    def normalize(self, x, residual, post, pre, scalar, mode, compact_carry, quantize):
        from flashinfer.comm.trtllm_mnnvl_ar import MNNVLAllreduceFusionStrategy

        if x.ndim != 2 or not compact_carry:
            return None
        rows, hidden = x.shape
        width = self.routes.get((rows, mode, quantize))
        workspace = self.workspace
        if width is None or workspace is None or workspace.backend != "mnnvl":
            return None
        tensors = (x, residual, post, pre, scalar)
        if not (
            x.device.type == "cuda"
            and hidden == HIDDEN_SIZE
            and x.dtype == torch.bfloat16
            and residual.shape == x.shape
            and residual.dtype == (torch.float32 if mode == 2 else torch.bfloat16)
            and post.shape == pre.shape == (hidden,)
            and post.dtype == pre.dtype == scalar.dtype == torch.bfloat16
            and scalar.numel() == 1
            and all(t.device == x.device and t.is_contiguous() for t in tensors)
            and all(t.data_ptr() % 16 == 0 for t in tensors)
        ):
            return None
        if not workspace.is_buffer_size_sufficient(
            self.world, rows, hidden, x.dtype, MNNVLAllreduceFusionStrategy.TWOSHOT
        ):
            return None

        carry, output, scales = allocate(x, mode, compact_carry, quantize)
        with torch.accelerator.device_index(x.device.index):
            rc = self.launch(
                *(t.data_ptr() for t in (*tensors, carry, output, scales)),
                workspace.uc_ptrs_dev,
                workspace.mc_ptr,
                workspace.buffer_flags.data_ptr(),
                self.world,
                workspace.rank,
                rows,
                mode,
                int(quantize),
                width,
                torch.cuda.current_stream(x.device).cuda_stream,
            )
        if rc:
            raise RuntimeError(f"Gemma4 two-shot collective launch failed ({rc})")
        return carry, output, scales[:, :rows].T


def _rank_reports(report, world, group):
    import torch.distributed as dist

    reports = [None] * world
    dist.all_gather_object(reports, report, group=group)
    return reports


def initialize_wide_collective(device, group, routes, load_launch):
    """Allocate the selected TP workspace after checking all ranks can join."""
    import torch.distributed as dist

    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    adapter = None
    factory = None
    try:
        from flashinfer.comm import create_allreduce_fusion_workspace
        from flashinfer.comm.comm_backend import TorchDistBackend
        from flashinfer.comm.trtllm_mnnvl_ar import MNNVLAllreduceFusionStrategy

        if routes and device.type == "cuda":
            adapter = WideCollective(world, None, load_launch(), routes)
            factory = create_allreduce_fusion_workspace
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        adapter = None

    signature = tuple(sorted(routes.items())) if adapter is not None else None
    reports = _rank_reports(signature, world, group)
    if signature is None or any(report != signature for report in reports):
        return None
    assert factory is not None

    rows = max(route[0] for route in routes)
    workspace = None
    ready = False
    try:
        with torch.accelerator.device_index(device.index):
            workspace = factory(
                backend="mnnvl",
                world_size=world,
                rank=rank,
                max_token_num=rows,
                hidden_dim=HIDDEN_SIZE,
                dtype=torch.bfloat16,
                group=group,
                comm_backend=TorchDistBackend(group=group),
                force_oneshot_support=True,
            )
        ready = (
            workspace is not None
            and workspace.backend == "mnnvl"
            and workspace.rank == rank
            and all(
                workspace.is_buffer_size_sufficient(
                    world,
                    rows,
                    HIDDEN_SIZE,
                    torch.bfloat16,
                    MNNVLAllreduceFusionStrategy.TWOSHOT,
                )
                for rows in {route[0] for route in routes}
            )
        )
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError):
        ready = False
    if not all(_rank_reports(ready, world, group)):
        if workspace is not None:
            workspace.destroy()
        return None
    assert adapter is not None
    adapter.workspace = workspace
    return adapter
