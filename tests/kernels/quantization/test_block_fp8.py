# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from https://github.com/sgl-project/sglang/pull/2575
import itertools
import types

import pytest
import torch

from tests.kernels.quant_utils import (
    native_per_token_group_quant_fp8,
    native_w8a8_block_matmul,
)
from tests.kernels.utils import fp8_ulp_distance
from vllm.config import VllmConfig
from vllm.model_executor.kernels.linear.scaled_mm.b12x import (
    B12xFp8BlockScaledMMKernel,
    _run_b12x_fp8_block_scaled_mm,
)
from vllm.model_executor.kernels.linear.scaled_mm.cutlass import cutlass_scaled_mm
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
    w8a8_triton_block_scaled_mm,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_gemm_nt,
    get_tma_aligned_size,
    is_deep_gemm_e8m0_used,
    per_block_cast_to_fp8,
    should_use_deepgemm_for_fp8_linear,
)
from vllm.utils.flashinfer import (
    flashinfer_fp8_blockscale_gemm,
    has_flashinfer_fp8_blockscale_gemm,
)
from vllm.utils.import_utils import has_deep_gemm

capability = current_platform.get_device_capability()
if capability is None or capability < (9, 0):
    pytest.skip("FP8 Triton requires CUDA 9.0 or higher", allow_module_level=True)

vllm_config = VllmConfig()

# Test configurations
DTYPES = [torch.bfloat16]  # [torch.half, torch.bfloat16, torch.float32]
# Quantization test configs
NUM_TOKENS = [7, 2050]
D = [512, 4096, 5120, 13824]
GROUP_SIZE = [64, 128, 512]
COLUMN_MAJOR_SCALES = [True, False]
TMA_ALIGNED_SCALES = [True, False]
# Matmul test configs
M = [1, 7, 8, 83, 4096]
N = [128, 512, 576, 7168, 13824]
K = [256, 3884, 4096, 13824, 16384]
# Deepseek-V3's intermediate size 18432, so N is 18432*2/8=4608 at TP8
# and its hidden size is 7168.
BLOCK_SIZE = [[128, 128]]
OUT_DTYPES = [torch.bfloat16]  # [torch.float32, torch.half, torch.bfloat16]
SEEDS = [0]

# Skip all tests if CUDA is not available
pytest.importorskip("torch.cuda")


@pytest.fixture(autouse=True)
def setup_cuda():
    torch.set_default_device("cuda")


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize(
    "num_tokens,d,dtype,group_size,column_major_scales,tma_aligned_scales,seed",
    itertools.product(
        NUM_TOKENS,
        D,
        DTYPES,
        GROUP_SIZE,
        COLUMN_MAJOR_SCALES,
        TMA_ALIGNED_SCALES,
        SEEDS,
    ),
)
@torch.inference_mode()
def test_per_token_group_quant_fp8(
    num_tokens, d, dtype, group_size, column_major_scales, tma_aligned_scales, seed
):
    torch.manual_seed(seed)
    x = torch.rand(num_tokens, d, dtype=dtype)

    ref_out, ref_scale = native_per_token_group_quant_fp8(x, group_size)
    out, scale = per_token_group_quant_fp8(
        x,
        group_size,
        column_major_scales=column_major_scales,
        tma_aligned_scales=tma_aligned_scales,
    )

    if current_platform.is_rocm():
        # On gfx950 the Triton and PyTorch FP8 kernels can round in opposite
        # directions when an element lands at the midpoint between two adjacent
        # e4m3fn values (1-ULP tie-breaking). Verify: (1) no element is more
        # than 1 FP8 ULP away, and (2) fewer than 0.05% of elements have any
        # mismatch. Observed worst case across all parameter combos: 0.049%,
        # max ULP = 1.
        ulp = fp8_ulp_distance(out, ref_out)
        assert (ulp <= 1).all(), (
            f"FP8 mismatch > 1 ULP: {int((ulp > 1).sum())} elements"
        )
        assert float((ulp > 0).float().mean()) < 5e-4, (
            f"Too many 1-ULP mismatches: {int((ulp > 0).sum())}/{ulp.numel()}"
        )
    else:
        assert torch.allclose(
            out.to(torch.float32), ref_out.to(torch.float32), rtol=0.15
        )
    assert torch.allclose(scale, ref_scale)

    if column_major_scales:
        assert scale.stride()[-2] == 1
        if tma_aligned_scales:
            assert scale.stride()[-1] == get_tma_aligned_size(num_tokens, 4)


@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@torch.inference_mode()
def test_w8a8_block_fp8_matmul(M, N, K, block_size, out_dtype, seed):
    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(current_platform.fp8_dtype())
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    A_fp8 = A_fp32.clamp(min=fp8_min, max=fp8_max).to(current_platform.fp8_dtype())

    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(current_platform.fp8_dtype())

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    As = torch.rand(M, k_tiles, dtype=torch.float32) * factor_for_scale
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)
    out = w8a8_triton_block_scaled_mm(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    not (has_deep_gemm() and has_flashinfer_fp8_blockscale_gemm()),
    reason="The FlashInfer/DeepGEMM hybrid requires Hopper and both backends.",
)
@pytest.mark.parametrize("num_tokens", [32, 33, 83, 513])
@pytest.mark.parametrize("N,K", [(2048, 5376), (5376, 2688)])
@pytest.mark.parametrize("row_padding", [0, 16])
@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("use_ue8m0", [False, True])
@torch.inference_mode()
def test_dynamic_deep_gemm_avoids_scale_copy(
    monkeypatch, num_tokens, N, K, row_padding, aligned, use_ue8m0
):
    """Aligned activation scales remove the layout copy without changing values."""
    from vllm.envs import disable_envs_cache
    from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import (
        _dynamic_flashinfer_deepgemm_blockscale_gemm_impl,
    )

    disable_envs_cache()
    monkeypatch.setenv("VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES", str(int(aligned)))
    torch.manual_seed(42)
    x = torch.randn(num_tokens, K + row_padding, dtype=torch.bfloat16)[:, :K]
    weight, weight_scale = per_block_cast_to_fp8(
        torch.randn(N, K, dtype=torch.bfloat16),
        (128, 128),
        use_ue8m0=use_ue8m0,
    )
    q, scale = per_token_group_quant_fp8(
        x, 128, column_major_scales=True, use_ue8m0=use_ue8m0
    )
    expected = torch.empty(num_tokens, N, dtype=torch.bfloat16)
    fp8_gemm_nt(
        (q, scale),
        (weight, weight_scale),
        expected,
        is_deep_gemm_e8m0_used=use_ue8m0,
    )
    for _ in range(2):
        _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
            x, weight, weight_scale, 128, use_ue8m0
        )
    torch.accelerator.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as prof:
        actual = _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
            x, weight, weight_scale, 128, use_ue8m0
        )
        torch.accelerator.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if aligned:
        copies = sum(e.count for e in prof.key_averages() if e.key == "aten::copy_")
        assert copies == 0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
                x, weight, weight_scale, 128, use_ue8m0
            )
        x.neg_()
        graph.replay()
        torch.testing.assert_close(captured, -expected, rtol=0, atol=0)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUTLASS only supported on CUDA platform."
)
@pytest.mark.parametrize(
    # 65/66/67 cover all M%4 residue classes above the SM100 swapAB
    # threshold (m <= 64); 1026 crosses multiple 128-row SF atoms.
    "M",
    [32, 65, 66, 67, 1026],
)
@torch.inference_mode()
def test_w8a8_block_fp8_cutlass_matmul(M):
    # Test simple case where weight.shape % 128 != 0,
    # like in DSV3 kv_a_proj_with_mqa
    N = 576
    K = 7168
    block_size = [128, 128]
    out_dtype = torch.bfloat16
    seed = 0

    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max

    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    A_fp8, As = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=False
    )
    # CUTLASS uses column-major format for scales
    A_fp8_cutlass, As_cutlass = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True
    )

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)
    out = cutlass_scaled_mm(A_fp8_cutlass, B_fp8, As_cutlass, Bs, block_size, out_dtype)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    not (current_platform.is_cuda() and current_platform.has_device_capability(90)),
    reason="torch._scaled_mm DeepSeek-style block scaling only supports SM90.",
)
def test_w8a8_block_fp8_torch_scaled_mm_matmul():
    # BlockWiseTorchFP8ScaledMMLinearKernel: 1x128 activation + 128x128 weight
    # block scaling routed through torch._scaled_mm. M=83 is not a multiple of
    # 4 so this also exercises the M-padding path.
    from vllm.model_executor.kernels.linear.scaled_mm.pytorch import (
        BlockWiseTorchFP8ScaledMMLinearKernel,
    )

    M = 83
    N = 576
    K = 7168
    block_size = [128, 128]
    out_dtype = torch.bfloat16
    seed = 0

    torch.manual_seed(seed)
    factor_for_scale = 1e-2
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max, fp8_min = fp8_info.max, fp8_info.min

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp8 = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k
    Bs = torch.rand(n_tiles, k_tiles, dtype=torch.float32) * factor_for_scale

    # Reference uses row-major activation scales.
    A_fp8, As = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=False
    )
    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    # The kernel expects column-major activation scales on CUDA.
    A_fp8_cuda, As_cuda = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True
    )

    stub = BlockWiseTorchFP8ScaledMMLinearKernel.__new__(
        BlockWiseTorchFP8ScaledMMLinearKernel
    )
    stub.config = types.SimpleNamespace(out_dtype=out_dtype)
    out = stub.apply_block_scaled_mm(
        A_fp8_cuda.cuda(), B_fp8.cuda(), As_cuda.cuda(), Bs.cuda()
    )

    ref_out = ref_out.cuda()
    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@pytest.mark.skipif(not has_deep_gemm(), reason="DeepGemm kernels not available.")
@torch.inference_mode()
def test_w8a8_block_fp8_deep_gemm_matmul(M, N, K, block_size, out_dtype, seed):
    torch.manual_seed(seed)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    A_fp32 = (torch.rand(M, K, dtype=torch.float32) - 0.5) * 2 * fp8_max
    B_fp32 = (torch.rand(N, K, dtype=torch.float32) - 0.5) * 2 * fp8_max

    # only aligned sizes are supported by deepgemm
    if not should_use_deepgemm_for_fp8_linear(
        output_dtype=out_dtype, weight_shape=B_fp32.shape, supports_deep_gemm=True
    ):
        pytest.skip(f"Skipping test; invalid size {M}, {N}, {K}")

    A_fp8, As_fp8 = per_token_group_quant_fp8(
        A_fp32, block_size[1], column_major_scales=True, tma_aligned_scales=True
    )
    B_fp8, Bs_fp8 = per_block_cast_to_fp8(
        B_fp32,
        block_size=block_size,
        use_ue8m0=is_deep_gemm_e8m0_used(),
    )

    As = As_fp8.to(torch.float32)
    Bs = Bs_fp8.to(torch.float32)

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    out = torch.zeros((M, N), device="cuda", dtype=out_dtype)

    assert As_fp8.shape == (M, (K + 127) // 128), (
        f"{As_fp8.shape} != {(M, (K + 127) // 128)}"
    )

    fp8_gemm_nt((A_fp8, As_fp8), (B_fp8, Bs_fp8), out)

    rel_diff = torch.mean(
        torch.abs(out.to(torch.float32) - ref_out.to(torch.float32))
    ) / torch.mean(torch.abs(ref_out.to(torch.float32)))
    assert rel_diff < 0.001


@pytest.mark.skipif(
    current_platform.is_fp8_fnuz(),
    reason="This platform supports e4m3fnuz, not e4m3fn.",
)
@pytest.mark.parametrize(
    "M,N,K,block_size,out_dtype,seed",
    itertools.product(M, N, K, BLOCK_SIZE, OUT_DTYPES, SEEDS),
)
@torch.inference_mode()
def test_w8a8_block_fp8_flashinfer_matmul(M, N, K, block_size, out_dtype, seed):
    if not has_flashinfer_fp8_blockscale_gemm():
        pytest.skip(
            "FlashInfer block GEMM not available (requires SM90+ and FlashInfer)"
        )
    # only aligned sizes
    if K % 128 != 0 or N % 64 != 0:
        pytest.skip(f"Skipping test; invalid size {M}, {N}, {K}")

    torch.manual_seed(seed)
    fp8_info = torch.finfo(torch.float8_e4m3fn)
    fp8_max = fp8_info.max

    A_bf16 = (torch.rand(M, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    B_bf16 = (torch.rand(N, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max

    A_fp8, As_fp8 = per_token_group_quant_fp8(A_bf16, block_size[1], use_ue8m0=False)
    B_fp8, Bs_fp8 = per_block_cast_to_fp8(B_bf16, block_size, use_ue8m0=False)

    As = As_fp8.to(torch.float32)
    Bs = Bs_fp8.to(torch.float32)

    ref_out = native_w8a8_block_matmul(A_fp8, B_fp8, As, Bs, block_size, out_dtype)

    out = flashinfer_fp8_blockscale_gemm(
        input=A_bf16,
        weight=B_fp8,
        input_scale=None,
        weight_scale=Bs,
        out_dtype=out_dtype,
    )

    rel_diff = torch.mean(
        torch.abs(out.to(torch.bfloat16) - ref_out.to(torch.bfloat16))
    ) / torch.mean(torch.abs(ref_out.to(torch.bfloat16)))
    assert rel_diff < 0.001


@pytest.mark.parametrize(
    "M,N,K",
    [(1, 128, 256), (8, 256, 512), (129, 256, 256), (2, 4096, 4096)],
)
@torch.inference_mode()
def test_w8a8_block_fp8_b12x_matmul(M, N, K):
    supported, reason = B12xFp8BlockScaledMMKernel.is_supported()
    if not supported:
        pytest.skip(reason)

    torch.manual_seed(M)
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    A_bf16 = (torch.rand(M, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    B_bf16 = (torch.rand(N, K, dtype=torch.bfloat16) - 0.5) * 2 * fp8_max
    A_fp8, As = per_token_group_quant_fp8(A_bf16, 128, use_ue8m0=False)
    B_fp8, Bs = per_block_cast_to_fp8(
        B_bf16,
        block_size=[128, 128],
        use_ue8m0=False,
    )
    As = As.float()
    Bs = Bs.float()

    ref_out = native_w8a8_block_matmul(
        A_fp8,
        B_fp8,
        As,
        Bs,
        [128, 128],
        torch.bfloat16,
    )
    out = _run_b12x_fp8_block_scaled_mm(
        A_fp8,
        B_fp8,
        As,
        Bs,
        torch.bfloat16,
    )

    rel_diff = torch.mean(torch.abs(out.float() - ref_out.float())) / torch.mean(
        torch.abs(ref_out.float())
    )
    cosine = torch.nn.functional.cosine_similarity(
        out.float().flatten(),
        ref_out.float().flatten(),
        dim=0,
    )
    # Four-way split-K uses atomic BF16 reductions, so nondeterministic atomic
    # ordering can flap an output between adjacent BF16 values one ULP apart.
    assert rel_diff < 0.003
    assert cosine >= 0.99999


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Gemma4 MTP FP8 is SM90-only"
)
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("weight_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@pytest.mark.parametrize("offset", [0, 1])
@pytest.mark.parametrize(
    "n,k,normalize",
    [
        (1024, 1024, False),
        (2048, 1024, False),
        (1024, 2048, False),
        (1024, 1024, True),
        (2048, 1024, True),
        (4096, 1024, True),
        (8192, 1024, True),
        (1024, 4096, False),
        (1024, 8192, False),
    ],
)
@torch.inference_mode()
def test_gemma4_mtp_gemv(num_tokens, weight_dtype, offset, n, k, normalize):
    """Fusing assistant producers/GEMVs preserves FP8 and BF16 projection values."""
    from vllm.models.gemma4.nvidia.specialized_decode.mtp_kernels import (
        bf16_gemv,
        fp8_gemv,
    )

    torch.manual_seed(0)
    x = torch.randn(num_tokens * k + offset, device="cuda", dtype=torch.bfloat16)
    x = x[offset:].view(num_tokens, k)
    weight = (torch.randn((n, k), device="cuda") * 32).to(weight_dtype)
    scales = torch.ldexp(
        torch.ones((n // 128, k // 128), device="cuda"),
        torch.randint(-12, -4, (n // 128, k // 128), device="cuda"),
    )
    gamma = torch.randn(k, device="cuda", dtype=torch.bfloat16) if normalize else None
    # FlashInfer's activation quantizer requires an aligned input pointer.
    reference_input = x.clone()
    normalized = reference_input
    if gamma is not None:
        normalized = torch.empty_like(reference_input)
        torch.ops._C.rms_norm(normalized, reference_input, gamma, 1e-6)
    if weight_dtype == torch.bfloat16:
        expected = torch.nn.functional.linear(normalized, weight)
        actual = bf16_gemv(x, weight, gamma, 1e-6)
    else:
        expected = flashinfer_fp8_blockscale_gemm(
            normalized, weight, weight_scale=scales, out_dtype=torch.bfloat16
        )
        actual = fp8_gemv(x, weight, scales, gamma, 1e-6)
    relative_l1 = (actual.float() - expected.float()).abs().sum(dim=-1) / (
        expected.float().abs().sum(dim=-1).clamp_min(1e-12)
    )
    assert torch.isfinite(actual).all()
    assert relative_l1.max().item() <= (
        1e-4 if weight_dtype == torch.bfloat16 else 1e-3
    )


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Gemma4 MTP FP8 is SM90-only"
)
@pytest.mark.parametrize("stress", ["zero", "outlier", "small"])
@pytest.mark.parametrize(
    "n,k,normalize",
    [
        (1024, 1024, False),
        (1024, 1024, True),
        (8192, 1024, False),
        (8192, 1024, True),
        (1024, 8192, False),
    ],
)
@torch.inference_mode()
def test_gemma4_mtp_fp8_gemv_quantization_boundaries(stress, normalize, n, k):
    """Zero groups and disparate magnitudes retain the native raw-scale contract."""
    from vllm.models.gemma4.nvidia.specialized_decode.mtp_kernels import fp8_gemv

    torch.manual_seed(123)
    x = torch.randn((5, k), device="cuda", dtype=torch.bfloat16)
    if stress == "zero":
        x.zero_()
    elif stress == "small":
        x.mul_(1e-8)
    else:
        x.mul_(1e-4)
        x[:, 0] = 1024
    weight = (torch.randn((n, k), device="cuda") * 32).to(torch.float8_e4m3fn)
    scales = torch.full((n // 128, k // 128), 1 / 1024, device="cuda")
    gamma = torch.ones(k, device="cuda", dtype=torch.bfloat16) if normalize else None
    normalized = x
    if gamma is not None:
        normalized = torch.empty_like(x)
        torch.ops._C.rms_norm(normalized, x, gamma, 1e-6)
    expected = flashinfer_fp8_blockscale_gemm(
        normalized, weight, weight_scale=scales, out_dtype=torch.bfloat16
    )
    actual = fp8_gemv(x, weight, scales, gamma, 1e-6)
    error = (actual.float() - expected.float()).abs().sum(dim=-1)
    assert torch.isfinite(actual).all()
    assert torch.all(error <= expected.float().abs().sum(dim=-1) * 1e-3)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Gemma4 MTP FP8 is SM90-only"
)
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 4, 5, 8, 12, 16, 20])
@pytest.mark.parametrize("weight_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@torch.inference_mode()
def test_gemma4_mtp_concat_fp8_projection(num_tokens, weight_dtype):
    """Split-K fusion preserves the complete assistant pre-projection output."""
    from vllm.models.gemma4.nvidia.specialized_decode.mtp_kernels import (
        concat_bf16_gemm,
        concat_fp8_gemm,
    )

    torch.manual_seed(42)
    x = torch.randn((num_tokens, 5376), device="cuda", dtype=torch.bfloat16)
    z = torch.randn_like(x)
    weight = (torch.randn((1024, 10752), device="cuda") * 32).to(weight_dtype)
    scales = torch.ldexp(
        torch.ones((8, 84), device="cuda"),
        torch.randint(-12, -4, (8, 84), device="cuda"),
    )
    if weight_dtype == torch.bfloat16:
        expected = torch.nn.functional.linear(torch.cat([x, z], dim=-1), weight)
        actual = concat_bf16_gemm(x, z, weight)
    else:
        expected = flashinfer_fp8_blockscale_gemm(
            torch.cat([x, z], dim=-1),
            weight,
            weight_scale=scales,
            out_dtype=torch.bfloat16,
        )
        actual = concat_fp8_gemm(x, z, weight, scales)
    error = (actual.float() - expected.float()).abs().sum(dim=-1)
    assert torch.isfinite(actual).all()
    assert torch.all(error <= expected.float().abs().sum(dim=-1) * 1e-3)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Gemma4 MTP FP8 is SM90-only"
)
@pytest.mark.parametrize("num_tokens", [9, 20, 32])
@pytest.mark.parametrize("normalize", [False, True])
@torch.inference_mode()
def test_gemma4_mtp_fp8_runtime_fallback(num_tokens, normalize):
    """Large warmup rows keep native GEMMs while the same op serves tiny drafts."""
    import vllm.model_executor.models.gemma4  # noqa: F401
    from vllm.model_executor.kernels.linear.scaled_mm.flashinfer import (
        _dynamic_flashinfer_deepgemm_blockscale_gemm_impl,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.models.gemma4.nvidia.specialized_decode.mtp_kernels import fp8_gemv

    torch.manual_seed(99)
    x = torch.randn((num_tokens, 1024), device="cuda", dtype=torch.bfloat16)
    weight = (torch.randn((1024, 1024), device="cuda") * 32).to(torch.float8_e4m3fn)
    scales = torch.full((8, 8), 1 / 1024, device="cuda")
    weight, scales = deepgemm_post_process_fp8_weight_block(
        weight, scales, (128, 128), use_e8m0=True
    )
    gamma = torch.ones(1024, device="cuda", dtype=torch.bfloat16) if normalize else None
    normalized = x
    if gamma is not None:
        normalized = torch.empty_like(x)
        torch.ops._C.rms_norm(normalized, x, gamma, 1e-6)
    expected = _dynamic_flashinfer_deepgemm_blockscale_gemm_impl(
        normalized, weight, scales, 128, True
    )
    actual = fp8_gemv(x, weight, scales, gamma, 1e-6)
    error = (actual.float() - expected.float()).abs().sum(dim=-1)
    assert torch.isfinite(actual).all()
    assert torch.all(error <= expected.float().abs().sum(dim=-1) * 1e-3)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="Gemma4 FP8 fusion is SM90-only",
)
@pytest.mark.parametrize("num_tokens", [1, 5, 20, 31, 32, 128, 4096])
@pytest.mark.parametrize("width", [1024, 2688])
@pytest.mark.parametrize("round_gate", [False, True])
@torch.inference_mode()
def test_gemma4_gelu_quant_preserves_cutlass_rounding(num_tokens, width, round_gate):
    """Keep both BF16 roundings before raw-scale CUTLASS FP8 quantization."""
    from flashinfer.gemm.gemm_base import get_fp8_blockscale_gemm_runner_sm90

    from vllm.models.gemma4.nvidia.specialized_decode.activation import gelu_quant

    torch.manual_seed(42)
    x = torch.randn((num_tokens, 2 * width), device="cuda", dtype=torch.bfloat16)
    activated = x.new_empty((num_tokens, width))
    if round_gate:
        torch.ops._C.gelu_tanh_and_mul(activated, x)
    else:
        activated = _compiled_gemma4_gelu_mul(x)
    expected = torch.empty_like(activated, dtype=torch.float8_e4m3fn)
    storage = torch.empty((width // 128, (num_tokens + 3) // 4 * 4), device=x.device)
    if num_tokens < 32:
        get_fp8_blockscale_gemm_runner_sm90().fp8_quantize_1x128(
            activated, expected, storage, False
        )
    else:
        from vllm.model_executor.layers.quantization.utils.fp8_utils import (
            per_token_group_quant_fp8,
        )

        expected, reference_scales = per_token_group_quant_fp8(
            activated,
            128,
            column_major_scales=True,
            tma_aligned_scales=True,
            use_ue8m0=True,
        )
        storage[:, :num_tokens].copy_(reference_scales.t())
    actual, scales = gelu_quant(x, round_gate)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(scales, storage[:, :num_tokens].t())
    assert scales.stride() == (1, (num_tokens + 3) // 4 * 4)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="Gemma4 FP8 fusion is SM90-only",
)
@pytest.mark.parametrize("num_tokens", [1, 20, 32, 128])
@pytest.mark.parametrize("round_gate", [False, True])
@torch.inference_mode()
def test_gemma4_gelu_down_projection_preserves_dispatch(num_tokens, round_gate):
    """Small-row fusion and the prefill fallback preserve the local projection."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.models.gemma4.nvidia.specialized_decode.activation import (
        gelu_down_projection,
    )

    torch.manual_seed(42)
    x = torch.randn((num_tokens, 2048), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((128, 1024), device="cuda").to(torch.float8_e4m3fn)
    scales = torch.full((1, 8), 1 / 128, device="cuda")
    weight, scales = deepgemm_post_process_fp8_weight_block(
        weight, scales, (128, 128), use_e8m0=True
    )
    activated = x.new_empty((num_tokens, 1024))
    if round_gate:
        torch.ops._C.gelu_tanh_and_mul(activated, x)
    else:
        activated = _compiled_gemma4_gelu_mul(x)
    expected = torch.ops.vllm.dynamic_flashinfer_deepgemm_blockscale_gemm(
        activated, weight, scales, 128, True
    )
    actual = gelu_down_projection(x, weight, scales, round_gate)
    assert torch.equal(actual, expected)


@torch.compile(fullgraph=True, dynamic=True)
def _compiled_gemma4_gelu_mul(x):
    width = x.shape[-1] // 2
    return torch.nn.functional.gelu(x[:, :width], approximate="tanh") * x[:, width:]


@pytest.mark.skipif(
    not current_platform.is_device_capability(90),
    reason="Gemma4 PDL uses SM90 instructions",
)
@pytest.mark.parametrize("num_tokens", [1, 5, 8, 16, 20, 24, 31, 32, 128])
@pytest.mark.parametrize("n", [2048, 3072, 4096, 5120, 8192, 10240, 5376, 10752, 21504])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("weight_dtype", [torch.float8_e4m3fn, torch.bfloat16])
@torch.inference_mode()
def test_gemma4_norm_gemm_graph_reads_current_normalized_inputs(
    num_tokens, n, mode, weight_dtype
):
    """PDL and the prefill fallback preserve carry/GEMM outputs after input changes."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.models.gemma4.nvidia.specialized_decode import (  # noqa: F401
        bf16,  # noqa: F401
        linear,
        pdl,
    )
    from vllm.models.gemma4.nvidia.specialized_decode.full_chain import full_chain

    torch.manual_seed(714)
    x = torch.randn(num_tokens, 5376, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x, dtype=torch.bfloat16 if mode == 0 else torch.float32)
    post = (1 + 0.1 * torch.randn(5376, device="cuda")).bfloat16()
    pre = (1 + 0.1 * torch.randn(5376, device="cuda")).bfloat16()
    scalar = torch.full((1,), 0.875, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, 5376, device="cuda").to(weight_dtype)
    quantize = weight_dtype == torch.float8_e4m3fn
    if quantize:
        ws = torch.rand(n // 128, 42, device="cuda") / 5376**0.5
        weight, ws = deepgemm_post_process_fp8_weight_block(
            weight, ws, (128, 128), use_e8m0=True
        )
        assert pdl.initialize(x.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        if quantize:
            args = (x, residual, post, pre, scalar, weight, ws, mode)
            project = torch.ops.vllm.gemma4_norm_gemm
        else:
            args = (x, residual, post, pre, scalar, weight, mode)
            project = torch.ops.vllm.gemma4_bf16_norm_gemm
        project(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            carry, output = project(*args)
        for _ in range(4):
            x.copy_(torch.randn_like(x))
            residual.copy_(torch.randn_like(residual))
            graph.replay()
            expected_carry, q, scales = full_chain(
                x,
                residual,
                post,
                pre,
                scalar,
                mode,
                1e-6,
                False,
                quantize,
            )
            torch.testing.assert_close(carry, expected_carry, rtol=0, atol=0)
            if quantize:
                expected = torch.ops.vllm.flashinfer_deepgemm_blockscale_gemm_fp8_input(
                    q, scales, weight, ws
                )
                tolerance = torch.finfo(expected.dtype).eps / 2
            else:
                expected = torch.nn.functional.linear(q, weight)
                tolerance = 1e-4
            expected_fp32 = expected.float()
            error = (output.float() - expected_fp32).abs().sum(-1)
            scale = expected_fp32.abs().sum(-1).clamp_min(1e-12)
            assert torch.all(error / scale <= tolerance)
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="Gemma4 split K uses SM90"
)
@pytest.mark.parametrize(
    "weight_dtype,num_tokens",
    [(torch.float8_e4m3fn, m) for m in (1, 5, 8)]
    + [(torch.bfloat16, m) for m in (1, 5, 8, 20, 31)],
)
@pytest.mark.parametrize("n", [2048, 3072, 4096, 5120, 8192, 10240])
@torch.inference_mode()
def test_gemma4_qkv_partitions_preserve_projection_after_graph_replay(
    num_tokens, n, weight_dtype
):
    """The QKV consumer receives current FP32 partitions and a lossless BF16 carry."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.models.gemma4.nvidia.specialized_decode import (  # noqa: F401
        bf16,
        linear,
        pdl,
    )
    from vllm.models.gemma4.nvidia.specialized_decode.full_chain import full_chain

    torch.manual_seed(714)
    x = torch.randn(num_tokens, 5376, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x, dtype=torch.float32)
    post = torch.randn(5376, device="cuda", dtype=torch.bfloat16)
    pre = torch.randn_like(post)
    scalar = torch.full((1,), 0.875, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(n, 5376, device="cuda").to(weight_dtype)
    quantize = weight_dtype == torch.float8_e4m3fn
    if quantize:
        ws = torch.rand(n // 128, 42, device="cuda") / 5376**0.5
        weight, ws = deepgemm_post_process_fp8_weight_block(
            weight, ws, (128, 128), use_e8m0=True
        )
        args = (x, residual, post, pre, scalar, weight, ws, 2, True)
        project = torch.ops.vllm.gemma4_norm_qkv_partials
    else:
        args = (x, residual, post, pre, scalar, weight, 2, True, 6)
        project = torch.ops.vllm.gemma4_bf16_norm_gemm
    project(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        carry, partials = project(*args)
    assert partials.dtype == torch.float32
    assert partials.shape == (6, num_tokens, n)
    for _ in range(3):
        x.normal_()
        residual.normal_()
        graph.replay()
        expected_carry, q, scales = full_chain(
            x, residual, post, pre, scalar, 2, 1e-6, True, quantize
        )
        if quantize:
            expected = torch.ops.vllm.flashinfer_deepgemm_blockscale_gemm_fp8_input(
                q, scales, weight, ws
            )
        else:
            expected = torch.nn.functional.linear(q, weight)
        assert torch.equal(carry, expected_carry)
        total = torch.zeros_like(partials[0])
        for part in partials.unbind(0):
            total.add_(part)
        if quantize:
            torch.testing.assert_close(total, expected.float(), rtol=0.01, atol=2e-5)
        else:
            error = (total.bfloat16().float() - expected.float()).abs().sum(-1)
            scale = expected.float().abs().sum(-1).clamp_min(1e-12)
            assert torch.all(error / scale <= 1e-4)
