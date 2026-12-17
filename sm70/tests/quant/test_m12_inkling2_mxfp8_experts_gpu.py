# SPDX-License-Identifier: Apache-2.0
"""GPU tests for Inkling 2 MXFP8 experts held 8-bit (inkling2_sm70/moe.py,
ops/grouped_gemm.py), on one SM70 GPU.

Small seeded layers from _inkling2_mxfp8_layer.py: the dequant kernel
decodes every finite code (also from a column offset inside a block); the
slot GEMV kernel on held codes equals it on the dequantized weight; the
held layer equals the dequantized one bit for bit through the kernel route
and the fused-routing forward, with no host sync. The real-shape checks
are in test_m12_inkling2_grouped_moe_gpu.py.

    python -m pytest -q -p no:cacheprovider \
        sm70/tests/quant/test_m12_inkling2_mxfp8_experts_gpu.py -m gpu
"""

from __future__ import annotations

import pathlib
import sys

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "models"))
from _inkling2_mxfp8_layer import (
    EXPERTS,
    FINITE,
    SWITCH,
    TOP_K,
    batch,
    codes,
    gg,
    grouped,
    moe,
    pair,
)
from inkling2_sync_guard import no_host_sync

GROUPED_SWITCH = "VLLM_SM70_INKLING_GROUPED_MOE"


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    torch.cuda.set_device(0)
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(GROUPED_SWITCH, raising=False)
    yield
    torch.cuda.empty_cache()


@pytest.mark.parametrize("offset", [0, 16])
def test_dequant_kernel_decodes_every_code(offset):
    """All finite codes under every exponent byte from 100 to 246."""
    scales = torch.arange(100, 247, dtype=torch.uint8)
    all_codes = torch.tensor(FINITE, dtype=torch.uint8).repeat(len(scales), 1)
    k = all_codes.shape[1] - offset
    all_codes = all_codes[:, offset:].reshape(1, len(scales), k).contiguous()
    blocks = -(-(k + offset) // 32)
    scale = scales[:, None].expand(-1, blocks).reshape(1, len(scales), blocks)
    scale = scale.contiguous()
    want = (
        all_codes.view(torch.float8_e4m3fn).float()
        * torch.exp2(scale.float() - 127)[..., :1]
    )
    keep = want.abs() <= 65504  # larger values never load
    weight = gg().Mxfp8Weight(all_codes.cuda(), scale.cuda(), offset)
    got = gg().dequantize(weight, kernels=True)
    assert torch.equal(got, gg().dequantize(weight, kernels=False))
    got = got.cpu()
    exact = keep & (want.half().float() == want)
    assert torch.equal(got.float()[exact], want[exact])


@pytest.mark.parametrize("row_div", [1, TOP_K])
def test_slot_gemv_equals_fp16_kernel(row_div):
    g = torch.Generator().manual_seed(row_div)
    w, scale = codes((EXPERTS, 40, 150), g)
    weight = gg().Mxfp8Weight(
        w.view(torch.uint8).cuda(), scale[..., :5].contiguous().cuda()
    )
    plain = gg().dequantize(weight, kernels=False)
    slot_experts = torch.tensor([3, -1, 0, 7, 7, -1], dtype=torch.int32).cuda()
    inputs = torch.randn(6 // row_div, 150, generator=g).half().cuda()
    slot_gemv = gg()._slot_gemv
    got = slot_gemv(inputs, weight, slot_experts, row_div, kernels=True)
    want = slot_gemv(inputs, plain, slot_experts, row_div, kernels=True)
    assert torch.equal(got, want) and bool((got[[1, 5]] == 0).all())
    torch_form = slot_gemv(inputs, weight, slot_experts, row_div, kernels=False)
    assert (got.float() - torch_form.float()).abs().max() <= 2e-3


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("m", [1, 8, 40])
def test_route_is_bit_equal(tp_size, m):
    held, plain = pair(m, tp_size=tp_size, device="cuda")
    args = batch(plain, m, seed=m, pad=[m - 1] if m > 1 else ())
    assert torch.equal(grouped(held, *args, True), grouped(plain, *args, True))


@pytest.mark.parametrize("m", [1, 4])
def test_module_forward_is_bit_equal(m):
    """Batches of at most 64 slots take ops/routing.py and the slot way."""
    held, plain = pair(11, device="cuda")
    x = batch(plain, m, seed=9)[0]
    assert moe().on_fused_routing(x, TOP_K) and held._fused_routing(x)
    is_padding = torch.zeros(m, dtype=torch.bool, device="cuda")
    outs = []
    for mod in (held, plain):
        mod(x, torch.empty_like(x), is_padding, True)  # compile outside the guard
        out = torch.full_like(x, float("nan"))
        with no_host_sync():
            mod(x, out, is_padding, True)
        outs.append(out)
    assert torch.equal(*outs)
