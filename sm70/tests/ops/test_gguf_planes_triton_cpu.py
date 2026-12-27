# SPDX-License-Identifier: Apache-2.0
"""The plane dequantize (quant/gguf_planes_triton.py) on CPU:

- dequantize_ref, the torch form of ggml_dequantize's fp16 numerics, stays
  within fp16 rounding of gguf-py's fp32 dequantize, and rounds each
  step to fp16 (checked on hand-built blocks);
- dequantize rejects bad planes before any launch;
- the Triton kernel compiles for sm_70 with no fused multiply-add. Kernel
  results are checked in test_gguf_planes_triton_gpu.py.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _sm70_compile as aot

Q4K, Q6K = 12, 14
BLOCK = {Q4K: 144, Q6K: 210}


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")


@pytest.fixture(autouse=True)
def _stub_stable_libtorch(monkeypatch):
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )


def _mod():
    return importlib.import_module("vllm_sm70.quant.gguf_planes_triton")


def _raw(gtype, e, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    nb, bb = k // 256, BLOCK[gtype]
    r = torch.randint(0, 256, (e, n, nb, bb), generator=g).to(torch.uint8)
    d = (torch.rand(e, n, nb, 2, generator=g) * 4e-3 + 1e-4).half()
    d = d.view(torch.uint8).reshape(e, n, nb, 4)
    if gtype == Q4K:
        r[..., 0:4] = d
    else:
        r[..., 208:210] = d[..., 0:2]
    return r.reshape(e, n, nb * bb)


@pytest.mark.parametrize("gtype", [Q4K, Q6K])
def test_ref_matches_gguf_py(gtype):
    gguf = pytest.importorskip("gguf")
    raw = _raw(gtype, 2, 32, 512)
    got = _mod().dequantize_ref(raw, gtype)
    assert got.dtype == torch.float16 and got.shape == (2, 32, 512)
    flat = raw.reshape(64, -1).numpy()
    want = gguf.quants.dequantize(flat, gguf.GGMLQuantizationType(gtype))
    want = torch.from_numpy(want.reshape(2, 32, 512).copy())
    scale = want.abs().max().item()
    torch.testing.assert_close(got.float(), want, rtol=0, atol=1e-3 * scale)


def _f16_bytes(v):
    return torch.tensor([v]).half().view(torch.uint8)


def test_ref_q4k_rounds_each_step():
    raw = torch.zeros(1, 1, BLOCK[Q4K], dtype=torch.uint8)
    raw[0, 0, 0:2] = _f16_bytes(0.1)  # d
    raw[0, 0, 2:4] = _f16_bytes(0.07)  # dmin
    raw[0, 0, 4] = 37  # scale of sub-block 0
    raw[0, 0, 8] = 11  # min of sub-block 0
    raw[0, 0, 16] = 13  # code of column 0
    got = _mod().dequantize_ref(raw, Q4K)[0, 0, 0]

    def h(v):
        return torch.as_tensor(v, dtype=torch.float32).half().float()

    d1, m1 = h(h(0.1) * 37), h(h(0.07) * 11)
    assert got.float() == h(h(d1 * 13) - m1)


def test_ref_q6k_rounds_the_integer_product():
    raw = torch.zeros(1, 1, BLOCK[Q6K], dtype=torch.uint8)
    raw[0, 0, 208:210] = _f16_bytes(0.013)  # d
    raw[0, 0, 192] = 127  # scale of columns 0..15
    raw[0, 0, 0] = 1  # low nibble 1, high bits 0: q - 32 = -31
    got = _mod().dequantize_ref(raw, Q6K)[0, 0, 0]
    prod = torch.tensor(127.0 * -31).half().float()
    assert prod == -3936  # fp16 has no -3937
    want = (torch.tensor(0.013).half().float() * prod).half()
    assert got == want


def test_dequantize_rejects_bad_planes():
    mod = _mod()
    with pytest.raises(ValueError):
        mod.dequantize(torch.zeros(2, 10, dtype=torch.uint8), Q4K, 32, 256)
    with pytest.raises(ValueError):
        mod.dequantize(torch.zeros(2, 32 * 144, dtype=torch.int8), Q4K, 32, 256)
    with pytest.raises(ValueError):
        mod.dequantize(torch.zeros(2, 32 * 144, dtype=torch.uint8), 8, 32, 256)


def test_can_run_needs_cuda():
    assert not _mod().can_run(torch.zeros(1))


def test_kernel_compiles_for_sm70():
    reason = aot.skip_reason()
    if reason is not None:
        pytest.skip(reason)
    mod = _mod()
    for q6 in (False, True):
        args = {
            "planes_ptr": "*u8", "out_ptr": "*fp16", "plane_stride": "i64",
            "n": "i32", "K": "i32", "NB": "i32", "Q6": q6,
        }  # fmt: skip
        ptx = aot.compile_ptx(
            mod._dequant_kernel, args, num_warps=4, enable_fp_fusion=False
        )
        assert ".target sm_70" in ptx
        assert aot.banned_in(ptx) == []
        assert "fma" not in ptx
