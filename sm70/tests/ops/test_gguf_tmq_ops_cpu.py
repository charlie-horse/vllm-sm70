# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the GGUF decode op wrappers (vllm_sm70/ops/gguf_tmq.py).

- The op schemas in csrc/turbomind/ops/gguf_tmq_{moe,dense}_sm70.cu match
  the wrapper calls, DOWN_WARPS equals the kernel's kDownWarps and the
  dense limits equal the kernel's.
- The wrappers reject bad arguments with ValueError before any op call.
- With the schemas defined from source (no built _sm70_C), the fakes accept
  meta tensors and return None, and the down and dense workspaces have the
  sizes the C++ ops check.
"""

from __future__ import annotations

import importlib
import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _schemas import sm70_schemas  # noqa: E402

torch = pytest.importorskip("torch")

OPS = pathlib.Path(__file__).resolve().parents[2] / "csrc/turbomind/ops"
CU = OPS / "gguf_tmq_moe_sm70.cu"
DENSE_CU = OPS / "gguf_tmq_dense_sm70.cu"
E, K, N, H, TOP_K = 16, 2048, 256, 2048, 8


@pytest.fixture(scope="module")
def tmq():
    """gguf_tmq with its fakes registered (against stub schemas if needed)."""
    from vllm_sm70.ops import gguf_tmq as _probe  # noqa: F401

    lib = None
    names = (
        "gguf_tmq_moe_gate_up_sm70_out",
        "gguf_tmq_moe_down_sm70_out",
        "gguf_tmq_dense_sm70_out",
    )
    if not all(hasattr(torch.ops._sm70_C, n) for n in names):
        try:
            lib = torch.library.Library("_sm70_C", "DEF")
        except RuntimeError:
            lib = torch.library.Library("_sm70_C", "FRAGMENT")
        for name in names:
            if not hasattr(torch.ops._sm70_C, name):
                lib.define(sm70_schemas(area="turbomind")[name])
    import vllm_sm70.ops.gguf_tmq as mod

    mod = importlib.reload(mod)
    yield mod
    if lib is not None:
        lib._destroy()


def _meta(*shape, dtype):
    return torch.empty(*shape, dtype=dtype, device="meta")


def _args(tmq, m=4, gtype=12, n=N):
    p1 = tmq.plane_bytes(12, n, K)
    p2 = tmq.plane_bytes(gtype, H, n)
    return {
        "x": _meta(m, K, dtype=torch.float16),
        "ids": _meta(m, TOP_K, dtype=torch.int32),
        "hidden": _meta(m, TOP_K, n, dtype=torch.float16),
        "w13": _meta(E, 2 * p1, dtype=torch.uint8),
        "w2": _meta(E, p2, dtype=torch.uint8),
        "out": _meta(m, H, dtype=torch.float16),
        "weights": _meta(m, TOP_K, dtype=torch.float32),
    }


def test_schemas_match_wrappers():
    schemas = sm70_schemas(area="turbomind")
    assert schemas["gguf_tmq_moe_gate_up_sm70_out"] == (
        "gguf_tmq_moe_gate_up_sm70_out(Tensor(a!) hidden, Tensor x, "
        "Tensor ids, Tensor w13, int gtype, int n) -> ()"
    )
    assert schemas["gguf_tmq_moe_down_sm70_out"] == (
        "gguf_tmq_moe_down_sm70_out(Tensor(a!) out, Tensor hidden, "
        "Tensor ids, Tensor weights, Tensor w2, int gtype, Tensor(b!) ws, "
        "Tensor(c!) cnt) -> ()"
    )
    assert schemas["gguf_tmq_dense_sm70_out"] == (
        "gguf_tmq_dense_sm70_out(Tensor(a!) out, Tensor x, Tensor w, "
        "int gtype, int split, Tensor(b!) ws, Tensor(c!) cnt) -> ()"
    )


def test_down_warps_matches_kernel(tmq):
    m = re.search(r"constexpr int kDownWarps = (\d+);", CU.read_text())
    assert m and int(m.group(1)) == tmq.DOWN_WARPS
    assert tmq.MAX_TOKENS == 8


@pytest.mark.parametrize("m", [1, 3, 8])
def test_down_workspace_sizes(tmq, m):
    ws, cnt = tmq.down_workspace(m, TOP_K, H, "meta")
    chunks = -(-(m * TOP_K) // tmq.DOWN_WARPS)
    if chunks == 1:
        assert ws.numel() == 0 and cnt.numel() == 0
    else:
        assert ws.numel() == H // 32 * chunks * 256 and ws.dtype == torch.float32
        assert cnt.numel() == H // 32 and cnt.dtype == torch.int32


@pytest.mark.parametrize("gtype", [12, 14])
@pytest.mark.parametrize("m", [1, 8])
def test_fakes_accept_meta(tmq, gtype, m):
    a = _args(tmq, m=m, gtype=gtype)
    assert tmq.moe_gate_up_out(a["hidden"], a["x"], a["ids"], a["w13"], 12, N) is None
    assert (
        tmq.moe_down_out(a["out"], a["hidden"], a["ids"], a["weights"], a["w2"], gtype)
        is None
    )


def test_has_ops_and_missing_op(tmq, monkeypatch):
    assert tmq.has_ops()
    monkeypatch.setattr(tmq, "has_op", lambda name: False)
    assert not tmq.has_ops()
    a = _args(tmq)
    with pytest.raises(RuntimeError, match="not available"):
        tmq.moe_gate_up_out(a["hidden"], a["x"], a["ids"], a["w13"], 12, N)


def _gate_up_bad(tmq):
    a = _args(tmq)
    m9 = _args(tmq, m=9)
    yield "M", (m9["hidden"], m9["x"], m9["ids"], m9["w13"], 12, N)
    yield "GGUF type", (a["hidden"], a["x"], a["ids"], a["w13"], 13, N)
    yield "n must", (a["hidden"], a["x"], a["ids"], a["w13"], 12, 48)
    yield (
        "K must",
        (
            a["hidden"],
            _meta(4, K + 128, dtype=torch.float16),
            a["ids"],
            a["w13"],
            12,
            N,
        ),
    )
    yield (
        "ids must",
        (
            a["hidden"],
            a["x"],
            _meta(4, TOP_K, dtype=torch.int64),
            a["w13"],
            12,
            N,
        ),
    )
    yield (
        "hidden must",
        (
            _meta(4, TOP_K, N, dtype=torch.float32),
            a["x"],
            a["ids"],
            a["w13"],
            12,
            N,
        ),
    )
    yield "planes must", (a["hidden"], a["x"], a["ids"], a["w2"], 12, N)
    yield (
        "x must",
        (
            a["hidden"],
            _meta(4, K, dtype=torch.float32),
            a["ids"],
            a["w13"],
            12,
            N,
        ),
    )


def test_gate_up_rejects_bad_args(tmq):
    for match, args in _gate_up_bad(tmq):
        with pytest.raises(ValueError, match=match):
            tmq.moe_gate_up_out(*args)


def _down_bad(tmq):
    a = _args(tmq)
    m9 = _args(tmq, m=9)
    yield "M", (m9["out"], m9["hidden"], m9["ids"], m9["weights"], m9["w2"], 12)
    yield "GGUF type", (a["out"], a["hidden"], a["ids"], a["weights"], a["w2"], 8)
    yield "planes must", (a["out"], a["hidden"], a["ids"], a["weights"], a["w2"], 14)
    yield (
        "n must",
        (
            a["out"],
            _meta(4, TOP_K, 128, dtype=torch.float16),
            a["ids"],
            a["weights"],
            a["w2"],
            12,
        ),
    )
    yield (
        "weights must",
        (
            a["out"],
            a["hidden"],
            a["ids"],
            _meta(4, TOP_K, dtype=torch.float16),
            a["w2"],
            12,
        ),
    )
    yield (
        "H must",
        (
            _meta(4, H + 16, dtype=torch.float16),
            a["hidden"],
            a["ids"],
            a["weights"],
            a["w2"],
            12,
        ),
    )
    yield (
        "same M",
        (
            _meta(3, H, dtype=torch.float16),
            a["hidden"],
            a["ids"],
            a["weights"],
            a["w2"],
            12,
        ),
    )
    yield (
        "contiguous",
        (
            a["out"],
            _meta(4, N, TOP_K, dtype=torch.float16).transpose(1, 2),
            a["ids"],
            a["weights"],
            a["w2"],
            12,
        ),
    )


def test_down_rejects_bad_args(tmq):
    for match, args in _down_bad(tmq):
        with pytest.raises(ValueError, match=match):
            tmq.moe_down_out(*args)


# --- dense ---------------------------------------------------------------------


def test_dense_limits_match_kernel(tmq):
    m = re.search(
        r"constexpr int kDenseMaxRows = (\d+), kDenseMaxSplit = (\d+);",
        DENSE_CU.read_text(),
    )
    assert m and int(m.group(1)) == tmq.MAX_TOKENS
    assert int(m.group(2)) == tmq.DENSE_MAX_SPLIT


@pytest.mark.parametrize(
    "n,k,want",
    [
        (2048, 4096, 5),  # 32 CTAs -> 5 slices
        (512, 2048, 4),  # 8 CTAs, capped at k // 512
        (16384, 2048, 1),  # 256 CTAs
        (96, 8192, 8),  # n % 64 != 0: 3 one-tile CTAs, capped at 8
        (256, 256, 1),  # k // 512 == 0 -> 1
    ],
)
def test_dense_split(tmq, n, k, want):
    assert tmq.dense_split(n, k) == want


@pytest.mark.parametrize("split", [1, 3, 8])
def test_dense_workspace_sizes(tmq, split):
    ws, cnt = tmq.dense_workspace(512, split, "meta")
    if split == 1:
        assert ws.numel() == 0 and cnt.numel() == 0
    else:
        assert ws.numel() == 512 * split * 8 and ws.dtype == torch.float32
        assert cnt.numel() == 512 // 32 and cnt.dtype == torch.int32


def _dense(tmq, m=4, n=N, k=K, gtype=12):
    return (
        _meta(m, n, dtype=torch.float16),
        _meta(m, k, dtype=torch.float16),
        _meta(tmq.plane_bytes(gtype, n, k), dtype=torch.uint8),
    )


@pytest.mark.parametrize("gtype", [12, 14])
@pytest.mark.parametrize("m", [1, 8])
def test_dense_fake_accepts_meta(tmq, gtype, m):
    out, x, w = _dense(tmq, m=m, gtype=gtype)
    assert tmq.dense_out(out, x, w, gtype) is None
    wide = _meta(m, 3 * N, dtype=torch.float16)
    assert tmq.dense_out(wide[:, N : 2 * N], x, w, gtype, split=2) is None


def test_dense_rejects_bad_args(tmq):
    out, x, w = _dense(tmq)
    out9, x9, _ = _dense(tmq, m=9)
    cases = [
        ("M must", (out9, x9, w, 12)),
        ("x must", (out, x.float(), w, 12)),
        ("K must", (out, _meta(4, K + 128, dtype=torch.float16), w, 12)),
        ("out must", (_meta(3, N, dtype=torch.float16), x, w, 12)),
        ("n must", (_meta(4, N + 16, dtype=torch.float16), x, w, 12)),
        ("GGUF type", (out, x, w, 13)),
        ("planes must", (out, x, w, 14)),
        ("out columns", (_meta(N, 4, dtype=torch.float16).t(), x, w, 12)),
    ]
    for match, args in cases:
        with pytest.raises(ValueError, match=match):
            tmq.dense_out(*args)
    with pytest.raises(ValueError, match="bad split"):
        tmq.dense_out(out, x, w, 12, split=K // 128 + 1)


def test_dense_missing_op(tmq, monkeypatch):
    assert tmq.has_dense_op()
    monkeypatch.setattr(tmq, "has_op", lambda name: False)
    assert not tmq.has_dense_op()
    out, x, w = _dense(tmq)
    with pytest.raises(RuntimeError, match="not available"):
        tmq.dense_out(out, x, w, 12)
