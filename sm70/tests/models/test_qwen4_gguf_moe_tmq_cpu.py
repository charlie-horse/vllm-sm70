# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF MoE TMQ route on CPU (models/qwen4_gguf/moe_tmq.py).

gguf_planes, gguf_planes_triton and gguf_tmq are replaced by fakes: planes
are the raw bytes reversed (same sizes as the real layout), the ops
dequantize the raw bytes with gguf-py and round like the kernels do, and
the plane dequantize is gguf-py on the unreversed bytes, rounded to fp16.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

gguf = pytest.importorskip("gguf")
pytest.importorskip("vllm_gguf_plugin")

from vllm_gguf_plugin.quantization import fused_moe

from vllm_sm70.models.qwen4_gguf import moe_tmq, plugin_compat

Q4K, Q6K, Q8_0 = 12, 14, 8
BLOCK = {Q4K: 144, Q6K: 210}
E, I, H, TOP_K = 4, 256, 256, 3


# --- fakes -------------------------------------------------------------------


def _plane_bytes(gtype, n, k):
    return n * (k // 256) * BLOCK[gtype]


def _pack(raw, gtype):
    return raw.reshape(raw.shape[0], -1).flip(-1).contiguous()


def _unpack(planes, gtype, n, k):
    assert planes.shape[1] == _plane_bytes(gtype, n, k)
    return planes.flip(-1).reshape(planes.shape[0], n, k // 256 * BLOCK[gtype])


def _dequant(raw, gtype):
    """fp32 [E, n, k] of raw GGUF rows [E, n, bytes]."""
    e, n, nb = raw.shape
    flat = raw.reshape(e * n, nb).contiguous().numpy()
    w = gguf.quants.dequantize(flat, gguf.GGMLQuantizationType(gtype))
    return torch.from_numpy(w.reshape(e, n, -1).copy()).float()


class FakeDequant:
    def __init__(self):
        self.ok = True
        self.calls = []

    def can_run(self, x):
        return self.ok

    def dequantize(self, planes, gtype, n, k):
        self.calls.append((planes.shape[0], gtype, n, k))
        return _dequant(_unpack(planes, gtype, n, k), gtype).half()


def _plugin_dequantize(qweight, qweight_type, dtype):
    return _dequant(qweight, qweight_type).to(dtype)


class FakeOps:
    MAX_TOKENS = 8

    def __init__(self, ok=True):
        self.ok = ok
        self.calls = []

    def has_ops(self):
        return self.ok

    def moe_gate_up_out(self, hidden, x, ids, w13, gtype, n):
        self.calls.append(("gate_up", x.shape[0], ids.clone(), None))
        assert ids.dtype == torch.int32 and ids.is_contiguous()
        assert x.shape[0] <= self.MAX_TOKENS and hidden.dtype == torch.float16
        k = x.shape[1]
        p1 = _plane_bytes(gtype, n, k)
        raw = _unpack(w13.reshape(-1, p1), gtype, n, k).reshape(w13.shape[0], 2 * n, -1)
        w = _dequant(raw, gtype)
        for m in range(x.shape[0]):
            for j in range(ids.shape[1]):
                gate, up = (w[int(ids[m, j])] @ x[m].float()).half().float().chunk(2)
                act = torch.nn.functional.silu(gate).half().float()
                hidden[m, j] = (act * up).half()

    def moe_down_out(self, out, hidden, ids, weights, w2, gtype):
        self.calls.append(("down", out.shape[0], ids.clone(), weights.clone()))
        assert weights.dtype == torch.float32 and weights.is_contiguous()
        n, h = hidden.shape[2], out.shape[1]
        w = _dequant(_unpack(w2, gtype, h, n), gtype)
        for m in range(out.shape[0]):
            acc = torch.zeros(h)
            for j in range(ids.shape[1]):
                y = (w[int(ids[m, j])] @ hidden[m, j].float()).half().float()
                acc += y * weights[m, j]
            out[m] = acc.half()


@pytest.fixture
def fakes(monkeypatch):
    import vllm_sm70.ops
    import vllm_sm70.quant

    planes = types.ModuleType("vllm_sm70.quant.gguf_planes")
    planes.PLANE_TYPES = frozenset({Q4K, Q6K})
    planes.BLOCK_BYTES = dict(BLOCK)
    planes.plane_bytes = _plane_bytes
    planes.pack_planes = _pack
    planes.unpack_planes = _unpack
    ops = FakeOps()
    ops.dequant = FakeDequant()
    monkeypatch.setitem(sys.modules, planes.__name__, planes)
    monkeypatch.setitem(
        sys.modules, "vllm_sm70.quant.gguf_planes_triton", ops.dequant
    )
    monkeypatch.setattr(
        vllm_sm70.quant, "gguf_planes_triton", ops.dequant, raising=False
    )
    monkeypatch.setitem(sys.modules, "vllm_sm70.ops.gguf_tmq", ops)
    monkeypatch.setattr(vllm_sm70.quant, "gguf_planes", planes, raising=False)
    monkeypatch.setattr(vllm_sm70.ops, "gguf_tmq", ops, raising=False)
    monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_TMQ", raising=False)
    for name in ("DEQUANT", "MID_ROWS", "PLANE_DEQUANT"):
        monkeypatch.delenv(f"VLLM_SM70_QWEN4_GGUF_{name}", raising=False)
    return ops


@pytest.fixture
def plugin(monkeypatch, fakes):
    """The plugin's MoE method with a recording apply, patched."""
    seen = []

    def plain_apply(self, layer, x, topk_weights, topk_ids, *args, **kw):
        seen.append(
            {
                "w13": layer.w13_qweight.clone(),
                "w2": layer.w2_qweight.clone(),
                "ids": topk_ids.clone(),
                "weights": topk_weights.clone(),
            }
        )
        return torch.zeros_like(x)

    method = fused_moe.GGUFMoEMethod
    monkeypatch.setattr(method, "apply", plain_apply)
    monkeypatch.setattr(method, "process_weights_after_loading", lambda s, l: None)
    plugin_compat.patch()
    plugin_compat.patch()
    return types.SimpleNamespace(method=method, seen=seen, ops=fakes)


# --- layers ------------------------------------------------------------------


def _blocks(g, rows, nblocks, gtype):
    """Random GGUF blocks with small, finite fp16 scales."""
    b = torch.randint(0, 256, (rows, nblocks, BLOCK[gtype]), generator=g)
    b = b.to(torch.uint8)
    d = (torch.rand(rows, nblocks, 2, generator=g) * 2e-3 + 1e-3).half()
    d = d.view(torch.uint8).reshape(rows, nblocks, 4)
    if gtype == Q4K:
        b[..., 0:4] = d
    else:
        b[..., 208:210] = d[..., 0:2]
    return b.reshape(rows, nblocks * BLOCK[gtype])


def _layer(t1=Q4K, t2=Q6K, activation="silu", on_input=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    layer = torch.nn.Module()
    b1, b2 = (t if t in BLOCK else Q4K for t in (t1, t2))  # Q8_0: any bytes
    w13 = torch.stack([_blocks(g, 2 * I, H // 256, b1) for _ in range(E)])
    w2 = torch.stack([_blocks(g, H, I // 256, b2) for _ in range(E)])
    layer.w13_qweight = torch.nn.Parameter(w13, requires_grad=False)
    layer.w2_qweight = torch.nn.Parameter(w2, requires_grad=False)
    layer.w13_qweight_type = types.SimpleNamespace(weight_type=t1)
    layer.w2_qweight_type = types.SimpleNamespace(weight_type=t2)
    layer.activation = types.SimpleNamespace(value=activation)
    layer.apply_router_weight_on_input = on_input
    return layer, w13.clone(), w2.clone()


def _load(plugin, layer):
    plugin.method.process_weights_after_loading(None, layer)


def _route(m, seed=1, pad_rows=()):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(m, H, generator=g) * 0.5).half()
    ids = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(m)])
    weights = torch.rand(m, TOP_K, generator=g)
    for r in pad_rows:
        ids[r] = -1
    return x, weights, ids.to(torch.int32)


# --- tests -------------------------------------------------------------------


@pytest.mark.parametrize("t2", [Q4K, Q6K])
def test_load_repacks_experts_into_planes(plugin, t2):
    layer, w13, w2 = _layer(t2=t2)
    _load(plugin, layer)
    meta = layer._sm70_tmq
    p1, p2 = _plane_bytes(Q4K, I, H), _plane_bytes(t2, H, I)
    assert (meta.type13, meta.type2, meta.n, meta.k, meta.h) == (Q4K, t2, I, H, H)
    assert (meta.p1, meta.p2) == (p1, p2)
    assert layer.w13_qweight.shape == (E, 2 * p1)
    assert layer.w2_qweight.shape == (E, p2)
    assert isinstance(layer.w13_qweight, torch.nn.Parameter)
    gate, up = _pack(w13[:, :I], Q4K), _pack(w13[:, I:], Q4K)
    assert torch.equal(layer.w13_qweight, torch.cat([gate, up], dim=1))
    assert torch.equal(layer.w2_qweight, _pack(w2, t2))
    _load(plugin, layer)  # a second pass changes nothing
    assert torch.equal(layer.w2_qweight, _pack(w2, t2))


def test_repack_works_in_chunks_in_place(plugin, monkeypatch):
    monkeypatch.setattr(moe_tmq, "CONVERT_EXPERTS", 3)
    layer, w13, _ = _layer()
    storage = layer.w13_qweight.data.untyped_storage().data_ptr()
    _load(plugin, layer)
    assert layer.w13_qweight.untyped_storage().data_ptr() == storage
    gate, up = _pack(w13[:, :I], Q4K), _pack(w13[:, I:], Q4K)
    assert torch.equal(layer.w13_qweight, torch.cat([gate, up], dim=1))


@pytest.mark.parametrize(
    "case", ["switch_off", "q8_0_w13", "q8_0_w2", "no_ops", "gelu", "on_input"]
)
def test_load_leaves_raw_bytes(plugin, monkeypatch, case):
    kw = {
        "q8_0_w13": {"t1": Q8_0},
        "q8_0_w2": {"t2": Q8_0},
        "gelu": {"activation": "gelu"},
        "on_input": {"on_input": True},
    }.get(case, {})
    if case == "switch_off":
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_TMQ", "0")
    if case == "no_ops":
        plugin.ops.ok = False
    layer, w13, w2 = _layer(**kw)
    _load(plugin, layer)
    assert getattr(layer, "_sm70_tmq", None) is None
    assert torch.equal(layer.w13_qweight, w13) and torch.equal(layer.w2_qweight, w2)
    x, weights, ids = _route(4)
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert len(plugin.seen) == 1 and not plugin.ops.calls
    assert torch.equal(plugin.seen[0]["w13"], w13)


def test_short_batches_run_tmq_in_chunks(plugin):
    layer, *_ = _layer()
    _load(plugin, layer)
    x, weights, ids = _route(20, pad_rows=(18, 19))
    out = plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert out.shape == (20, H) and out.dtype == torch.float16
    assert not plugin.seen
    calls = plugin.ops.calls
    assert [(c[0], c[1]) for c in calls] == [
        ("gate_up", 8),
        ("down", 8),
        ("gate_up", 8),
        ("down", 8),
        ("gate_up", 4),
        ("down", 4),
    ]
    got_ids = torch.cat([c[2] for c in calls if c[0] == "down"])
    got_w = torch.cat([c[3] for c in calls if c[0] == "down"])
    assert got_ids[:18].tolist() == ids[:18].tolist()
    assert got_ids[18:].eq(0).all() and got_w[18:].eq(0).all()
    torch.testing.assert_close(got_w[:18], weights[:18])


def test_rows_at_the_limit_stay_on_tmq(plugin):
    layer, *_ = _layer()
    _load(plugin, layer)
    x, weights, ids = _route(moe_tmq.MAX_ROWS)
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert not plugin.seen and len(plugin.ops.calls) == 8


@pytest.mark.parametrize("case", ["mid_off", "no_triton", "plane_off", "dequant_off"])
def test_long_batches_run_the_plugin_on_raw_bytes(plugin, monkeypatch, case):
    rows = moe_tmq.MAX_ROWS + 1 if case == "mid_off" else moe_tmq.MID_ROWS + 1
    if case == "mid_off":
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_MID_ROWS", "0")
    if case == "no_triton":
        plugin.ops.dequant.ok = False
    if case == "plane_off":
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_PLANE_DEQUANT", "0")
    if case == "dequant_off":
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_DEQUANT", "0")
    layer, w13, w2 = _layer()
    _load(plugin, layer)
    planes13, planes2 = layer.w13_qweight.clone(), layer.w2_qweight.clone()
    x, weights, ids = _route(rows, pad_rows=(0,))
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert not plugin.ops.calls and not plugin.ops.dequant.calls
    assert len(plugin.seen) == 1
    seen = plugin.seen[0]
    assert torch.equal(seen["w13"], w13) and torch.equal(seen["w2"], w2)
    assert seen["ids"][0].eq(0).all() and seen["weights"][0].eq(0).all()
    assert torch.equal(layer.w13_qweight, planes13)
    assert torch.equal(layer.w2_qweight, planes2)
    assert layer._sm70_tmq.p1 == planes13.shape[1] // 2


def test_very_long_batches_reach_the_dequant_gemm(plugin, monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_MID_ROWS", "0")
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_PLANE_DEQUANT", "0")
    layer, w13, w2 = _layer()
    _load(plugin, layer)
    got = {}

    def gemm(x, w1, w2_, topk_weights, topk_ids, t1, t2):
        got.update(w1=w1.clone(), w2=w2_.clone(), types=(t1, t2))
        return torch.zeros_like(x)

    monkeypatch.setattr(plugin_compat, "MOE_DEQUANT_ROWS", 40)
    monkeypatch.setattr(plugin_compat, "moe_dequant_gemm", gemm)
    x, weights, ids = _route(40)
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert torch.equal(got["w1"], w13) and torch.equal(got["w2"], w2)
    assert got["types"] == (Q4K, Q6K) and not plugin.seen


@pytest.mark.parametrize("rows", [moe_tmq.MAX_ROWS + 1, moe_tmq.MID_ROWS])
def test_mid_batches_run_tmq_in_slices(plugin, rows):
    layer, *_ = _layer()
    _load(plugin, layer)
    x, weights, ids = _route(rows, pad_rows=(1,))
    out = plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert out.shape == (rows, H) and not plugin.seen
    calls = plugin.ops.calls
    assert len(calls) == 2 * -(-rows // FakeOps.MAX_TOKENS)
    got_ids = torch.cat([c[2] for c in calls if c[0] == "down"])
    assert got_ids[1].eq(0).all()
    assert torch.equal(got_ids[2:], ids[2:])


def test_mid_batch_rows_do_not_depend_on_the_batch(plugin):
    layer, *_ = _layer(seed=5)
    _load(plugin, layer)
    x, weights, ids = _route(40, seed=6)
    whole = plugin.method.apply(None, layer, x, weights, ids, None, None)
    parts = [
        plugin.method.apply(None, layer, x[r : r + 8], weights[r : r + 8],
                            ids[r : r + 8], None, None)
        for r in range(0, 40, 8)
    ]  # fmt: skip
    assert torch.equal(whole, torch.cat(parts))


def _today(plugin, monkeypatch, layer, x, weights, ids):
    """Output of the raw-bytes path: plugin_compat's dequant GEMM."""
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_PLANE_DEQUANT", "0")
    monkeypatch.setattr(plugin_compat, "MOE_DEQUANT_ROWS", 1)
    try:
        return plugin.method.apply(None, layer, x, weights, ids, None, None)
    finally:
        monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_PLANE_DEQUANT")


@pytest.mark.parametrize("t2", [Q4K, Q6K])
def test_long_batches_dequantize_the_planes(plugin, monkeypatch, t2):
    monkeypatch.setattr(plugin_compat, "_dequantize", _plugin_dequantize)
    monkeypatch.setattr(plugin_compat, "MOE_EXPERT_GROUP", 2)
    layer, *_ = _layer(t2=t2, seed=7)
    _load(plugin, layer)
    rows = moe_tmq.MID_ROWS + 3
    x, weights, ids = _route(rows, seed=8, pad_rows=(0, 5))
    got = plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert not plugin.seen and not plugin.ops.calls
    assert plugin.ops.dequant.calls == [
        (4, Q4K, I, H), (2, t2, H, I), (4, Q4K, I, H), (2, t2, H, I),
    ]  # fmt: skip
    want = _today(plugin, monkeypatch, layer, x, weights, ids)
    assert got.dtype == torch.float16 and torch.equal(got, want)


def test_long_batches_dequantize_only_used_groups(plugin, monkeypatch):
    monkeypatch.setattr(plugin_compat, "MOE_EXPERT_GROUP", 2)
    layer, *_ = _layer()
    _load(plugin, layer)
    rows = moe_tmq.MID_ROWS + 1
    x, weights, _ = _route(rows)
    ids = torch.tensor([[3, 2, 3]] * rows, dtype=torch.int32)
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert plugin.ops.dequant.calls == [(4, Q4K, I, H), (2, Q6K, H, I)]
    plugin.ops.dequant.calls.clear()
    ids[0] = -1  # padding goes to expert 0, in the first group
    plugin.method.apply(None, layer, x, weights, ids, None, None)
    assert len(plugin.ops.dequant.calls) == 4


@pytest.mark.parametrize("t2", [Q4K, Q6K])
def test_tmq_output_matches_dense_reference(plugin, t2):
    layer, w13, w2 = _layer(t2=t2, seed=3)
    _load(plugin, layer)
    x, weights, ids = _route(11, seed=4, pad_rows=(10,))
    got = plugin.method.apply(None, layer, x, weights, ids, None, None).float()
    d1, d2 = _dequant(w13, Q4K), _dequant(w2, t2)
    want = torch.zeros(11, H)
    for m in range(10):
        for j in range(TOP_K):
            e = int(ids[m, j])
            gate, up = (d1[e] @ x[m].float()).chunk(2)
            y = d2[e] @ (torch.nn.functional.silu(gate) * up)
            want[m] += weights[m, j] * y
    scale = want.abs().max().item()
    assert scale > 0
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * scale)


def test_patch_is_idempotent(plugin):
    apply = plugin.method.apply
    process = plugin.method.process_weights_after_loading
    plugin_compat.patch()
    assert plugin.method.apply is apply
    assert plugin.method.process_weights_after_loading is process
    assert apply._sm70_tmq and apply._sm70_skip_padding and apply._sm70_dequant


def test_switch_off_patches_nothing(monkeypatch, fakes):
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_TMQ", "0")
    method = fused_moe.GGUFMoEMethod
    plain = lambda self, layer, x, w, ids, *a: x
    process = lambda self, layer: None
    monkeypatch.setattr(method, "apply", plain)
    monkeypatch.setattr(method, "process_weights_after_loading", process)
    plugin_compat.patch()
    assert method.process_weights_after_loading is process
    assert not getattr(method.apply, "_sm70_tmq", False)
