# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF dense TMQ route on CPU (models/qwen4_gguf/dense_tmq.py).

gguf_planes and gguf_tmq are replaced by fakes: planes are the raw bytes
reversed (same sizes as the real layout), and the dense op dequantizes the
raw bytes with gguf-py. The plugin's own linear apply runs on CPU with its
matmul op replaced by the same gguf-py reference.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch

gguf = pytest.importorskip("gguf")
pytest.importorskip("vllm_gguf_plugin")

from vllm_gguf_plugin import quantization
from vllm_gguf_plugin.quantization import linear
from vllm_gguf_plugin.quantization.vocal_embeds import GGUFEmbeddingMethod

from vllm_sm70.models.qwen4_gguf import dense_tmq, plugin_compat

Q4K, Q6K, Q8_0 = 12, 14, 8
BLOCK = {Q4K: 144, Q6K: 210, Q8_0: 34}
K = 512


# --- fakes -------------------------------------------------------------------


def _plane_bytes(gtype, n, k):
    return n * (k // 256) * BLOCK[gtype]


def _pack(raw, gtype):
    return raw.reshape(raw.shape[0], -1).flip(-1).contiguous()


def _unpack(planes, gtype, n, k):
    assert planes.shape[1] == _plane_bytes(gtype, n, k)
    return planes.flip(-1).reshape(planes.shape[0], n, k // 256 * BLOCK[gtype])


def _dequant(raw, gtype):
    """fp32 [n, k] of raw GGUF rows [n, bytes]."""
    w = gguf.quants.dequantize(
        raw.contiguous().numpy(), gguf.GGMLQuantizationType(gtype)
    )
    return torch.from_numpy(w.copy()).float()


def _matmul(x, raw, gtype):
    return (x.float() @ _dequant(raw, gtype).T).half()


class FakeOps:
    MAX_TOKENS = 8

    def __init__(self):
        self.ok = True
        self.calls = []

    def has_dense_op(self):
        return self.ok

    def dense_out(self, out, x, w, gtype, split=0):
        m, k = x.shape
        n = out.shape[1]
        self.calls.append((m, n, gtype))
        assert m <= self.MAX_TOKENS and w.is_contiguous()
        out.copy_(_matmul(x, _unpack(w.view(1, -1), gtype, n, k)[0], gtype))


@pytest.fixture
def fakes(monkeypatch):
    import vllm_sm70.ops
    import vllm_sm70.quant

    planes = types.ModuleType("vllm_sm70.quant.gguf_planes")
    planes.PLANE_TYPES = frozenset({Q4K, Q6K})
    planes.BLOCK_BYTES = {Q4K: 144, Q6K: 210}
    planes.plane_bytes = _plane_bytes
    planes.pack_planes = _pack
    planes.unpack_planes = _unpack
    ops = FakeOps()
    monkeypatch.setitem(sys.modules, planes.__name__, planes)
    monkeypatch.setitem(sys.modules, "vllm_sm70.ops.gguf_tmq", ops)
    monkeypatch.setattr(vllm_sm70.quant, "gguf_planes", planes, raising=False)
    monkeypatch.setattr(vllm_sm70.ops, "gguf_tmq", ops, raising=False)
    monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_TMQ_DENSE", raising=False)
    return ops


@pytest.fixture
def plugin(monkeypatch, fakes):
    """The plugin's linear method, weight processing a no-op, matmul op on
    gguf-py, patched. The plugin's apply itself is the real one."""
    method = linear.GGUFLinearMethod
    seen = []

    def matmul(x, qweight, qweight_type):
        seen.append((x.shape[0], qweight.clone(), int(qweight_type)))
        return _matmul(x, qweight, qweight_type)

    monkeypatch.setattr(method, "apply", method.apply)
    monkeypatch.setattr(method, "process_weights_after_loading", lambda s, l: None)
    monkeypatch.setattr(
        quantization, "fused_mul_mat_gguf", quantization.fused_mul_mat_gguf
    )
    plugin_compat.patch()
    plugin_compat.patch()
    monkeypatch.setattr(quantization, "fused_mul_mat_gguf", matmul)
    return types.SimpleNamespace(method=method, seen=seen, ops=fakes)


# --- layers ------------------------------------------------------------------


def _blocks(g, rows, k, gtype):
    """Random GGUF rows [rows, k / 256 * block] with small fp16 scales."""
    nb = k // (32 if gtype == Q8_0 else 256)
    b = torch.randint(0, 256, (rows, nb, BLOCK[gtype]), generator=g).to(torch.uint8)
    d = (torch.rand(rows, nb, 2, generator=g) * 2e-3 + 1e-3).half()
    d = d.view(torch.uint8).reshape(rows, nb, 4)
    if gtype == Q4K:
        b[..., 0:4] = d
    elif gtype == Q6K:
        b[..., 208:210] = d[..., 0:2]
    else:
        b[..., 0:2] = d[..., 0:2]
    return b.reshape(rows, nb * BLOCK[gtype])


def _layer(n=96, gtype=Q4K, seed=0):
    """A plain linear layer: one GGUF tensor [n, bytes]."""
    g = torch.Generator().manual_seed(seed)
    raw = _blocks(g, n, K, gtype)
    layer = torch.nn.Module()
    layer.qweight = torch.nn.Parameter(raw.clone(), requires_grad=False)
    layer.qweight.shard_id = []
    layer.qweight_type = types.SimpleNamespace(weight_type=gtype, shard_weight_type={})
    return layer, raw


def _qkv(types_=(Q4K, Q4K, Q6K), rows=(128, 64, 64), seed=0):
    """A merged q/k/v layer as the plugin pads it: rows of each shard in
    order, zero bytes past a shard's width."""
    g = torch.Generator().manual_seed(seed)
    parts = [_blocks(g, r, K, t) for r, t in zip(rows, types_)]
    width = max(p.shape[1] for p in parts)
    padded = torch.zeros(sum(rows), width, dtype=torch.uint8)
    offsets, row = {}, 0
    for idx, p in zip("qkv", parts):
        padded[row : row + p.shape[0], : p.shape[1]] = p
        offsets[idx] = (row, row + p.shape[0], p.shape[1])
        row += p.shape[0]
    layer = torch.nn.Module()
    layer.qweight = torch.nn.Parameter(padded.clone(), requires_grad=False)
    layer.qweight.shard_id = ["q", "k", "v"]
    layer.qweight.shard_offset_map = offsets
    layer.qweight.shard_id_map = {"q": 0, "k": 1, "v": 2}
    layer.qweight_type = types.SimpleNamespace(
        weight_type=types_[0], shard_weight_type=dict(zip("qkv", types_))
    )
    return layer, parts


def _load(plugin, layer, method=None):
    plugin.method.process_weights_after_loading(method or plugin.method(None), layer)


def _x(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(m, K, generator=g) * 0.5).half()


def _close(got, want):
    """Equal up to fp16 rounding of fp32 sums taken in another order."""
    scale = want.float().abs().max().item()
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3 * scale)


def _apply(plugin, layer, x, bias=None):
    return plugin.method.apply(plugin.method(None), layer, x, bias)


# --- tests -------------------------------------------------------------------


@pytest.mark.parametrize("gtype", [Q4K, Q6K])
def test_load_repacks_a_plain_layer(plugin, gtype):
    layer, raw = _layer(gtype=gtype)
    _load(plugin, layer)
    meta = layer._sm70_tmq_dense
    assert [(s.gtype, s.row, s.n, s.k) for s in meta.segments] == [(gtype, 0, 96, K)]
    assert (meta.n, meta.width) == (96, raw.shape[1])
    assert isinstance(layer.qweight, torch.nn.Parameter)
    assert torch.equal(layer.qweight, _pack(raw[None], gtype)[0])
    _load(plugin, layer)  # a second pass changes nothing
    assert torch.equal(layer.qweight, _pack(raw[None], gtype)[0])


def test_load_merges_shards_of_one_type(plugin):
    layer, (q, k, v) = _qkv()
    _load(plugin, layer)
    segs = layer._sm70_tmq_dense.segments
    assert [(s.gtype, s.row, s.n) for s in segs] == [(Q4K, 0, 192), (Q6K, 192, 64)]
    qk = _pack(torch.cat([q, k])[None], Q4K)[0]
    assert segs[1].off == qk.numel()
    want = torch.cat([qk, _pack(v[None], Q6K)[0]])
    assert torch.equal(layer.qweight, want)
    assert layer.qweight.shard_offset_map["v"] == (192, 256, v.shape[1])


@pytest.mark.parametrize(
    "case", ["switch_off", "no_op", "q8_0", "q8_0_shard", "rows", "embedding"]
)
def test_load_leaves_raw_bytes(plugin, monkeypatch, case):
    if case == "switch_off":
        monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_TMQ_DENSE", "0")
    if case == "no_op":
        plugin.ops.ok = False
    if case == "q8_0_shard":
        layer, _ = _qkv(types_=(Q4K, Q4K, Q8_0))
        raw = layer.qweight.data.clone()
    else:
        kw = {"q8_0": {"gtype": Q8_0}, "rows": {"n": 80}}.get(case, {})
        layer, raw = _layer(**kw)
    method = GGUFEmbeddingMethod(None) if case == "embedding" else None
    _load(plugin, layer, method)
    assert getattr(layer, "_sm70_tmq_dense", None) is None
    assert torch.equal(layer.qweight, raw)
    _apply(plugin, layer, _x(4))
    assert plugin.seen and not plugin.ops.calls


@pytest.mark.parametrize("merged", [False, True])
def test_repack_reuses_the_raw_memory(plugin, merged):
    layer, _ = _qkv() if merged else _layer()
    storage = layer.qweight.data.untyped_storage().data_ptr()
    _load(plugin, layer)
    assert layer.qweight.untyped_storage().data_ptr() == storage


def test_short_batches_run_tmq_in_chunks(plugin):
    layer, (q, k, v) = _qkv()
    _load(plugin, layer)
    x = _x(20)
    out = _apply(plugin, layer, x)
    assert not plugin.seen
    assert plugin.ops.calls == [
        (8, 192, Q4K), (8, 64, Q6K),
        (8, 192, Q4K), (8, 64, Q6K),
        (4, 192, Q4K), (4, 64, Q6K),
    ]  # fmt: skip
    want = torch.cat([_matmul(x, torch.cat([q, k]), Q4K), _matmul(x, v, Q6K)], 1)
    _close(out, want)


def test_rows_at_the_limit_stay_on_tmq(plugin):
    layer, _ = _layer()
    _load(plugin, layer)
    _apply(plugin, layer, _x(dense_tmq.MAX_ROWS))
    assert not plugin.seen and len(plugin.ops.calls) == 4


@pytest.mark.parametrize("merged", [False, True])
def test_long_batches_run_the_plugin_on_raw_bytes(plugin, merged):
    layer, parts = _qkv() if merged else _layer()
    raw = layer.qweight.data.clone()
    _load(plugin, layer)
    planes = layer.qweight.clone()
    m = dense_tmq.MAX_ROWS + 1
    x = _x(m)
    out = _apply(plugin, layer, x)
    assert not plugin.ops.calls
    if merged:
        assert [(s[0], s[2]) for s in plugin.seen] == [(m, Q4K), (m, Q4K), (m, Q6K)]
        for got, want in zip(plugin.seen, parts):
            assert torch.equal(got[1], want)
        want = torch.cat([_matmul(x, p, t) for p, t in zip(parts, (Q4K, Q4K, Q6K))], 1)
    else:
        assert len(plugin.seen) == 1 and torch.equal(plugin.seen[0][1], raw)
        want = _matmul(x, raw, Q4K)
    _close(out, want)
    assert torch.equal(layer.qweight, planes)


def test_tmq_and_plugin_paths_agree(plugin):
    layer, _ = _qkv(seed=5)
    _load(plugin, layer)
    x = _x(dense_tmq.MAX_ROWS + 4, seed=6)
    long = _apply(plugin, layer, x)
    short = torch.cat([_apply(plugin, layer, x[i : i + 9]) for i in range(0, 36, 9)])
    _close(short, long)


def test_bias_is_added(plugin):
    layer, raw = _layer()
    _load(plugin, layer)
    x, bias = _x(3), torch.full((96,), 0.5, dtype=torch.float16)
    _close(_apply(plugin, layer, x, bias), _matmul(x, raw, Q4K) + bias)


def test_patch_is_idempotent(plugin):
    apply = plugin.method.apply
    process = plugin.method.process_weights_after_loading
    plugin_compat.patch()
    assert plugin.method.apply is apply
    assert plugin.method.process_weights_after_loading is process
    assert apply._sm70_tmq_dense and process._sm70_tmq_dense


def test_switch_off_patches_nothing(monkeypatch, fakes):
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_TMQ_DENSE", "0")
    method = linear.GGUFLinearMethod
    plain = lambda self, layer, x, bias=None: x
    process = lambda self, layer: None
    monkeypatch.setattr(method, "apply", plain)
    monkeypatch.setattr(method, "process_weights_after_loading", process)
    plugin_compat.patch()
    assert method.process_weights_after_loading is process
    assert method.apply is plain
