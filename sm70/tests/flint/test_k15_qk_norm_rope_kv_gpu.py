# SPDX-License-Identifier: Apache-2.0
"""GPU checks: fused q/k RMSNorm + RoPE + FP16 paged KV write vs the
unfused upstream ops, on an SM70 GPU.

The cache is upstream's per-layer layout (logical (blocks, Hkv, page, 2D),
physical LBNHC, viewed with transpose(1, 2).split as in
TritonAttentionImpl.do_kv_cache_update); an FP32 RoPE table is also checked
(upstream Flint builds it in FP32); shapes are Flint TP2 (16/2) and TP1
(32/4). Seeded inputs also check against a float reference, upstream's
writer on both LBNHC and LBHNC caches, and the custom op's routing: direct
write for TritonAttentionImpl and FlashAttnV100Impl, the backend's writer
otherwise. The kernel is pure Triton, so _sm70_C is not needed.

Run from the repo root: pytest -m gpu sm70/tests/flint
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

D = 128
EPS = 1e-6
K_FILL = 13.0
V_FILL = 17.0
SHAPES = [
    pytest.param(16, 2, id="flint-tp2-hq16-hkv2"),
    pytest.param(32, 4, id="flint-tp1-hq32-hkv4"),
]


@pytest.fixture
def sm70():
    if not torch.cuda.is_available():
        pytest.skip("requires an SM70 GPU")
    for index in range(torch.cuda.device_count()):
        if torch.cuda.get_device_capability(index) == (7, 0):
            torch.cuda.set_device(index)
            from vllm_sm70.flint import qk_norm_rope_kv as mod

            return mod
    pytest.skip("requires an SM70 GPU")


def _rope(dtype, max_pos):
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    with set_current_vllm_config(VllmConfig()):
        return RotaryEmbedding(D, D, max_pos, 10000.0, True, dtype).cuda()


def _kv_cache(blocks, page, hkv):
    # Upstream per-layer cache: logical (B, H, N, 2D), physical LBNHC.
    kv = torch.empty(blocks, page, hkv, 2 * D, device="cuda", dtype=torch.float16)
    kv = kv.permute(0, 2, 1, 3)
    kv[..., :D].fill_(K_FILL)
    kv[..., D:].fill_(V_FILL)
    return kv


def _views(kv):
    return kv.transpose(1, 2).split(D, dim=-1)


def _reference_norm(x, w):
    # vllm rms_norm_kernel: FP32 variance, fp16(x * rsqrt(var + eps) * w).
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    return (xf * inv * w.float()).half()


def _reference_rope(x, cos_sin, positions):
    # The compiled NeoX RoPE: FP32 arithmetic on FP16 inputs, one rounding.
    cos, sin = cos_sin[positions].float().chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).half()


def _make(tokens, hq, hkv, blocks, page, seed):
    torch.manual_seed(seed)
    qkv = torch.randn(tokens, (hq + 2 * hkv) * D, device="cuda").half() * 3
    qw = (torch.randn(D, device="cuda") * 0.5 + 1).half()
    kw = (torch.randn(D, device="cuda") * 0.5 + 1).half()
    kv = _kv_cache(blocks, page, hkv)
    perm = torch.randperm(blocks * page, device="cuda")[:tokens]
    slots = perm.to(torch.int64)
    if tokens > 1:
        slots[-1] = -1  # CUDA-graph padding row: must not touch the cache.
    return qkv, qw, kw, kv, slots


def _unfused(qkv, qw, kw, positions, cos_sin, kv, slots, hq, hkv):
    from vllm import _custom_ops as ops
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    tokens = qkv.shape[0]
    q_raw, k_raw, v = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
    q = torch.empty(tokens, hq, D, device="cuda", dtype=torch.float16)
    k = torch.empty(tokens, hkv, D, device="cuda", dtype=torch.float16)
    ops.rms_norm(q, q_raw.reshape(tokens, hq, D), qw, EPS)
    ops.rms_norm(k, k_raw.reshape(tokens, hkv, D), kw, EPS)
    if cos_sin is not None:
        q = _reference_rope(q, cos_sin, positions)
        k = _reference_rope(k, cos_sin, positions)
    kc, vc = _views(kv)
    scale = torch.ones(1, device="cuda")
    triton_reshape_and_cache_flash(
        k, v.reshape(tokens, hkv, D), kc, vc, slots, "auto", scale, scale
    )
    return q.reshape(tokens, hq * D), k.reshape(tokens, hkv * D)


def _assert_fp16_close(actual, expected):
    # Same formula; only the FP32 reduction order and FMA contraction differ.
    # Allow one FP16 ulp, and require nearly every element to match exactly.
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=2e-3)
    exact = (actual == expected).float().mean().item()
    assert exact > 0.97, exact


@pytest.mark.parametrize("tokens", [1, 2, 7, 300])
@pytest.mark.parametrize("hq,hkv", SHAPES)
@pytest.mark.parametrize("rope_dtype", [None, torch.float16, torch.float32])
@pytest.mark.parametrize("page", [16, 32])
@torch.inference_mode()
def test_fused_matches_unfused(sm70, tokens, hq, hkv, rope_dtype, page):
    blocks = 64
    qkv, qw, kw, kv_ref, slots = _make(tokens, hq, hkv, blocks, page, tokens)
    kv = kv_ref.clone()  # preserve_format keeps the LBNHC strides
    assert kv.stride() == kv_ref.stride()
    positions = torch.randint(0, 262144, (tokens,), device="cuda")
    cos_sin = None
    if rope_dtype is not None:
        cos_sin = _rope(rope_dtype, 262144).cos_sin_cache
    exp_q, exp_k = _unfused(qkv, qw, kw, positions, cos_sin, kv_ref, slots, hq, hkv)

    q = torch.empty(tokens, hq * D, device="cuda", dtype=torch.float16)
    k = torch.empty(tokens, hkv * D, device="cuda", dtype=torch.float16)
    kc, vc = _views(kv)
    sm70.qk_norm_rope_kv(qkv, q, k, qw, kw, positions, cos_sin, EPS, kc, vc, slots)
    _assert_fp16_close(q, exp_q)
    _assert_fp16_close(k, exp_k)
    # V is copied bit for bit; untouched slots keep their fill.
    assert torch.equal(kv[..., D:], kv_ref[..., D:])
    written = torch.zeros(blocks * page, dtype=torch.bool, device="cuda")
    written[slots[slots >= 0]] = True
    k_flat = kc.reshape(blocks * page, hkv * D)
    assert torch.all(k_flat[~written] == K_FILL)
    ref_k_flat = _views(kv_ref)[0].reshape(blocks * page, hkv * D)
    _assert_fp16_close(k_flat, ref_k_flat)

    # Layout is bit-identical: the stock writer fed the fused k/v produces
    # exactly the fused cache.
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    layout = _kv_cache(blocks, page, hkv)
    lk, lv = _views(layout)
    scale = torch.ones(1, device="cuda")
    v = qkv[:, (hq + hkv) * D :]
    triton_reshape_and_cache_flash(
        k.view(tokens, hkv, D),
        v.reshape(tokens, hkv, D),
        lk,
        lv,
        slots,
        "auto",
        scale,
        scale,
    )
    assert torch.equal(layout, kv)


@torch.inference_mode()
def test_fused_matches_eager_modules(sm70):
    """Looser check against the eager PyTorch modules (which round each op)."""
    tokens, hq, hkv = 2, 16, 2
    qkv, qw, kw, kv, slots = _make(tokens, hq, hkv, 8, 16, 7)
    positions = torch.tensor([5, 4097], device="cuda")
    rope = _rope(torch.float16, 262144)
    q_raw, k_raw, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
    q_ref, k_ref = rope.forward_native(
        positions,
        _reference_norm(q_raw.reshape(tokens, hq, D), qw).reshape(tokens, -1),
        _reference_norm(k_raw.reshape(tokens, hkv, D), kw).reshape(tokens, -1),
    )
    q = torch.empty(tokens, hq * D, device="cuda", dtype=torch.float16)
    k = torch.empty(tokens, hkv * D, device="cuda", dtype=torch.float16)
    sm70.qk_norm_rope_kv(qkv, q, k, qw, kw, positions, rope.cos_sin_cache, EPS)
    torch.testing.assert_close(q, q_ref, rtol=4e-3, atol=8e-3)
    torch.testing.assert_close(k, k_ref, rtol=4e-3, atol=8e-3)


@torch.inference_mode()
def test_graph_replay_reads_live_inputs(sm70):
    tokens, hq, hkv = 2, 16, 2
    qkv, qw, kw, kv, slots = _make(tokens, hq, hkv, 8, 16, 3)
    slots[-1] = 9
    positions = torch.tensor([0, 1], device="cuda")
    rope = _rope(torch.float16, 4096)
    q = torch.empty(tokens, hq * D, device="cuda", dtype=torch.float16)
    k = torch.empty(tokens, hkv * D, device="cuda", dtype=torch.float16)
    kc, vc = _views(kv)

    def run():
        sm70.qk_norm_rope_kv(
            qkv, q, k, qw, kw, positions, rope.cos_sin_cache, EPS, kc, vc, slots
        )

    run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    qkv.zero_()
    slots.fill_(-1)
    kv[..., :D].fill_(K_FILL)
    kv[..., D:].fill_(V_FILL)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.count_nonzero(q) == torch.count_nonzero(k) == 0
    assert torch.all(kv[..., :D] == K_FILL) and torch.all(kv[..., D:] == V_FILL)


# -- seeded CPU inputs moved to the GPU: reference, layouts and routing --

MAX_POS = 4096


def _cos_sin(dtype):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float) / D))
    freqs = torch.outer(torch.arange(MAX_POS, dtype=torch.float), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).cuda()


def _layout_cache(blocks, page, hkv, layout):
    """Per-layer cache as upstream passes it: logical (B, H, N, 2D)."""
    if layout == "LBNHC":
        kv = torch.empty(blocks, page, hkv, 2 * D, device="cuda", dtype=torch.float16)
        kv = kv.permute(0, 2, 1, 3)
    else:  # LBHNC
        kv = torch.empty(blocks, hkv, page, 2 * D, device="cuda", dtype=torch.float16)
    kv[..., :D].fill_(K_FILL)
    kv[..., D:].fill_(V_FILL)
    return kv


def _make_seeded(tokens, hq, hkv, blocks, page, seed):
    gen = torch.Generator().manual_seed(seed)
    qkv = (torch.randn(tokens, (hq + 2 * hkv) * D, generator=gen) * 3).half()
    qw = (torch.randn(D, generator=gen) * 0.5 + 1).half()
    kw = (torch.randn(D, generator=gen) * 0.5 + 1).half()
    slots = torch.randperm(blocks * page, generator=gen)[:tokens].to(torch.int64)
    if tokens > 1:
        slots[-1] = -1  # CUDA-graph padding row: must not touch the cache.
    positions = torch.randint(0, MAX_POS, (tokens,), generator=gen)
    return tuple(t.cuda() for t in (qkv, qw, kw, slots, positions))


def _reference(qkv, qw, kw, positions, cos_sin, hq, hkv):
    tokens = qkv.shape[0]
    q_raw, k_raw, _ = qkv.split([hq * D, hkv * D, hkv * D], dim=-1)
    q = _reference_norm(q_raw.reshape(tokens, hq, D), qw)
    k = _reference_norm(k_raw.reshape(tokens, hkv, D), kw)
    if cos_sin is not None:
        q = _reference_rope(q, cos_sin, positions)
        k = _reference_rope(k, cos_sin, positions)
    return q.reshape(tokens, hq * D), k.reshape(tokens, hkv * D)


def _outputs(tokens, hq, hkv):
    q = torch.empty(tokens, hq * D, device="cuda", dtype=torch.float16)
    k = torch.empty(tokens, hkv * D, device="cuda", dtype=torch.float16)
    return q, k


@pytest.mark.parametrize("tokens", [1, 2, 7, 19])
@pytest.mark.parametrize("hq,hkv", SHAPES)
@pytest.mark.parametrize("rope", [None, torch.float16, torch.float32])
@pytest.mark.parametrize("page", [16, 32])
@pytest.mark.parametrize("layout", ["LBNHC", "LBHNC"])
def test_fused_matches_reference_and_upstream_writer(
    sm70, tokens, hq, hkv, rope, page, layout
):
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash,
    )

    blocks = 8
    qkv, qw, kw, slots, positions = _make_seeded(tokens, hq, hkv, blocks, page, tokens)
    cos_sin = None if rope is None else _cos_sin(rope)
    exp_q, exp_k = _reference(qkv, qw, kw, positions, cos_sin, hq, hkv)

    kv = _layout_cache(blocks, page, hkv, layout)
    kc, vc = _views(kv)
    q, k = _outputs(tokens, hq, hkv)
    sm70.qk_norm_rope_kv(qkv, q, k, qw, kw, positions, cos_sin, EPS, kc, vc, slots)
    _assert_fp16_close(q, exp_q)
    _assert_fp16_close(k, exp_k)

    # Upstream's writer fed the fused k and the raw v produces the very same
    # cache bytes: same layout, same padding rule, V copied bit for bit.
    ref_kv = _layout_cache(blocks, page, hkv, layout)
    rk, rv = _views(ref_kv)
    scale = torch.ones(1, device="cuda")
    v = qkv[:, (hq + hkv) * D :]
    triton_reshape_and_cache_flash(
        k.view(tokens, hkv, D),
        v.reshape(tokens, hkv, D),
        rk,
        rv,
        slots,
        "auto",
        scale,
        scale,
    )
    assert torch.equal(kv, ref_kv)

    # Untouched slots keep their fill; written slots hold the fused k.
    k_flat = kc.reshape(blocks * page, hkv * D)
    written = torch.zeros(blocks * page, dtype=torch.bool, device="cuda")
    written[slots[slots >= 0]] = True
    assert torch.all(k_flat[~written] == K_FILL)
    live = slots >= 0
    assert torch.equal(k_flat[slots[live]], k[live])


def test_negative_positions_wrap_like_indexing(sm70):
    tokens, hq, hkv = 2, 16, 2
    qkv, qw, kw, _, _ = _make_seeded(tokens, hq, hkv, 4, 16, 5)
    positions = torch.tensor([-1, 7], device="cuda")
    cos_sin = _cos_sin(torch.float16)
    exp_q, exp_k = _reference(qkv, qw, kw, positions, cos_sin, hq, hkv)
    q, k = _outputs(tokens, hq, hkv)
    sm70.qk_norm_rope_kv(qkv, q, k, qw, kw, positions, cos_sin, EPS)
    _assert_fp16_close(q, exp_q)
    _assert_fp16_close(k, exp_k)


def test_tokens_past_slot_mapping_are_not_written(sm70):
    """Upstream's writer launches one program per slot_mapping row; rows of
    qkv beyond it (padding) never reach the cache."""
    tokens, hq, hkv, blocks, page = 3, 16, 2, 4, 16
    qkv, qw, kw, _, positions = _make_seeded(tokens, hq, hkv, blocks, page, 9)
    slots = torch.tensor([5], dtype=torch.int64, device="cuda")
    kv = _layout_cache(blocks, page, hkv, "LBNHC")
    kc, vc = _views(kv)
    q, k = _outputs(tokens, hq, hkv)
    sm70.qk_norm_rope_kv(qkv, q, k, qw, kw, positions, None, EPS, kc, vc, slots)
    k_flat = kc.reshape(blocks * page, hkv * D)
    assert torch.equal(k_flat[5], k[0])
    keep = torch.ones(blocks * page, dtype=torch.bool, device="cuda")
    keep[5] = False
    assert torch.all(k_flat[keep] == K_FILL)


def test_zero_tokens_is_a_no_op(sm70):
    qkv = torch.empty(0, 20 * D, device="cuda", dtype=torch.float16)
    q, k = _outputs(0, 16, 2)
    w = torch.ones(D, device="cuda", dtype=torch.float16)
    positions = torch.empty(0, dtype=torch.long, device="cuda")
    sm70.qk_norm_rope_kv(qkv, q, k, w, w, positions, None, EPS)


# -- the custom op: routing between the direct write and the backend writer --


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, layer, key, value, kv_cache, slot_mapping):
        self.calls.append((key.clone(), value.clone(), kv_cache, slot_mapping))


def _impl(cls, **attrs):
    impl = object.__new__(cls)
    for name, value in attrs.items():
        setattr(impl, name, value)
    return impl


def _run_op(
    mod,
    monkeypatch,
    impl,
    *,
    kv_cache_dtype="auto",
    tokens=2,
    hq=16,
    hkv=2,
):
    import vllm.model_executor.layers.attention.attention as attention_mod

    blocks, page = 4, 16
    qkv, qw, kw, slots, positions = _make_seeded(tokens, hq, hkv, blocks, page, 3)
    kv = _layout_cache(blocks, page, hkv, "LBNHC")
    layer = SimpleNamespace(impl=impl, kv_cache_dtype=kv_cache_dtype)
    monkeypatch.setattr(
        attention_mod,
        "get_attention_context",
        lambda name: (None, layer, kv, slots),
    )
    q, k = _outputs(tokens, hq, hkv)
    mod.qk_norm_rope_kv_cache_update(
        qkv, q, k, qw, kw, positions, _cos_sin(torch.float16), EPS, "layers.0.attn"
    )
    return SimpleNamespace(qkv=qkv, q=q, k=k, kv=kv, slots=slots, hq=hq, hkv=hkv)


def _triton_impl_classes():
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    classes = [pytest.param(TritonAttentionImpl, id="TRITON_ATTN")]
    try:
        from vllm_sm70.attention.flash_v100.impl import FlashAttnV100Impl
    except Exception as exc:  # pragma: no cover - import must work on CPU
        pytest.fail(f"FlashAttnV100Impl did not import: {exc}")
    classes.append(pytest.param(FlashAttnV100Impl, id="FLASH_ATTN_V100"))
    return classes


@pytest.mark.parametrize("impl_cls", _triton_impl_classes())
def test_op_writes_cache_directly_on_triton_writers(sm70, monkeypatch, impl_cls):
    recorder = _Recorder()
    impl = _impl(impl_cls)
    impl.do_kv_cache_update = recorder  # would only be used on fallback
    out = _run_op(sm70, monkeypatch, impl)
    assert recorder.calls == []
    kc, vc = _views(out.kv)
    live = out.slots >= 0
    k_flat = kc.reshape(-1, out.hkv * D)
    v_flat = vc.reshape(-1, out.hkv * D)
    assert torch.equal(k_flat[out.slots[live]], out.k[live])
    v = out.qkv[:, (out.hq + out.hkv) * D :]
    assert torch.equal(v_flat[out.slots[live]], v[live])


def test_op_keeps_backend_writer_for_other_backends(sm70, monkeypatch):
    class OtherImpl:
        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            raise AssertionError("replaced per instance below")

    recorder = _Recorder()
    impl = OtherImpl()
    impl.do_kv_cache_update = recorder
    out = _run_op(sm70, monkeypatch, impl)
    assert len(recorder.calls) == 1
    key, value, kv_cache, slot_mapping = recorder.calls[0]
    assert kv_cache is out.kv and slot_mapping is out.slots
    assert torch.equal(key, out.k.view(-1, out.hkv, D))
    v = out.qkv[:, (out.hq + out.hkv) * D :]
    assert torch.equal(value, v.reshape(-1, out.hkv, D))
    # The kernel itself left the cache alone.
    assert torch.all(out.kv[..., :D] == K_FILL)
    assert torch.all(out.kv[..., D:] == V_FILL)


@pytest.mark.parametrize(
    "case",
    [
        dict(attrs=dict(_is_per_token_head_quant=True)),
        dict(attrs=dict(_set_kv_ptr_range=True)),
        dict(kv_cache_dtype="fp8_e4m3"),
    ],
    ids=["per-token-head-quant", "rocm-ptr-range", "fp8-kv"],
)
def test_op_falls_back_when_the_cache_is_not_plain_fp16(sm70, monkeypatch, case):
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    recorder = _Recorder()
    impl = _impl(TritonAttentionImpl, **case.get("attrs", {}))
    impl.do_kv_cache_update = recorder
    _run_op(
        sm70,
        monkeypatch,
        impl,
        kv_cache_dtype=case.get("kv_cache_dtype", "auto"),
    )
    assert len(recorder.calls) == 1


def test_op_skips_the_cache_while_profiling(sm70, monkeypatch):
    import vllm.model_executor.layers.attention.attention as attention_mod
    from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl

    recorder = _Recorder()
    impl = _impl(TritonAttentionImpl)
    impl.do_kv_cache_update = recorder
    tokens, hq, hkv = 2, 16, 2
    qkv, qw, kw, _, positions = _make_seeded(tokens, hq, hkv, 4, 16, 1)
    layer = SimpleNamespace(impl=impl, kv_cache_dtype="auto")
    empty = torch.empty(0, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(
        attention_mod, "get_attention_context", lambda n: (None, layer, empty, None)
    )
    q, k = _outputs(tokens, hq, hkv)
    sm70.qk_norm_rope_kv_cache_update(
        qkv, q, k, qw, kw, positions, None, EPS, "layers.0.attn"
    )
    assert recorder.calls == []
    exp_q, exp_k = _reference(qkv, qw, kw, positions, None, hq, hkv)
    _assert_fp16_close(q, exp_q)
    _assert_fp16_close(k, exp_k)
