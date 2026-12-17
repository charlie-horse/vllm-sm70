# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the Qwen GDN layer subclass (vllm_sm70/gdn/layer.py).

What: the subclass is installed over upstream QwenGatedDeltaNetAttention via
  PluggableLayer.register_oot and is what `QwenGatedDeltaNetAttention(...)`
  builds; non-spec decode runs upstream's conv1d update then the FlashQLA
  flashqla_decode, falling back to upstream's packed Triton decode with the
  exact arguments upstream passes; VLLM_SM70_GDN_DECODE_FLASHQLA=0 (or a
  build without the op) runs the upstream method untouched; a batch of only
  spec decodes runs upstream's conv1d update with upstream's arguments, then
  gdn_decode_spec on the same views upstream's Triton kernel gets, writing
  core_attn_out in place; other batches, a refusal or
  VLLM_SM70_GDN_SPEC_DECODE_FLASHQLA=0 run upstream's _forward_core; the
  warmup runs upstream's warmup once, then the FlashQLA decode at 1 and 2
  tokens and one spec decode.
Needs vLLM's Python source; no GPU, no built _sm70_C.
"""

from __future__ import annotations

import types

import pytest

torch = pytest.importorskip("torch")
up = pytest.importorskip("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")

T, H, HV, D, W = 3, 8, 16, 128, 4  # Qwen3.6-35B-A3B at TP2, conv width 4
QKV = 2 * H * D + HV * D
SWITCH = "VLLM_SM70_GDN_DECODE_FLASHQLA"
SPEC_SWITCH = "VLLM_SM70_GDN_SPEC_DECODE_FLASHQLA"


@pytest.fixture
def m11(monkeypatch, gdn_stub):
    from vllm.model_executor.custom_op import op_registry_oot

    from vllm_sm70.gdn import layer

    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(SPEC_SWITCH, raising=False)
    monkeypatch.setattr(layer, "_layer_class", None)
    monkeypatch.setattr(layer, "kernels", gdn_stub)
    monkeypatch.delitem(op_registry_oot, "QwenGatedDeltaNetAttention", raising=False)
    cls = layer.register_qwen_gdn_layer()
    yield layer, cls
    op_registry_oot.pop("QwenGatedDeltaNetAttention", None)


def _bare(cls, slots=5):
    """A layer instance with just what the decode/warmup overrides read."""
    obj = up.QwenGatedDeltaNetAttention.__new__(up.QwenGatedDeltaNetAttention)
    assert type(obj) is cls
    torch.nn.Module.__init__(obj)
    obj.conv1d = types.SimpleNamespace(
        weight=torch.randn(QKV, 1, W, dtype=torch.float16), bias=None
    )
    obj.activation = "silu"
    obj.A_log = torch.randn(HV)
    obj.dt_bias = torch.randn(HV, dtype=torch.float16)
    obj.head_k_dim = obj.head_v_dim = D
    obj.num_v_heads, obj.tp_size = HV * 2, 2
    obj.key_dim, obj.value_dim = 2 * H * D, 2 * HV * D
    obj.beta_scale = 1.0
    obj.enable_packed_recurrent_decode = False
    obj.prefix = "model.layers.0.linear_attn"
    obj.kv_cache = (
        torch.zeros(slots, W - 1, QKV, dtype=torch.float16),  # SD layout
        torch.zeros(slots, HV, D, D, dtype=torch.float32),
    )
    obj._prefill_kernels_warmed_up = False
    obj.use_replayssm = False
    obj.get_state_dtype = lambda: (torch.float16, torch.float32)
    return obj


def _decode_inputs(tokens=T + 2):
    qkvz = torch.randn(tokens, QKV + HV * D, dtype=torch.float16)
    ba = torch.randn(tokens, 2 * HV, dtype=torch.float16)
    b, a = ba.chunk(2, dim=-1)  # column views, as split_ba() gives
    core = torch.zeros(tokens, HV, D, dtype=torch.float16)
    md = types.SimpleNamespace(
        num_actual_tokens=T,
        non_spec_state_indices_tensor=torch.tensor([1, 2, 3, 0, 0], dtype=torch.int32),
    )
    return qkvz[:, :QKV], b, a, core, md


def _record(monkeypatch, *, admitted):
    calls: dict[str, list] = {"conv": [], "qla": [], "packed": []}

    def conv(x, *args, **kw):
        calls["conv"].append((x, args, kw))
        return x

    def qla(*args, **kw):
        calls["qla"].append((args, kw))
        return admitted

    monkeypatch.setattr(up, "causal_conv1d_update", conv)
    monkeypatch.setattr(
        up,
        "fused_recurrent_gated_delta_rule_packed_decode",
        lambda **kw: calls["packed"].append(kw),
    )
    return calls, qla


# ------------------------------------------------------------ registration


def test_installed_over_upstream_and_idempotent(m11):
    from vllm.model_executor.custom_op import op_registry_oot

    layer, cls = m11
    assert op_registry_oot["QwenGatedDeltaNetAttention"] is cls
    assert issubclass(cls, up.QwenGatedDeltaNetAttention)
    assert layer.register_qwen_gdn_layer() is cls
    obj = up.QwenGatedDeltaNetAttention.__new__(up.QwenGatedDeltaNetAttention)
    assert type(obj) is cls


def test_overrides_only_the_listed_methods(m11):
    _, cls = m11
    own = {k for k, v in vars(cls).items() if callable(v) and not k.startswith("__")}
    assert {k for k in own if not k.startswith("_sm70_")} == {
        "get_attn_backend",
        "_forward_core",
        "_forward_core_decode_non_spec",
        "_warmup_prefill_kernels",
    }


def test_leaves_a_foreign_oot_class_alone(monkeypatch, gdn_stub):
    from vllm.model_executor.custom_op import op_registry_oot

    from vllm_sm70.gdn import layer

    monkeypatch.setattr(layer, "_layer_class", None)
    monkeypatch.setitem(op_registry_oot, "QwenGatedDeltaNetAttention", object)
    assert layer.register_qwen_gdn_layer() is None
    assert op_registry_oot["QwenGatedDeltaNetAttention"] is object


def test_gdn_area_registers_the_layer(monkeypatch, gdn_stub):
    import vllm_sm70.gdn as gdn_area
    from vllm_sm70 import _ext
    from vllm_sm70.gdn import layer

    seen = []
    monkeypatch.setattr(gdn_area, "_registered", False)
    monkeypatch.setattr(_ext, "is_loaded", lambda: True)
    monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    monkeypatch.setattr(gdn_stub, "register_chunk_gated_delta_rule", lambda: None)
    monkeypatch.setattr(layer, "register_qwen_gdn_layer", lambda: seen.append(1))
    gdn_area.register()
    assert seen == [1]


# ----------------------------------------------------------------- decode


@pytest.mark.parametrize("dim_first", [False, True])
def test_decode_takes_flashqla(monkeypatch, m11, gdn_stub, dim_first):
    _, cls = m11
    obj = _bare(cls)
    calls, qla = _record(monkeypatch, admitted=True)
    monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    monkeypatch.setattr(gdn_stub, "flashqla_decode", qla)
    monkeypatch.setattr(up, "is_conv_state_dim_first", lambda: dim_first)
    mixed, b, a, core, md = _decode_inputs()

    assert obj._forward_core_decode_non_spec(mixed, b, a, core, md) is None

    ((x, (conv_state, w, bias, act), kw),) = calls["conv"]
    assert x.shape == (T, QKV) and x.data_ptr() == mixed.data_ptr()
    cs = obj.kv_cache[0]
    assert conv_state.shape == (cs if dim_first else cs.transpose(-1, -2)).shape
    assert w.shape == (QKV, W) and bias is None and act == "silu"
    assert kw["conv_state_indices"].tolist() == [1, 2, 3]
    assert kw["validate_data"] is False

    ((args, kw),) = calls["qla"]
    qx, qa, qb, A_log, dt_bias, ssm, idx, out = args
    assert qx is x
    assert qa.is_contiguous() and qb.is_contiguous()
    assert torch.equal(qa, a[:T]) and torch.equal(qb, b[:T])
    assert A_log is obj.A_log and dt_bias is obj.dt_bias
    assert ssm is obj.kv_cache[1]
    assert idx.tolist() == [1, 2, 3]
    assert out.shape == (T, HV, D) and out.data_ptr() == core.data_ptr()
    assert kw == {"scale": D**-0.5}
    assert calls["packed"] == []


def test_decode_refused_runs_upstream_packed_decode(monkeypatch, m11, gdn_stub):
    """Same calls, same arguments as upstream's own method."""
    _, cls = m11
    obj = _bare(cls)
    monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    mixed, b, a, core, md = _decode_inputs()

    calls, qla = _record(monkeypatch, admitted=False)
    monkeypatch.setattr(gdn_stub, "flashqla_decode", qla)
    obj._forward_core_decode_non_spec(mixed, b, a, core, md)
    ours = calls
    assert len(ours["qla"]) == 1

    calls, _ = _record(monkeypatch, admitted=False)
    up.QwenGatedDeltaNetAttention._forward_core_decode_non_spec(
        obj, mixed, b, a, core, md
    )
    ref = calls

    assert len(ours["conv"]) == len(ref["conv"]) == 1
    (x1, a1, k1), (x2, a2, k2) = ours["conv"][0], ref["conv"][0]
    assert torch.equal(x1, x2) and x1.data_ptr() == x2.data_ptr()
    assert all(
        torch.equal(p, q) if torch.is_tensor(p) else p == q for p, q in zip(a1, a2)
    )
    assert k1.keys() == k2.keys()
    assert torch.equal(k1["conv_state_indices"], k2["conv_state_indices"])

    (p1,), (p2,) = ours["packed"], ref["packed"]
    assert p1.keys() == p2.keys()
    for key in p1:
        v1, v2 = p1[key], p2[key]
        if torch.is_tensor(v1):
            assert v1.shape == v2.shape and torch.equal(v1, v2), key
            if key in ("mixed_qkv", "initial_state", "out"):
                assert v1.data_ptr() == v2.data_ptr(), key
        else:
            assert v1 == v2, key


@pytest.mark.parametrize("why", ["switch", "no_op", "replayssm"])
def test_decode_off_is_upstream_method(monkeypatch, m11, gdn_stub, why):
    """Upstream's decode runs when the switch is off, the op is missing, or
    --use-replayssm is on (its decode keeps the ReplaySSM ring caches)."""
    _, cls = m11
    obj = _bare(cls)
    if why == "switch":
        monkeypatch.setenv(SWITCH, "0")
        monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    elif why == "replayssm":
        obj.use_replayssm = True
        monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    else:
        monkeypatch.setattr(gdn_stub, "has_op", lambda name: False)
    seen = []
    monkeypatch.setattr(
        up.QwenGatedDeltaNetAttention,
        "_forward_core_decode_non_spec",
        lambda self, *args: seen.append(args),
    )
    calls, qla = _record(monkeypatch, admitted=True)
    monkeypatch.setattr(gdn_stub, "flashqla_decode", qla)
    args = _decode_inputs()
    obj._forward_core_decode_non_spec(*args)
    assert len(seen) == 1 and seen[0][3] is args[3]
    assert calls["conv"] == calls["qla"] == []


# ------------------------------------------------------------ spec decode

SEQS, WIDTH = 2, 2  # 2 MTP sequences of 2 tokens (num_speculative_tokens=1)
NS = SEQS * WIDTH


def _spec_batch(monkeypatch, obj, **md_overrides):
    """Upstream's pure-spec decode metadata behind a mocked forward context,
    with the inputs forward_cuda passes (padded to NS + 2 rows)."""
    qkvz = torch.randn(NS + 2, QKV + HV * D, dtype=torch.float16)
    ba = torch.randn(NS + 2, 2 * HV, dtype=torch.float16)
    b, a = ba.chunk(2, dim=-1)
    core = torch.zeros(NS + 2, HV, D, dtype=torch.float16)
    i32 = dict(dtype=torch.int32)
    md = types.SimpleNamespace(
        spec_sequence_masks=torch.ones(SEQS, dtype=torch.bool),
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=SEQS,
        num_actual_tokens=NS,
        num_decode_tokens=0,
        has_initial_state=None,
        spec_query_start_loc=torch.tensor([0, 2, 4], **i32),
        non_spec_query_start_loc=None,
        spec_token_indx=torch.arange(NS, **i32),
        non_spec_token_indx=torch.empty(0, **i32),
        spec_state_indices_tensor=torch.tensor([[1, 2], [3, 4], [0, 0]], **i32)[:SEQS],
        non_spec_state_indices_tensor=None,
        num_accepted_tokens=torch.tensor([1, 2], **i32),
    )
    for key, value in md_overrides.items():
        setattr(md, key, value)
    ctx = types.SimpleNamespace(attn_metadata={obj.prefix: md})
    monkeypatch.setattr(up, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(up, "GDNAttentionMetadata", types.SimpleNamespace)
    return qkvz[:, :QKV], b, a, core, md


def _record_spec(monkeypatch, gdn_stub, *, reason=None):
    calls: dict[str, list] = {"conv": [], "spec": [], "triton": []}

    def conv(x, *args, **kw):
        calls["conv"].append((x, args, kw))
        return x

    def triton(**kw):
        calls["triton"].append(kw)
        o = torch.zeros(1, kw["v"].shape[1], HV, D, dtype=kw["v"].dtype)
        return o, kw["initial_state"]

    monkeypatch.setattr(up, "causal_conv1d_update", conv)
    monkeypatch.setattr(up, "fused_sigmoid_gating_delta_rule_update", triton)
    monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    monkeypatch.setattr(gdn_stub, "spec_decode_rejection", lambda *a: reason)
    monkeypatch.setattr(gdn_stub, "gdn_decode_spec", lambda *a: calls["spec"].append(a))
    return calls


def _same(p, q):
    if torch.is_tensor(p):
        return torch.is_tensor(q) and p.shape == q.shape and torch.equal(p, q)
    return p == q


def test_spec_batch_takes_flashqla_with_upstreams_arguments(monkeypatch, m11, gdn_stub):
    _, cls = m11
    obj = _bare(cls)
    mixed, b, a, core, _ = _spec_batch(monkeypatch, obj)
    ours = _record_spec(monkeypatch, gdn_stub)
    obj._forward_core(mixed, b, a, core)
    ref = _record_spec(monkeypatch, gdn_stub)
    up.QwenGatedDeltaNetAttention._forward_core(obj, mixed, b, a, core)

    # The conv1d update: same call as upstream's spec branch.
    ((x1, a1, k1),), ((x2, a2, k2),) = ours["conv"], ref["conv"]
    assert x1.data_ptr() == x2.data_ptr() == mixed.data_ptr()
    assert x1.shape == x2.shape == (NS, QKV)
    assert all(_same(p, q) for p, q in zip(a1, a2)) and len(a1) == len(a2)
    assert k1.keys() == k2.keys()
    assert all(_same(k1[k], k2[k]) for k in k1), k1

    # One FlashQLA launch, on what upstream's Triton kernel gets, in place.
    assert ours["triton"] == [] and len(ref["triton"]) == 1
    ((x, qa, qb, A_log, dt_bias, ssm, idx, acc, cu, out, scale, beta, l2),) = ours[
        "spec"
    ]
    tr = ref["triton"][0]
    assert x is x1
    assert qa.data_ptr() == a.data_ptr() and torch.equal(qa, tr["a"])
    assert qb.data_ptr() == b.data_ptr() and torch.equal(qb, tr["b"])
    assert A_log is tr["A_log"] and dt_bias is tr["dt_bias"]
    assert ssm is tr["initial_state"] is obj.kv_cache[1]
    assert torch.equal(idx, tr["ssm_state_indices"])
    assert torch.equal(acc, tr["num_accepted_tokens"])
    assert torch.equal(cu, tr["cu_seqlens"])
    assert out.shape == (NS, HV, D) and out.data_ptr() == core.data_ptr()
    assert scale == D**-0.5 and beta == tr["beta_scale"] and l2 is True
    assert tr["use_qk_l2norm_in_kernel"] is True


@pytest.mark.parametrize(
    "why",
    ["switch", "no_op", "replayssm", "refused", "non_spec", "mixed", "no_md"],
)
def test_spec_route_off_runs_upstream(monkeypatch, m11, gdn_stub, why):
    _, cls = m11
    obj = _bare(cls)
    over = {}
    if why == "non_spec":
        over = dict(spec_sequence_masks=None)
    elif why == "mixed":
        over = dict(num_prefills=1)
    mixed, b, a, core, _ = _spec_batch(monkeypatch, obj, **over)
    calls = _record_spec(
        monkeypatch, gdn_stub, reason="dtype" if why == "refused" else None
    )
    if why == "switch":
        monkeypatch.setenv(SPEC_SWITCH, "0")
    elif why == "no_op":
        monkeypatch.setattr(gdn_stub, "has_op", lambda name: name != "gdn_decode_spec")
    elif why == "replayssm":
        obj.use_replayssm = True
    elif why == "no_md":
        monkeypatch.setattr(
            up, "get_forward_context", lambda: types.SimpleNamespace(attn_metadata={})
        )
    seen = []
    monkeypatch.setattr(
        up.QwenGatedDeltaNetAttention,
        "_forward_core",
        lambda self, *args: seen.append(args),
    )
    obj._forward_core(mixed, b, a, core)
    assert len(seen) == 1 and seen[0][3] is core
    assert calls["conv"] == calls["spec"] == []


# ----------------------------------------------------------------- warmup


def _warmup_setup(monkeypatch, gdn_stub, cls):
    obj = _bare(cls)
    ups = []

    def upstream_warmup(self, qkv_or_qkvz, v_dim):
        ups.append(v_dim)
        self._prefill_kernels_warmed_up = True

    monkeypatch.setattr(
        up.QwenGatedDeltaNetAttention, "_warmup_prefill_kernels", upstream_warmup
    )
    monkeypatch.setattr(gdn_stub, "has_op", lambda name: True)
    qla = []
    monkeypatch.setattr(
        gdn_stub, "flashqla_decode", lambda *a, **k: qla.append((a, k)) or True
    )
    monkeypatch.setattr(gdn_stub, "spec_decode_rejection", lambda *a: None)
    obj.spec_warmups = []
    monkeypatch.setattr(
        gdn_stub, "gdn_decode_spec", lambda *a: obj.spec_warmups.append(a)
    )
    return obj, ups, qla


def test_warmup_runs_upstream_then_flashqla_decode_once(monkeypatch, m11, gdn_stub):
    _, cls = m11
    obj, ups, qla = _warmup_setup(monkeypatch, gdn_stub, cls)
    qkvz = torch.zeros(4, QKV + HV * D, dtype=torch.float16)
    obj._warmup_prefill_kernels(qkvz[:, :QKV], 0)  # fp16 path: strided view
    obj._warmup_prefill_kernels(qkvz[:, :QKV], 0)
    assert ups == [0, 0]  # upstream keeps its own once-flag
    shapes = [(a[0].shape, a[0].stride(0), a[6].tolist()) for a, _ in qla]
    assert shapes == [
        ((1, QKV), QKV, [1]),
        ((1, QKV), QKV + HV * D, [1]),
        ((2, QKV), QKV, [1, 2]),
        ((2, QKV), QKV + HV * D, [1, 2]),
    ]
    for a, k in qla:
        state, out = a[5], a[7]
        assert state.shape == (3, HV, D, D) and state.dtype == torch.float32
        assert out.shape == (a[0].shape[0], HV, D)
        assert k == {"scale": D**-0.5}
    ((x, sa, sb, _, _, state, idx, acc, cu, out, scale, beta, l2),) = obj.spec_warmups
    assert x.shape == (2, QKV) and sa.shape == sb.shape == (2, HV)
    assert state.shape == (3, HV, D, D) and state.dtype == torch.float32
    assert idx.tolist() == [[1, 2]] and acc.tolist() == [1] and cu.tolist() == [0, 2]
    assert out.shape == (2, HV, D) and (scale, beta, l2) == (D**-0.5, 1.0, True)


def test_warmup_dense_input_warms_one_layout(monkeypatch, m11, gdn_stub):
    _, cls = m11
    obj, _, qla = _warmup_setup(monkeypatch, gdn_stub, cls)
    obj._warmup_prefill_kernels(torch.zeros(4, QKV, dtype=torch.float16), 0)
    assert [(a[0].shape[0], a[0].stride(0)) for a, _ in qla] == [(1, QKV), (2, QKV)]


@pytest.mark.parametrize("switch", [SWITCH, SPEC_SWITCH])
def test_warmup_kill_switch_skips_its_decode(monkeypatch, m11, gdn_stub, switch):
    _, cls = m11
    obj, ups, qla = _warmup_setup(monkeypatch, gdn_stub, cls)
    monkeypatch.setenv(switch, "0")
    obj._warmup_prefill_kernels(torch.zeros(4, QKV, dtype=torch.float16), 0)
    assert ups == [0]
    assert (qla == []) == (switch == SWITCH)
    assert (obj.spec_warmups == []) == (switch == SPEC_SWITCH)


def test_warmup_failure_is_logged_not_raised(monkeypatch, m11, gdn_stub, caplog):
    _, cls = m11
    obj, _, _ = _warmup_setup(monkeypatch, gdn_stub, cls)

    def boom(*a, **k):
        raise RuntimeError("no kernel image")

    monkeypatch.setattr(gdn_stub, "flashqla_decode", boom)
    monkeypatch.setattr(gdn_stub, "gdn_decode_spec", boom)
    with caplog.at_level("WARNING", logger="vllm.sm70"):
        obj._warmup_prefill_kernels(torch.zeros(4, QKV, dtype=torch.float16), 0)
    assert "FlashQLA GDN decode warmup failed" in caplog.text
    assert "FlashQLA GDN spec decode warmup failed" in caplog.text


def test_warmup_refusal_is_warned(monkeypatch, m11, gdn_stub, caplog):
    _, cls = m11
    obj, _, _ = _warmup_setup(monkeypatch, gdn_stub, cls)
    monkeypatch.setattr(gdn_stub, "flashqla_decode", lambda *a, **k: False)
    monkeypatch.setattr(gdn_stub, "spec_decode_rejection", lambda *a: "dtype")
    with caplog.at_level("WARNING", logger="vllm.sm70"):
        obj._warmup_prefill_kernels(torch.zeros(4, QKV, dtype=torch.float16), 0)
    assert caplog.text.count("FlashQLA GDN decode warmup refused") == 2  # t=1, 2
    assert "FlashQLA GDN spec decode warmup refused (dtype)" in caplog.text
    assert obj.spec_warmups == []
