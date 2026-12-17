# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 small decode kernels (inkling2_sm70/ops/small_ops.py) and the
route of fused_small.py on an SM70 GPU, against the torch ops they replace:
``query_rel`` (also through ``prologue.attention_prologue`` on paged
caches), ``gate`` with and without the output projection, the TurboMind
SwiGLU of moe_tm.py and the module forward of a decode-only batch, the
short conv without its padding mask, padding rows zero in every output;
``query_rel`` and ``gate`` in prefill and mixed batches. The TurboMind
stages are the real ops of vllm_sm70._sm70_C, with the NVFP4 GEMV off so
the SwiGLU runs. The route checks are in test_m12_inkling2_fused_small_cpu.py.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_fused_small_gpu.py
"""

from __future__ import annotations

import importlib
import json
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _inkling2_decode_attn as attn_cases
import _inkling2_sconv as sconv_cases

TINY = HERE.parent / "models" / "fixtures" / "inkling2_tiny"
SWITCH = "VLLM_SM70_INKLING_FUSED_SMALL_OPS"
MIXED_SWITCH = "VLLM_SM70_INKLING_MIXED_SMALL_OPS"
# Inkling 2 Mini per rank at TP2: 12 query heads of 128, d_rel 16, extent 1024.
MINI = (12, 128, 16, 1024)
SMALL = (3, 24, 4, 40)
QK_CLIP, REL_CLIP = 22.627416997969522, 8.0
LOG_SCALING = (0.1, 8192.0)


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    """The small-op kernels on their own:
    test_m12_inkling2_visit_fusion_gpu.py checks the merged prologue."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )
    for name in (
        SWITCH,
        MIXED_SWITCH,
        "VLLM_SM70_INKLING_FUSED_ROUTING",
        "VLLM_SM70_INKLING_TRITON_SCONV",
        "VLLM_SM70_INKLING_TRITON_DECODE_ATTN",
        "VLLM_SM70_INKLING_SPLIT_KV_ATTN",
        "VLLM_SM70_INKLING_SHORT_QUERY_ATTN",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VLLM_SM70_INKLING_VISIT_FUSION", "0")
    from vllm_sm70.models.inkling2_sm70 import fused_small

    assert fused_small.on_fused(torch.zeros(1, device="cuda"), True)


def _small_ops():
    from vllm_sm70.models.inkling2_sm70.ops import small_ops

    return small_ops


def max_abs_rel(got, want):
    scale = max(float(want.float().abs().max()), 1e-6)
    return float((got.float() - want.float()).abs().max() / scale)


# --- query_rel ------------------------------------------------------------------------


def _query_inputs(size, tokens, seed, scale_dtype=torch.float16):
    heads, head_dim, d_rel, extent = size
    g = torch.Generator().manual_seed(seed)
    # q and r are column slices of one projection, as project_qkvr returns them.
    # Head norms around the q clip at every head size.
    spread = 3 * (128 / head_dim) ** 0.5
    wide = torch.randn(tokens, heads * (head_dim + d_rel) + 8, generator=g) * spread
    wide = wide.half().cuda()
    q = wide[:, : heads * head_dim]
    r = wide[:, heads * head_dim : heads * (head_dim + d_rel)]
    q_scale = (1 + 0.3 * torch.randn(heads, head_dim, generator=g)).to(scale_dtype)
    r_scale = (1 + 0.3 * torch.randn(heads, d_rel, generator=g)).to(scale_dtype)
    rel_proj = torch.randn(d_rel, extent, generator=g).half()
    return q, r, q_scale.cuda(), r_scale.cuda(), rel_proj.cuda()


def _query_rel_both(size, tokens, slots, positions, n, log_scaling, scale_dtype):
    from vllm_sm70.models.inkling2_sm70 import prologue

    heads, head_dim, _, extent = size
    q, r, q_scale, r_scale, rel_proj = _query_inputs(size, tokens, tokens, scale_dtype)
    md = SimpleNamespace(
        positions=positions, slot_mapping=slots, decode_only=True, num_actual_tokens=n
    )
    outs = []
    for fused in (True, False):
        q_out = torch.full((tokens, heads, head_dim), float("nan")).half().cuda()
        rel_out = torch.full((tokens, heads, extent), float("nan")).half().cuda()
        if fused:
            _small_ops().query_rel(
                q, r, q_scale, r_scale, rel_proj, slots, positions, q_out, rel_out,
                n, q_clip=QK_CLIP, r_clip=REL_CLIP, log_scaling=log_scaling,
            )  # fmt: skip
        else:
            prologue._query_rel_torch(
                q, r, q_scale, r_scale, rel_proj, md, q_out, rel_out, n,
                QK_CLIP, REL_CLIP, log_scaling,
            )  # fmt: skip
        outs.append((q_out, rel_out))
    return outs


@pytest.mark.parametrize("size", [MINI, SMALL], ids=["mini", "small"])
@pytest.mark.parametrize("log_scaling", [None, LOG_SCALING], ids=["sliding", "global"])
@pytest.mark.parametrize("scale_dtype", [torch.float16, torch.float32])
def test_query_rel_matches_torch(size, log_scaling, scale_dtype):
    tokens = 5
    # Row 1 has no slot, row 4 is after n; positions cross n_floor.
    slots = torch.tensor([40, -1, 7, 90, -1], device="cuda")
    positions = torch.tensor([3, 0, 8191, 30000, 0], device="cuda")
    (q_got, rel_got), (q_want, rel_want) = _query_rel_both(
        size, tokens, slots, positions, 4, log_scaling, scale_dtype
    )
    for got, want in ((q_got, q_want), (rel_got, rel_want)):
        assert not got.isnan().any()
        assert max_abs_rel(got, want) <= 1e-3
        for row in (1, 4):
            assert bool((got[row] == 0).all())
    # The clip is active on some heads, inactive on others.
    norms = q_want[[0, 2, 3]].float().norm(dim=-1)
    assert bool((norms > QK_CLIP * 0.999).any()) and bool((norms < QK_CLIP).any())


# --- gate -----------------------------------------------------------------------------


@pytest.mark.parametrize("channels", [12 * 128, 3 * 24])
def test_gate_matches_torch(channels):
    from vllm_sm70.models.inkling2_sm70 import attention_torch

    g = torch.Generator().manual_seed(channels)
    attn = torch.randn(4, channels // 8, 8, generator=g).half().cuda()
    gate = (torch.randn(4, channels + 16, generator=g) * 4).half().cuda()[:, :channels]
    slots = torch.tensor([3, -1, 9], device="cuda")
    got = torch.full((4, channels), float("nan")).half().cuda()
    _small_ops().gate(attn, gate, slots, 3, got)
    want = attention_torch.gate_and_project(attn, gate, torch.empty_like(got))
    assert max_abs_rel(got[[0, 2]], want[[0, 2]]) <= 1e-3
    assert bool((got[[1, 3]] == 0).all())


def _cuda_case(case):
    """The case's cache, inputs and device metadata on the GPU."""
    for name in ("cache", "query", "rel", "sinks"):
        setattr(case, name, getattr(case, name).cuda())
    md = case.md
    for name in (
        "positions",
        "seq_idx",
        "slot_mapping",
        "block_table",
        "query_start_loc",
    ):
        setattr(md, name, getattr(md, name).cuda())
    return case


def _gate_route(monkeypatch, case, seed, project):
    """(run, calls): the attention of `case` with a random gate and output
    projection, and the count of small-op gate launches."""
    attention = attn_cases.attention_module()
    rows = case.query.shape[0]
    channels = attn_cases.HEADS * attn_cases.HEAD_DIM
    g = torch.Generator().manual_seed(seed)
    gate = torch.randn(rows, channels, generator=g).half().cuda()
    weight = (torch.randn(40, channels, generator=g) / channels**0.5).half().cuda()
    calls = []
    launch = _small_ops().gate
    monkeypatch.setattr(_small_ops(), "gate", lambda *a: calls.append(1) or launch(*a))

    def run():
        out = torch.full((rows, 40 if project else channels), float("nan"))
        return attention.attention_with_metadata(
            case.query, case.rel, case.sinks, gate, case.cache, case.md,
            out.half().cuda(), weight if project else None,
        )  # fmt: skip

    return run, calls


@pytest.mark.parametrize("project", [False, True], ids=["gated", "projected"])
@pytest.mark.parametrize("pad", [0, 2])
def test_attention_gate_route(monkeypatch, project, pad):
    case = _cuda_case(attn_cases.Case(torch.float16, 64, 64, [70, 5, 33], pad=pad))
    run, calls = _gate_route(monkeypatch, case, 1, project)
    got = run()
    assert calls == [1]
    monkeypatch.setenv(SWITCH, "0")
    want = run()
    assert calls == [1]
    assert not got.isnan().any()
    assert max_abs_rel(got, want) <= 2e-3
    if pad:
        assert bool((got[-pad:] == 0).all()) and bool((want[-pad:] == 0).all())


@pytest.mark.parametrize("project", [False, True], ids=["gated", "projected"])
@pytest.mark.parametrize("pad", [0, 2])
def test_mixed_batch_gate_route(monkeypatch, project, pad):
    case = _cuda_case(
        attn_cases.Case(
            torch.float16, 64, 64, [70, 5], decode_only=False, query_lens=[1, 3],
            pad=pad,
        )
    )  # fmt: skip
    rows = case.query.shape[0]
    run, calls = _gate_route(monkeypatch, case, 2, project)
    got = run()
    assert calls == [1]
    monkeypatch.setenv(MIXED_SWITCH, "0")
    want = run()
    assert calls == [1]
    assert not got.isnan().any()
    real = rows - pad
    assert max_abs_rel(got[:real], want[:real]) <= 2e-3
    if pad:
        assert bool((got[-pad:] == 0).all())


# --- the prologue through the paged caches --------------------------------------------


def _count_query_rel(monkeypatch):
    calls = []
    launch = _small_ops().query_rel
    monkeypatch.setattr(
        _small_ops(), "query_rel", lambda *a, **k: calls.append(1) or launch(*a, **k)
    )
    return calls


@pytest.mark.parametrize("dynamic", [False, True], ids=["sliding", "global"])
@pytest.mark.parametrize("pad", [0, 2])
def test_prologue_matches_the_torch_route(monkeypatch, dynamic, pad):
    batch = sconv_cases.Paged.batch

    def decode_only(self, *args, **kwargs):
        metadata, n = batch(self, *args, **kwargs)
        for md in metadata.values():
            md.decode_only = True
        return metadata, n

    monkeypatch.setattr(sconv_cases.Paged, "batch", decode_only)
    steps = sconv_cases.SCENARIOS["decode"]
    calls = _count_query_rel(monkeypatch)
    got = sconv_cases.run(
        sconv_cases.Weights("cuda", torch.float16, dynamic), steps, pad=pad
    )
    assert len(calls) == len(steps)
    monkeypatch.setenv(SWITCH, "0")
    want = sconv_cases.run(
        sconv_cases.Weights("cuda", torch.float16, dynamic), steps, pad=pad
    )
    assert len(calls) == len(steps)
    for index, (a, b) in enumerate(zip(got, want, strict=True)):
        assert sconv_cases.rel_err(a, b) <= 1e-3, index
    for q_out, rel_out in zip(got[0:-2:4], got[1:-2:4]):
        if pad:
            assert bool((q_out[-pad:] == 0).all()) and bool((rel_out[-pad:] == 0).all())


@pytest.mark.parametrize("scenario", ["prefill", "mixed"])
@pytest.mark.parametrize("dynamic", [False, True], ids=["sliding", "global"])
@pytest.mark.parametrize("pad", [0, 2])
def test_mixed_prologue_matches_the_torch_route(monkeypatch, scenario, dynamic, pad):
    steps = sconv_cases.SCENARIOS[scenario]
    calls = _count_query_rel(monkeypatch)
    got = sconv_cases.run(
        sconv_cases.Weights("cuda", torch.float16, dynamic), steps, pad=pad
    )
    assert len(calls) == len(steps)
    monkeypatch.setenv(MIXED_SWITCH, "0")
    want = sconv_cases.run(
        sconv_cases.Weights("cuda", torch.float16, dynamic), steps, pad=pad
    )
    assert len(calls) == len(steps)
    for index, (a, b) in enumerate(zip(got, want, strict=True)):
        assert sconv_cases.rel_err(a, b) <= 1e-3, index
    for q_out, rel_out in zip(got[0:-2:4], got[1:-2:4]):
        assert not q_out.isnan().any() and not rel_out.isnan().any()
        if pad:
            assert bool((q_out[-pad:] == 0).all()) and bool((rel_out[-pad:] == 0).all())


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_short_conv_needs_no_mask_on_zero_padding(dynamic):
    from vllm_sm70.models.inkling2_sm70 import sconv

    paged = sconv_cases.Paged("cuda", torch.float16)
    weights = sconv_cases.Weights("cuda", torch.float16, True)
    stream = 3 if dynamic else 2
    weight = weights.out_conv[dynamic]
    for step in sconv_cases.SCENARIOS["decode"]:
        metadata, n = paged.batch(step, 2)
        for md in metadata.values():
            md.decode_only = True
        x = weights.randn(n + 2, sconv_cases.HIDDEN)
        x[1] = 0
        x[n:] = 0
        metadata["conv"].slot_mapping[1] = -1
        dyn = (
            weights.randn(n + 2, sconv_cases.KV_HEADS, sconv_cases.TAPS)
            if dynamic
            else None
        )
        outs = []
        for zero_padding in (True, False):
            out = torch.full_like(x, float("nan"))
            with paged.forward(metadata):
                sconv.short_conv(
                    x, weight, paged.conv, stream, out, dynamic_taps=dyn,
                    zero_padding=zero_padding,
                )  # fmt: skip
            outs.append(out)
        assert torch.equal(outs[0], outs[1])
        assert bool((outs[1][1] == 0).all()) and bool((outs[1][n:] == 0).all())


# --- the TurboMind SwiGLU -------------------------------------------------------------


def _tm_test():
    sys.path.insert(0, str(HERE.parent / "quant"))
    import test_m12_inkling2_nvfp4_tm_cpu as tm_test

    return tm_test


@pytest.fixture
def tm(monkeypatch):
    """The TurboMind ops of vllm_sm70._sm70_C, with the tiny shape admitted
    at TP1 and TP2 and the route switched on."""
    tm_test = _tm_test()
    from vllm_sm70.models.inkling2_sm70 import moe_tm

    ops = moe_tm.turbomind()
    if ops is None:
        pytest.fail("_sm70_C lacks " + ", ".join(moe_tm.REQUIRED_OPS))
    monkeypatch.setenv(tm_test.SWITCH, "1")
    monkeypatch.setattr(
        moe_tm, "INKLING_CONTRACTS", moe_tm.INKLING_CONTRACTS | {tm_test.TINY_CONTRACT}
    )
    monkeypatch.setattr(moe_tm, "INKLING_TP_SIZES", (1, 2))
    moe_tm.Workspace.clear()
    yield ops
    moe_tm.Workspace.clear()


@pytest.mark.parametrize("m", [1, 3, 8])
def test_tm_swiglu_matches_torch(tm, m):
    tm_test = _tm_test()
    from vllm_sm70.models.inkling2_sm70 import moe_tm

    route = moe_tm.Nvfp4TmExperts(
        tm, tm_test.random_codes("w13", 8, 64, 64, 1),
        tm_test.random_codes("w2", 8, 64, 32, 2), device=torch.device("cuda"),
        gate_cap=4.0, up_cap=25.0, max_slots=2 * m,
    )  # fmt: skip
    # The dense stages, where the SwiGLU runs between W13 and W2.
    route.slot_gemv = False
    x, indices, weights = (t.cuda() for t in tm_test.random_batch(m))
    outs = []
    for fused_act in (True, False):
        out = torch.full_like(x, float("nan"))
        route.expert_sum(x, indices, weights, out, fused_act=fused_act)
        outs.append(out)
    assert not outs[0].isnan().any()
    assert max_abs_rel(outs[0], outs[1]) <= 2e-3


@pytest.mark.parametrize("tokens", [1, 4])
@pytest.mark.parametrize(
    "routed", [True, False], ids=["fused_routing", "torch_routing"]
)
def test_tm_module_forward_decode_only(monkeypatch, tm, tokens, routed):
    tm_test = _tm_test()
    from vllm_sm70.models.inkling2_sm70 import moe, moe_tm, sm70_configs

    config = sm70_configs.Inkling2LoopSm70MMConfig(
        **json.loads((TINY / "config.json").read_text())
    )
    layer = tm_test.NVFP4_LAYER
    module = moe.Inkling2Sm70Experts(config, tp_size=1, dtype=torch.float16).cuda()
    module.load_expert_layer(tm_test.expert_layer(config, layer))
    prefix = f"model.llm.layers.{layer}.mlp.gate."
    module.gate.weight.data.copy_(tm_test.NATIVE[prefix + "weight"])
    module.gate.bias.data.copy_(tm_test.NATIVE[prefix + "bias"])
    assert module.tm_route is not None
    # The dense stages, where the SwiGLU runs between W13 and W2.
    module.tm_route.slot_gemv = False
    if not routed:
        monkeypatch.setenv("VLLM_SM70_INKLING_FUSED_ROUTING", "0")
    calls = []
    launch = moe_tm.softcapped_swiglu_out
    monkeypatch.setattr(
        moe_tm, "softcapped_swiglu_out", lambda *a: calls.append(1) or launch(*a)
    )
    x = tm_test.hidden(tokens).cuda()
    flags = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    flags[-1] = tokens > 1

    def run(decode_only):
        out = torch.full_like(x, float("nan"))
        module(x, out, flags, decode_only)
        return out

    got = run(True)
    assert calls == [1]
    assert moe._fused_enabled() is routed
    want_mixed = run(False)
    assert calls == [1]
    monkeypatch.setenv(SWITCH, "0")
    want = run(True)
    assert calls == [1]
    assert max_abs_rel(got, want) <= 2e-3
    assert torch.equal(want_mixed, want) or max_abs_rel(want_mixed, want) <= 1e-3
    if tokens > 1:
        assert bool((got[-1] == 0).all())
