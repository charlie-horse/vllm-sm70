# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 weight-streaming GEMVs on an SM70 GPU.

- ops/small_m_gemv.py against cuBLAS at the Inkling 2 Mini TP2 shapes (gated
  qkvr with its k and v inputs, wo, the sharded LM head), 1 to 8 rows;
- ops/nvfp4_gemv.py on banks prepared by ``tm.nvfp4_sm70_prepare`` against
  the TurboMind compact stage (``nvfp4_moe_dense_stage_sm70_out``, one
  one-row group per slot) and the soft-capped SwiGLU kernel;
- both bitwise equal under CUDA-graph replay;
- at small shapes, through its route: ``segment_gemv`` (one, three and five
  segments, strided inputs, K not a multiple of any block), prologue.py
  ``project_qkvr`` and ``project_packed``, the output projection of
  attention_torch.py and the LM head of model.py (kernel for 1 to 4 rows)
  against the torch ops, within 2e-3.

Timing is sm70/tools/bench_inkling2_gemv.py.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_small_m_gemv_gpu.py
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.gpu
torch = pytest.importorskip("torch")

HIDDEN = 2304
QKVR_SIZES = (1536, 192, 1536, 12, 512, 512)
HEAD_ROWS = 50256
LOCAL = 576
TOL = 2e-3
GATE_CAP, UP_CAP = 4.0, 25.0


def max_abs_rel(got, want):
    scale = max(float(want.float().abs().max()), 1e-6)
    return float((got.float() - want.float()).abs().max() / scale)


@pytest.fixture
def cuda():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    return torch.device("cuda")


def _rand(*shape, scale=1.0, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, generator=g, device="cuda") * scale).half()


@torch.inference_mode()
@pytest.mark.parametrize("rows", range(1, 9))
def test_dense_shapes_match_cublas(cuda, rows):
    from vllm_sm70.models.inkling2_sm70.ops.small_m_gemv import segment_gemv

    qkvr = _rand(sum(QKVR_SIZES), HIDDEN, scale=0.02, seed=1)
    wo = _rand(HIDDEN, 1536, scale=0.02, seed=2)
    head = _rand(HEAD_ROWS, HIDDEN, scale=0.02, seed=3)
    xs = tuple(_rand(rows, HIDDEN, seed=4 + i) for i in range(3))
    query = sum(QKVR_SIZES[:4])
    bounds = (query, query + QKVR_SIZES[4])
    got = segment_gemv(xs, qkvr, bounds, xs[0].new_empty(rows, qkvr.shape[0]))
    w_q, w_k, w_v = qkvr.split((query, *QKVR_SIZES[4:]))
    want = torch.cat([xs[0] @ w_q.t(), xs[1] @ w_k.t(), xs[2] @ w_v.t()], dim=1)
    assert max_abs_rel(got, want) <= TOL
    gated = _rand(rows, 1536, seed=8)
    got = segment_gemv((gated,), wo, (), gated.new_empty(rows, HIDDEN))
    assert max_abs_rel(got, gated @ wo.t()) <= TOL
    got = segment_gemv((xs[0],), head, (), xs[0].new_empty(rows, HEAD_ROWS))
    assert max_abs_rel(got, xs[0] @ head.t()) <= TOL


def _bank(tm, experts, k, n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randint(0, 16, (experts, k, n), generator=g, device="cuda")
    e4m3 = (torch.rand(experts, k // 16, n, generator=g, device="cuda") * 3 + 1).to(
        torch.float8_e4m3fn
    )
    scales = (e4m3.float() * 0.002).half()
    words, prepared = [], []
    for e in range(experts):
        w, s, meta = tm.nvfp4_sm70_prepare(codes[e].to(torch.uint8), scales[e])
        assert tuple(meta.tolist()) == (32 * k, n)
        words.append(w)
        prepared.append(s)
    words, prepared = torch.stack(words), torch.stack(prepared)
    meta = (32 * k, n)
    ptrs = tm.awq_moe_build_strided_ptrs(words, prepared, *meta, experts)
    return words, prepared, ptrs


def _tm_stage(tm, out, rows, ids, ptrs, k, n):
    slots = rows.shape[0]
    offsets = torch.arange(slots + 1, dtype=torch.int32, device="cuda")
    tm.nvfp4_moe_dense_stage_sm70_out(out, rows, offsets, ids, *ptrs, slots, k, n, 16)
    return out


@torch.inference_mode()
@pytest.mark.parametrize("slots", [8, 16, 32, 64, 80])
def test_nvfp4_slots_match_turbomind(cuda, tm_gpu, slots):
    from vllm_sm70.models.inkling2_sm70.ops.activation import softcapped_swiglu_out
    from vllm_sm70.models.inkling2_sm70.ops.nvfp4_gemv import nvfp4_slot_gemv

    tm = tm_gpu
    w13 = _bank(tm, 16, HIDDEN, 2 * LOCAL, seed=1)
    w2 = _bank(tm, 16, LOCAL, HIDDEN, seed=2)
    g = torch.Generator(device="cuda").manual_seed(slots)
    ids = torch.randint(0, 16, (slots,), generator=g, device="cuda")
    ids = ids.sort().values.to(torch.int32)
    rows = _rand(slots, HIDDEN, seed=slots)
    gate_up = _tm_stage(
        tm, rows.new_empty(slots, 2 * LOCAL), rows, ids, w13[2], HIDDEN, 2 * LOCAL
    )
    want_act = softcapped_swiglu_out(
        gate_up, rows.new_empty(slots, LOCAL), GATE_CAP, UP_CAP
    )
    act = nvfp4_slot_gemv(
        rows, w13[0], w13[1], ids, rows.new_empty(slots, LOCAL), (GATE_CAP, UP_CAP)
    )
    assert max_abs_rel(act, want_act) <= TOL
    want = _tm_stage(
        tm, rows.new_empty(slots, HIDDEN), want_act, ids, w2[2], LOCAL, HIDDEN
    )
    got = nvfp4_slot_gemv(want_act, w2[0], w2[1], ids, rows.new_empty(slots, HIDDEN))
    assert max_abs_rel(got, want) <= TOL


@torch.inference_mode()
def test_graph_replay_is_bitwise(cuda, tm_gpu):
    from vllm_sm70.models.inkling2_sm70.ops.nvfp4_gemv import nvfp4_slot_gemv
    from vllm_sm70.models.inkling2_sm70.ops.small_m_gemv import segment_gemv

    w13 = _bank(tm_gpu, 8, HIDDEN, 2 * LOCAL, seed=3)
    wo = _rand(HIDDEN, 1536, scale=0.02, seed=4)
    rows, gated = _rand(8, HIDDEN, seed=5), _rand(4, 1536, seed=6)
    ids = torch.arange(8, dtype=torch.int32, device="cuda")
    act, out = rows.new_empty(8, LOCAL), gated.new_empty(4, HIDDEN)

    def step():
        nvfp4_slot_gemv(rows, w13[0], w13[1], ids, act, (GATE_CAP, UP_CAP))
        segment_gemv((gated,), wo, (), out)

    step()
    eager = (act.clone(), out.clone())
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        step()
        with torch.cuda.graph(graph, stream=stream):
            step()
    act.zero_()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(act, eager[0]) and torch.equal(out, eager[1])


# --- small shapes through the route ----------------------------------------------------


def _seeded(*shape, seed, scale=1.0):
    """fp16 values drawn by a CPU generator, then moved to the GPU."""
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).half().cuda()


def _reference(inputs, weight, bounds):
    edges = (0, *bounds, weight.shape[0])
    order = (0, 1, 2, 1, 2)
    return torch.cat(
        [
            inputs[order[i]].float() @ weight[a:b].float().t()
            for i, (a, b) in enumerate(itertools.pairwise(edges))
        ],
        dim=1,
    )


@pytest.mark.parametrize("rows", [1, 2, 3, 5, 8])
@pytest.mark.parametrize(
    "bounds", [(), (20, 45), (5, 20, 46, 61)], ids=["one", "three", "five"]
)
def test_segments_match_torch(cuda, rows, bounds):
    from vllm_sm70.models.inkling2_sm70.ops import small_m_gemv

    k = 200  # not a multiple of any BLOCK_K
    weight = _seeded(77, k, seed=rows, scale=0.1)
    wide = _seeded(3, rows, k + 8, seed=10 + rows)
    inputs = tuple(wide[i, :, 3 : 3 + k] for i in range(3 if bounds else 1))
    out = torch.full((rows, 90), float("nan"), device="cuda").half()
    small_m_gemv.segment_gemv(inputs, weight, bounds, out[:, :77])
    want = _reference(inputs if bounds else inputs * 3, weight, bounds)
    assert max_abs_rel(out[:, :77], want) <= TOL
    assert bool(out[:, 77:].isnan().all())


@pytest.mark.parametrize("rows", [1, 4, 8])
def test_mini_gated_qkvr(cuda, rows):
    from vllm_sm70.models.inkling2_sm70 import prologue

    weight = _seeded(sum(QKVR_SIZES), HIDDEN, seed=3, scale=0.02)
    x_q, x_k, x_v = (_seeded(rows, HIDDEN, seed=4 + i) for i in range(3))
    got = prologue.project_qkvr(x_q, x_k, x_v, weight, QKVR_SIZES)
    query_rows = sum(QKVR_SIZES[:4])
    w_q, w_k, w_v = weight.split((query_rows, *QKVR_SIZES[4:]), dim=0)
    want = (
        *torch.nn.functional.linear(x_q, w_q).split(QKVR_SIZES[:4], dim=-1),
        torch.nn.functional.linear(x_k, w_k),
        torch.nn.functional.linear(x_v, w_v),
    )
    assert len(got) == len(want) == 6
    for a, b in zip(got, want):
        assert a.shape == b.shape and max_abs_rel(a, b) <= TOL


@pytest.mark.parametrize("rows", [1, 3])
def test_local_qkvr_and_wo(cuda, rows):
    from vllm_sm70.models.inkling2_sm70 import attention_torch, prologue

    sizes = (64, 16, 64, 4, 32, 32)
    weight = _seeded(sum(sizes), 96, seed=5, scale=0.1)
    x = _seeded(rows, 96, seed=6)
    got = prologue.project_qkvr(x, None, None, weight, sizes)
    want = torch.nn.functional.linear(x, weight).split(sizes, dim=-1)
    for a, b in zip(got, want):
        assert max_abs_rel(a, b) <= TOL
    # The Inkling 2 Mini TP2 output projection, into a row-strided output.
    w_o = _seeded(HIDDEN, 1536, seed=7, scale=0.02)
    gated = _seeded(rows, 1536, seed=8)
    out = torch.full((rows, HIDDEN + 16), float("nan"), device="cuda").half()
    attention_torch._project(gated, out[:, :HIDDEN], w_o)
    want = gated.float() @ w_o.float().t()
    assert max_abs_rel(out[:, :HIDDEN], want) <= TOL
    assert bool(out[:, HIDDEN:].isnan().all())


@pytest.mark.parametrize("taps", [0, 12], ids=["no_taps", "taps"])
@pytest.mark.parametrize("rows", [1, 6])
def test_packed_projections(cuda, taps, rows):
    from vllm_sm70.models.inkling2_sm70 import prologue

    sizes = (48, 12, 48, 3, 16, 16)
    weight = _seeded(sum(sizes) + 2 * taps, 80, seed=9, scale=0.1)
    x_q, x_k, x_v = (_seeded(rows, 80, seed=20 + i) for i in range(3))
    got = prologue.project_packed(x_q, x_k, x_v, weight, sizes, taps)
    edges = [0, *torch.tensor((*sizes, taps, taps)).cumsum(0).tolist()]
    rows_of = [weight[a:b] for a, b in itertools.pairwise(edges)]
    inputs = (x_q, x_q, x_q, x_q, x_k, x_v, x_k, x_v)
    for i, part in enumerate(got):
        if i >= 6 and not taps:
            assert part is None
            continue
        want = torch.nn.functional.linear(inputs[i], rows_of[i])
        assert max_abs_rel(part, want) <= TOL


@pytest.mark.parametrize("rows", [1, 4, 5, 8])
def test_lm_head_up_to_four_rows(cuda, rows, monkeypatch):
    from vllm_sm70.models.inkling2_sm70 import gemv, model
    from vllm_sm70.models.inkling2_sm70.ops import small_m_gemv

    monkeypatch.delenv("VLLM_SM70_INKLING_SMALL_M_GEMV", raising=False)
    calls = []
    real = small_m_gemv.segment_gemv

    def counted(*args):
        calls.append(args[0][0].shape[0])
        return real(*args)

    monkeypatch.setattr(gemv, "segment_gemv", counted)
    head = SimpleNamespace(weight=_seeded(300, 64, seed=11, scale=0.1))
    hidden = _seeded(rows, 64, seed=12).float()
    got = model._head_logits(head, hidden, None)
    want = torch.nn.functional.linear(hidden.half(), head.weight)
    assert got.dtype == torch.float16 and max_abs_rel(got, want) <= TOL
    assert calls == ([rows] if rows <= 4 else [])
