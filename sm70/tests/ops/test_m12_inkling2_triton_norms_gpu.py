# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 vendored Triton norm kernels on an SM70 GPU.

Each kernel of inkling2_sm70/ops/norm.py, attn_res.py, loop.py and the gate
and residual kernels of fused.py, compiled for sm_70, against the torch
reference ops (ops/torch_ref.py), within a tolerance of the largest
reference value: at the checkpoint's hidden size in fp16 within 2e-3, and
at the small shapes of _inkling2_norms.py in fp32 within 1e-5 and fp16
within 2e-3. The route of inkling2_sm70/norms.py against its torch route,
with the kernel calls it makes; the default route takes the kernels on
decode-only batches only; PDL off.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_triton_norms_gpu.py
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

HIDDEN = 2304
TOL = 2e-3
SWITCH = "VLLM_SM70_INKLING_TRITON_NORMS"
TOKENS = [1, 64, 512]
FP32_TOL = 1e-5
DTYPES = [
    pytest.param(torch.float32, FP32_TOL, id="fp32"),
    pytest.param(torch.float16, 2e-3, id="fp16"),
]


@pytest.fixture
def cases(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    import _inkling2_norms

    from vllm_sm70.models.inkling2_sm70 import norms

    monkeypatch.setenv(SWITCH, "1")
    assert norms.on_triton(torch.zeros(1, device="cuda"))
    return _inkling2_norms


def _inputs(cases, seed: int = 0):
    return cases.Inputs("cuda", torch.float16, seed)


def test_pdl_is_off_on_sm70(cases):
    from vllm_sm70.models.inkling2_sm70.ops import _compat

    assert _compat.use_gdc() is False


@pytest.mark.parametrize("tokens", TOKENS)
def test_rms_norm_kernel(cases, tokens):
    assert cases.check_rms_norm(_inputs(cases), tokens, HIDDEN) <= TOL


@pytest.mark.parametrize("stack_normed", [False, True], ids=["raw", "normed"])
@pytest.mark.parametrize("norm", [False, True], ids=["mix", "mix_norm"])
@pytest.mark.parametrize("addend", [False, True], ids=["last", "last_addend"])
@pytest.mark.parametrize(
    ("tokens", "blocks", "queries"),
    [(1, 0, 1), (1, 4, 3), (64, 2, 1), (64, 4, 4), (512, 0, 3), (512, 4, 1)],
)
def test_attn_res_kernels(cases, stack_normed, norm, addend, tokens, blocks, queries):
    err = cases.check_attn_res(
        _inputs(cases, seed=tokens + blocks),
        tokens,
        HIDDEN,
        blocks,
        queries,
        norm=norm,
        addend=addend,
        stack_normed=stack_normed,
    )
    assert err <= TOL


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("streams", [1, 3])
def test_loop_kernels(cases, tokens, streams):
    inputs = _inputs(cases, seed=streams)
    assert cases.check_pair_rms_norm(inputs, streams, tokens, HIDDEN) <= TOL
    assert cases.check_blend(inputs, streams, tokens, HIDDEN) <= TOL


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("case", range(8))
def test_triton_route_matches_the_torch_route(cases, monkeypatch, tokens, case):
    case = cases.ROUTE_CASES[case]
    got = cases.route_outputs(_inputs(cases), case, tokens, HIDDEN, 3)
    monkeypatch.setenv(SWITCH, "0")
    want = cases.route_outputs(_inputs(cases), case, tokens, HIDDEN, 3)
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.is_cuda and cases.rel_err(a, b) <= TOL, case[0]


# --- the small shapes of _inkling2_norms.py, fp32 and fp16 -----------------------


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize(("tokens", "hidden"), [(1, 48), (5, 64), (3, 600)])
def test_rms_norm_kernel_small(cases, dtype, tol, tokens, hidden):
    assert cases.check_rms_norm(cases.Inputs("cuda", dtype), tokens, hidden) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize("stack_normed", [False, True], ids=["raw", "normed"])
@pytest.mark.parametrize("norm", [False, True], ids=["mix", "mix_norm"])
@pytest.mark.parametrize("case", range(6))
def test_attn_res_kernels_small(cases, dtype, tol, stack_normed, norm, case):
    tokens, blocks, queries = cases.ATTN_RES_CASES[case]
    err = cases.check_attn_res(
        cases.Inputs("cuda", dtype, seed=case),
        tokens,
        48,
        blocks,
        queries,
        norm=norm,
        addend=case % 2 == 1,
        stack_normed=stack_normed,
    )
    assert err <= tol


@pytest.mark.parametrize("norm", [False, True], ids=["mix", "mix_norm"])
def test_attn_res_blocked_kernel_walks_a_wide_row(cases, norm):
    """H above the 1024-wide block of the large-batch kernel."""
    err = cases.check_attn_res(
        cases.Inputs("cuda", torch.float32),
        257,
        1100,
        2,
        1,
        norm=norm,
        addend=True,
        stack_normed=True,
    )
    assert err <= FP32_TOL


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize(("streams", "tokens"), [(1, 1), (3, 5), (2, 17)])
def test_loop_kernels_small(cases, dtype, tol, streams, tokens):
    """Up to fused.MAX_TOKENS tokens the gate kernels, above it the pair
    norm and torch.bmm."""
    inputs = cases.Inputs("cuda", dtype, seed=streams)
    assert cases.check_pair_rms_norm(inputs, streams, tokens, 48) <= tol
    assert cases.check_blend(inputs, streams, tokens, 48) <= tol


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize(("streams", "tokens", "hidden"), [(1, 1, 48), (3, 4, 600)])
def test_gate_kernels_small(cases, dtype, tol, streams, tokens, hidden):
    inputs = cases.Inputs("cuda", dtype, seed=tokens)
    assert cases.check_gate_kernels(inputs, streams, tokens, hidden) <= tol


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_residual_add_kernel_is_exact_small(cases, dtype):
    assert cases.check_residual_add(cases.Inputs("cuda", dtype), 3, 1100) == 0.0


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize("gated", [False, True], ids=["first_pass", "gated"])
@pytest.mark.parametrize("start", [False, True], ids=["inside", "block_start"])
def test_residual_route_matches_the_torch_route_small(
    cases, monkeypatch, dtype, tol, gated, start
):
    import _inkling2_norms_calls

    calls = _inkling2_norms_calls.count_kernels(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    inputs = cases.Inputs("cuda", dtype, seed=7)
    got = cases.residual_outputs(inputs, 3, 48, 2, start=start, gated=gated)
    assert calls["residual_add"] == calls["attn_res"] - gated == 1
    assert calls.get("gate_down", 0) == calls.get("gate_up", 0) == int(gated)
    used = dict(calls)
    monkeypatch.setenv(SWITCH, "0")
    inputs = cases.Inputs("cuda", dtype, seed=7)
    want = cases.residual_outputs(inputs, 3, 48, 2, start=start, gated=gated)
    assert calls == used, "the torch route launched a kernel"
    assert cases.rel_err(got[0], want[0]) <= tol
    assert torch.equal(got[1], want[1])


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@pytest.mark.parametrize("case", range(8))
@pytest.mark.parametrize("blocks", [0, 2])
def test_triton_route_matches_the_torch_route_small(
    cases, monkeypatch, dtype, tol, case, blocks
):
    import _inkling2_norms_calls

    case = cases.ROUTE_CASES[case]
    if case[3] and not blocks:
        blocks = 1
    calls = _inkling2_norms_calls.count_kernels(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    got = cases.route_outputs(cases.Inputs("cuda", dtype), case, 5, 48, blocks)
    assert calls.get("rms_norm", 0) >= 1 + blocks
    if case[1]:
        assert calls["attn_res"] == 1 + bool(case[3])
    if case[3]:
        # Five tokens: the gate kernels, not the pair norm and torch.bmm.
        assert calls["gate_down"] == calls["gate_up"] == calls["blend_rms_norm"] == 1
        assert "pair_rms_norm" not in calls
    if case[0] in ("local_attention", "global_attention"):
        # One launch for the mix and its norms.
        assert calls["rms_norm"] == 1 + blocks
    used = dict(calls)
    monkeypatch.setenv(SWITCH, "0")
    want = cases.route_outputs(cases.Inputs("cuda", dtype), case, 5, 48, blocks)
    assert calls == used, "the torch route launched a kernel"
    assert len(got) == len(want)
    for a, b in zip(got, want):
        assert a.is_cuda and cases.rel_err(a, b) <= tol, case[0]


def test_default_route_takes_the_kernels_on_decode_only_batches(cases, monkeypatch):
    """Switch unset: a forward that is not decode-only calls no kernel; a
    decode-only one does."""
    import _inkling2_norms_calls

    from vllm_sm70.models.inkling2_sm70 import norms

    monkeypatch.delenv(SWITCH, raising=False)
    calls = _inkling2_norms_calls.count_kernels(monkeypatch)
    inputs = cases.Inputs("cuda", torch.float32, seed=4)
    state, query, weight = (
        inputs.randn(3, 48),
        inputs.randn(1, 48),
        inputs.weight(1, 48),
    )
    for decode_only in (False, True):
        calls.clear()
        bank = norms.Bank(state, 1, decode_only=decode_only)
        bank.append(inputs.randn(3, 48))
        residual = norms.Residual(state, inputs.randn(3, 48), bank.triton)
        norms.sublayer_inputs(bank, residual, query, weight, cases.EPS, state.dtype)
        residual.add(inputs.randn(3, 48), state.dtype)
        if decode_only:
            assert calls == {"rms_norm": 1, "attn_res": 1, "residual_add": 1}
        else:
            assert calls == {}
