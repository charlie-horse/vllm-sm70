# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 paged short-conv kernels (inkling2_sm70/ops/paged_conv.py)
on an SM70 GPU.

The scenarios of _inkling2_sconv.py, compiled for sm_70, against the torch
route on the same GPU: fp16 within 2e-3 and fp32 within 1e-5 of the largest
reference value, outputs and caches. Covered: prefill, decode, mixed and
verify batches, block-edge positions, short requests, padded metadata, a
row without a slot, the LBNHC view, static and dynamic convs. One launch
per short conv and per prologue K/V pair, no aten op that syncs the host,
and the kernels run with CUDA sync debugging at "error". A short conv plus
a prologue K/V pair captured in a CUDA graph replay a later decode step
with the metadata updated in place as the eager kernels do. The tiny model
on the kernels matches it on the torch convs.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_triton_sconv_gpu.py
"""

from __future__ import annotations

import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.gpu

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SWITCH = "VLLM_SM70_INKLING_TRITON_SCONV"
DTYPES = [
    pytest.param(torch.float32, 1e-5, id="fp32"),
    pytest.param(torch.float16, 2e-3, id="fp16"),
]
CONVS = pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])


@pytest.fixture
def cases(monkeypatch):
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
    import _inkling2_sconv

    from vllm_sm70.models.inkling2_sm70 import sconv

    monkeypatch.delenv(SWITCH, raising=False)
    assert sconv.on_triton(torch.zeros(1, device="cuda"))
    return _inkling2_sconv


def _routes(cases, monkeypatch, dtype, dynamic, steps, **kwargs):
    """(Triton route, torch route) outputs of `steps`; checks the launches."""
    import _inkling2_sconv_checks as checks

    launches = checks.counted_kernels(monkeypatch, stub=False)
    monkeypatch.delenv(SWITCH, raising=False)
    got = cases.run(cases.Weights("cuda", dtype, dynamic), steps, **kwargs)
    assert launches == {
        "_short_conv_kernel": 2 * len(steps),
        "_key_value_conv_kernel": len(steps),
    }
    monkeypatch.setenv(SWITCH, "0")
    want = cases.run(cases.Weights("cuda", dtype, dynamic), steps, **kwargs)
    assert launches["_key_value_conv_kernel"] == len(steps), "torch route launched"
    monkeypatch.delenv(SWITCH, raising=False)
    return got, want


def _check(cases, got, want, tol):
    import _inkling2_sconv_checks as checks

    checks.check(cases, got, want, tol)


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@CONVS
@pytest.mark.parametrize(
    "scenario", ["prefill", "decode", "boundary", "short", "mixed"]
)
@pytest.mark.parametrize("pad", [0, 3])
def test_triton_route_matches_the_torch_route(
    cases, monkeypatch, dtype, tol, dynamic, scenario, pad
):
    got, want = _routes(
        cases, monkeypatch, dtype, dynamic, cases.SCENARIOS[scenario], pad=pad
    )
    _check(cases, got, want, tol)


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@CONVS
@pytest.mark.parametrize(
    ("pad", "pad_metadata", "hole"),
    [(3, True, False), (3, False, False), (0, True, True), (2, True, True)],
    ids=["padded", "unpadded", "hole", "padded_hole"],
)
@pytest.mark.parametrize("scenario", ["decode", "mixed"])
def test_padding_rows_match_the_torch_route(
    cases, monkeypatch, dtype, tol, dynamic, pad, pad_metadata, hole, scenario
):
    steps = cases.SCENARIOS[scenario]
    got, want = _routes(
        cases, monkeypatch, dtype, dynamic, steps,
        pad=pad, pad_metadata=pad_metadata, hole=hole,
    )  # fmt: skip
    _check(cases, got, want, tol)
    if pad:
        for out in got[2:-2:4] + got[3:-2:4]:
            assert not out[-pad:].any()


@pytest.mark.parametrize(("dtype", "tol"), DTYPES)
@CONVS
@pytest.mark.parametrize("pad", [0, 8], ids=["unpadded", "padded"])
def test_decode_only_verify_matches_the_eager_torch_route(
    cases, monkeypatch, dtype, tol, dynamic, pad
):
    """Verify steps (8 tokens per request) marked decode-only, whose taps
    reach into the same request's rows, on the kernels against the eager
    torch ops."""
    steps = cases.SCENARIOS["verify"]
    monkeypatch.delenv(SWITCH, raising=False)
    weights = cases.Weights("cuda", dtype, dynamic)
    got = cases.run(weights, steps, pad=pad, decode_only=True)
    monkeypatch.setenv(SWITCH, "0")
    want = cases.run(cases.Weights("cuda", dtype, dynamic), steps, pad=pad)
    _check(cases, got, want, tol)


@CONVS
def test_lbnhc_cache_view_matches_the_torch_route(cases, monkeypatch, dynamic):
    steps = cases.SCENARIOS["mixed"]
    got, want = _routes(
        cases, monkeypatch, torch.float32, dynamic, steps, lbnhc=True, pad=1
    )
    assert got[-2].stride(1) == cases.Paged("cuda", torch.float32, lbnhc=True).head_size
    _check(cases, got, want, 1e-5)


def test_non_finite_row_of_another_request_stays_out_of_the_taps(cases, monkeypatch):
    """Request 0 has NaN inputs; request 1's outputs stay finite, in its
    prefill and in its decode that reads its taps from the cache."""
    from vllm_sm70.models.inkling2_sm70 import sconv

    monkeypatch.delenv(SWITCH, raising=False)
    paged = cases.Paged("cuda", torch.float32)
    weights = cases.Weights("cuda", torch.float32, False)
    for step in ([(0, 3), (1, 4)], [(0, 1), (1, 1)]):
        metadata, n = paged.batch(step)
        x = weights.randn(n, cases.HIDDEN)
        first = step[0][1]
        x[:first] = float("nan")
        out = torch.empty_like(x)
        with paged.forward(metadata):
            sconv.short_conv(x, weights.out_conv[False], paged.conv, 2, out)
        assert out[:first].isnan().all() and torch.isfinite(out[first:]).all()


@CONVS
@pytest.mark.parametrize(
    ("step", "pad"),
    [([(0, 1), (1, 1), (2, 1)], 0), ([(0, 1), (1, 1), (2, 5)], 3)],
    ids=["decode", "mixed_padded"],
)
def test_one_launch_and_no_host_sync_per_call(cases, monkeypatch, dynamic, step, pad):
    """With the kernels stubbed, a short conv runs no aten op at all and the
    prologue only the torch q/r ops: no sync, no data-dependent op."""
    import _inkling2_sconv_checks as checks

    monkeypatch.delenv(SWITCH, raising=False)
    launches = checks.counted_kernels(monkeypatch, stub=True)
    prologue_ops, static_ops, dynamic_ops = checks.one_step(
        cases, "cuda", dynamic, step, pad
    )
    assert launches == {"_short_conv_kernel": 2, "_key_value_conv_kernel": 1}
    assert static_ops == [] and dynamic_ops == []
    assert not checks.SYNC_OPS & set(prologue_ops), prologue_ops
    assert not {"index", "index_put", "index_put_"} & set(prologue_ops)


def test_model_on_the_kernels_matches_the_torch_route(cases, monkeypatch):
    """The tiny model in fp32: its prefill and two decode steps, every
    visit's state and the logits, on the kernels and on the torch convs."""
    import _inkling2_sconv_checks as checks

    sys.path.insert(0, str(HERE.parent / "models"))
    pytest.importorskip("safetensors")
    import inkling2_harness as hx
    import test_m12_inkling2_model_cpu as body

    length, prompt = 7, 5

    def run():
        generator = torch.Generator().manual_seed(5)
        vocab = body._raw_config()["text_config"]["unpadded_vocab_size"]
        ids = torch.randint(0, vocab, (length,), generator=generator)
        return engine.run(hx.decode_plan("a", length, prompt), {"a": ids})["a"]

    engine = body.Engine(device="cuda")
    launches = checks.counted_kernels(monkeypatch, stub=False)
    monkeypatch.delenv(SWITCH, raising=False)
    got = run()
    steps = 1 + length - prompt
    visits = len(engine.model.model.visits)
    assert launches == {
        "_short_conv_kernel": 2 * visits * steps,
        "_key_value_conv_kernel": visits * steps,
    }
    monkeypatch.setenv(SWITCH, "0")
    want = run()
    assert launches["_key_value_conv_kernel"] == visits * steps
    assert got.shape == want.shape
    assert float((got - want).abs().max()) <= 1e-4


def _decode_inputs(cases, weights, n):
    t = weights.randn
    kv = cases.KV_HEADS * cases.HEAD_DIM
    return {
        "x": t(n, cases.HIDDEN),
        "k": t(n, kv),
        "v": t(n, kv),
        "k_taps": t(n, cases.KV_HEADS * cases.TAPS),
        "v_taps": t(n, cases.KV_HEADS * cases.TAPS),
    }


def _launch(cases, weights, paged, metadata, inputs, out):
    """The kernels of one decode step: a static short conv and a dynamic
    K/V pair."""
    from vllm_sm70.models.inkling2_sm70.ops import paged_conv

    conv, attn = metadata["conv"], metadata["attn"]
    paged_conv.short_conv(
        inputs["x"], weights.out_conv[False], None, paged.conv_cache, conv,
        paged.stream_ranges[2], conv.num_actual_tokens, out,
    )  # fmt: skip
    paged_conv.key_value_conv(
        inputs["k"], inputs["v"], weights.k_conv, weights.v_conv,
        inputs["k_taps"], inputs["v_taps"], paged.conv_cache, conv,
        paged.stream_ranges[0], paged.stream_ranges[1], paged.kv_cache,
        attn.slot_mapping, conv.num_actual_tokens, qk_clip=cases.QK_CLIP,
        eps=cases.EPS,
    )  # fmt: skip


def test_kernels_never_sync_the_host(cases):
    weights = cases.Weights("cuda", torch.float16, True)
    paged = cases.Paged("cuda", torch.float16)
    paged.batch([(0, 40), (1, 3)])
    metadata, n = paged.batch([(0, 1), (1, 1), (2, 5)], pad=3)
    inputs = _decode_inputs(cases, weights, n + 3)
    out = torch.empty_like(inputs["x"])
    _launch(cases, weights, paged, metadata, inputs, out)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _launch(cases, weights, paged, metadata, inputs, out)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()


def test_graph_replay_matches_eager_launches(cases):
    weights = cases.Weights("cuda", torch.float16, True)
    paged = cases.Paged("cuda", torch.float16)
    # Finite history in place of a prefill run.
    paged.conv_cache.normal_()
    paged.kv_cache.zero_()
    paged.batch([(0, 40), (1, 33)])
    decode = [(0, 1), (1, 1)]
    steps = [paged.batch(decode)[0] for _ in range(3)]
    eager = cases.Paged("cuda", torch.float16)
    eager.conv_cache.copy_(paged.conv_cache)
    eager.kv_cache.copy_(paged.kv_cache)
    eager.conv.kv_cache, eager.attn.kv_cache = eager.conv_cache, eager.kv_cache
    inputs = [_decode_inputs(cases, weights, 2) for _ in steps]
    static = {name: t.clone() for name, t in inputs[0].items()}
    meta = {
        kind: type(steps[0][kind])(**{
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in vars(steps[0][kind]).items()
        })
        for kind in ("conv", "attn")
    }  # fmt: skip
    out = torch.empty_like(static["x"])
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        # Warm-up compiles the kernels; it writes slots that step 0 rewrites.
        _launch(cases, weights, paged, meta, static, out)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        _launch(cases, weights, paged, meta, static, out)
    for step, step_inputs in zip(steps, inputs):
        for kind in ("conv", "attn"):
            for key, value in vars(step[kind]).items():
                if torch.is_tensor(value):
                    getattr(meta[kind], key).copy_(value)
        for name, t in step_inputs.items():
            static[name].copy_(t)
        graph.replay()
        want = torch.empty_like(out)
        _launch(cases, weights, eager, step, step_inputs, want)
        torch.cuda.synchronize()
        assert torch.equal(out, want)
    assert torch.equal(paged.conv_cache, eager.conv_cache)
    assert torch.equal(paged.kv_cache, eager.kv_cache)
