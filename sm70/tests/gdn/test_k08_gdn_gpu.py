# SPDX-License-Identifier: Apache-2.0
"""GPU checks for the FlashQLA GDN kernels on SM70.

- The GDN ops are registered with CUDA kernels in the built _sm70_C, plus
  the column-group heuristic and torch.library.opcheck on schemas and fakes.
- Prefill route selection: on SM70 the OOT ChunkGatedDeltaRule routes to
  FlashQLA; VLLM_SM70_GDN_FLASHQLA_PREFILL=0 or a non-fp16 / non-128 tensor
  keeps upstream Triton/FLA.
- Exactness at the Qwen3.6 TP2 (H8/HV16) and Qwen3.8 TP2 (H8/HV24) shapes,
  varlen with 2 sequences: FlashQLA prefill and decode output and state vs
  upstream's fused_recurrent kernels, rel-L2 < 1e-3, and against a float64
  recurrence. Spec (MTP) decode the same way against upstream's
  fused_sigmoid_gating kernel, with strided a/b/mixed_qkv as the layer
  passes them, fp32 and fp16 state, accepted counts 1 and 2, and a padded
  sequence. The comparison with upstream's chunk_gated_delta_rule is
  opt-in (SM70_TEST_TRITON_CHUNK=1, minutes of ptxas per shape on sm_70)
  and runs in a spawned child with a timeout.
Run from the repo root: pytest -m gpu sm70/tests/gdn
"""

from __future__ import annotations

import pytest
from _gdn_helpers import mock_ctor_env

torch = pytest.importorskip("torch")
F = pytest.importorskip("torch.nn.functional")
from _gdn_ref import (  # noqa: E402
    D,
    SEQLENS,
    _prefill_inputs,
    errors_vs_fp64,
    ref_recurrence,
    rel_l2,
)

pytestmark = pytest.mark.gpu

TOL = 1e-3
SHAPES = [
    pytest.param(8, 16, id="qwen3.6-tp2-H8-HV16"),
    pytest.param(8, 24, id="qwen3.8-tp2-H8-HV24"),
]


# ------------------------------------------------------------- the ops


def test_ops_come_from_the_built_extension(gdn_gpu):
    from vllm_sm70 import _ext

    path = _ext.load().__file__
    assert path.endswith(".so"), path
    for name in (
        "gdn_forward_vlk_varlen_out",
        "gdn_decode_mixed_qkv_global_state",
        "gdn_decode_spec",
        "gdn_resolve_column_groups_per_block",
    ):
        assert gdn_gpu.has_op(name)


@pytest.mark.parametrize(
    "tokens, h, hv, groups",
    [
        (4096, 8, 16, 2),
        (2, 8, 16, 2),
        (4096, 8, 24, 2),
        (2048, 4, 12, 2),
        (10, 4, 12, 1),
        (10, 4, 8, 1),
        (5000, 4, 8, 4),
    ],
)
def test_column_groups_heuristic(gdn_gpu, tokens, h, hv, groups):
    assert gdn_gpu.gdn_resolve_column_groups_per_block(tokens, h, hv) == groups


def test_opcheck(gdn_gpu):
    h, hv = 8, 16
    q, k, v, g, beta, h0, cu = _prefill_inputs(h, hv)
    out = torch.empty_like(v)
    state = torch.empty_like(h0)
    torch.library.opcheck(
        torch.ops._sm70_C.gdn_forward_vlk_varlen_out.default,
        (out, state, q, k, v, g, beta, h0, cu, D**-0.5, False),
        test_utils=("test_schema", "test_faketensor"),
    )
    args = _decode_inputs(h, hv, [3, 5])
    torch.library.opcheck(
        torch.ops._sm70_C.gdn_decode_mixed_qkv_global_state.default,
        (
            args["mixed_qkv"],
            args["a"],
            args["b"],
            args["A_log"],
            args["dt_bias"],
            args["ssm_state"],
            args["state_indices"],
            args["out"],
            D**-0.5,
            True,
        ),
        test_utils=("test_schema", "test_faketensor"),
    )
    spec = _spec_inputs(h, hv, [[1, 2], [3, 4]], [1, 2])
    torch.library.opcheck(
        torch.ops._sm70_C.gdn_decode_spec.default,
        (*spec.values(), D**-0.5, 1.0, True),
        test_utils=("test_schema", "test_faketensor"),
    )


# ------------------------------------------------- prefill route selection


@pytest.fixture
def oot_gpu(monkeypatch, gdn_gpu):
    pytest.importorskip("vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn")
    from vllm.model_executor.custom_op import op_registry_oot

    m = mock_ctor_env(monkeypatch)
    monkeypatch.setattr(gdn_gpu, "_oot_class", None)
    monkeypatch.delitem(op_registry_oot, "ChunkGatedDeltaRule", raising=False)
    gdn_gpu.register_chunk_gated_delta_rule()
    yield m
    op_registry_oot.pop("ChunkGatedDeltaRule", None)


def test_volta_routes_prefill_to_flashqla(oot_gpu, gdn_gpu):
    op = oot_gpu.ChunkGatedDeltaRule()
    assert op.gdn_prefill_backend == "flashqla_sm70"
    q, k, v, g, beta, h0, cu = _prefill_inputs(8, 16)
    o, ht = op(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=False,
    )
    o2, ht2 = gdn_gpu.flashqla_chunk_gated_delta_rule(
        q, k, v, g, beta, h0, True, cu_seqlens=cu
    )
    torch.testing.assert_close(o, o2, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ht, ht2, rtol=1e-4, atol=1e-5)


def test_prefill_kill_switch_keeps_triton(monkeypatch, oot_gpu):
    monkeypatch.setenv("VLLM_SM70_GDN_FLASHQLA_PREFILL", "0")
    op = oot_gpu.ChunkGatedDeltaRule()
    assert op._forward_method.__name__ == "forward_native"


@pytest.mark.parametrize(
    "dtype, head_dim, reason",
    [(torch.bfloat16, 128, "dtype"), (torch.float16, 64, "head_dim")],
)
def test_non_qualifying_tensors_fall_back(gdn_gpu, dtype, head_dim, reason):
    q = torch.zeros(1, 4, 8, head_dim, dtype=dtype, device="cuda")
    v = torch.zeros(1, 4, 16, head_dim, dtype=dtype, device="cuda")
    g = torch.zeros(1, 4, 16, device="cuda")
    assert gdn_gpu.prefill_rejection(q, q, v, g, g, None) == reason


# ---------------------------------------------------------- exactness


@pytest.mark.parametrize("h, hv", SHAPES)
def test_prefill_matches_triton_recurrent_and_fp64(gdn_gpu, h, hv):
    """FlashQLA prefill vs upstream Triton fused_recurrent_gated_delta_rule
    (no tl.dot: compiles in seconds on sm_70) and a float64 recurrence.

    The fused_recurrent kernel reads each sequence's initial state from
    ssm_state_indices[n, 0] and stores every token's state to
    ssm_state_indices[n, t]; one slot per sequence for all t leaves the final
    state there (slot 0 is the null block)."""
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule,
    )

    q, k, v, g, beta, h0, cu = _prefill_inputs(h, hv)
    o, ht = gdn_gpu.flashqla_chunk_gated_delta_rule(
        q, k, v, g, beta, h0, True, cu_seqlens=cu
    )
    n_seq = len(SEQLENS)
    pool = torch.zeros((n_seq + 1, *h0.shape[1:]), device="cuda", dtype=h0.dtype)
    pool[1:] = h0
    slots = torch.arange(1, n_seq + 1, device="cuda", dtype=torch.int32)
    indices = slots[:, None].expand(n_seq, max(SEQLENS)).contiguous()
    o_tr, _ = fused_recurrent_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        scale=D**-0.5,
        initial_state=pool,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=indices,
        use_qk_l2norm_in_kernel=False,
    )
    errors = {
        "o vs triton recurrent": rel_l2(o, o_tr),
        "state vs triton recurrent": rel_l2(ht, pool[1:]),
        **errors_vs_fp64(q, k, v, g, beta, h0, cu, o, ht),
    }
    for key, err in errors.items():
        assert err < TOL, (key, errors)


CHUNK_ENV = "SM70_TEST_TRITON_CHUNK"
CHUNK_TIMEOUT_ENV = "SM70_TEST_TRITON_CHUNK_TIMEOUT"


@pytest.mark.parametrize("h, hv", SHAPES)
def test_prefill_matches_triton_chunk(gdn_gpu, h, hv):
    """FlashQLA prefill vs upstream Triton chunk_gated_delta_rule. Opt-in:
    on sm_70 its autotuned tl.dot (FMA-lowered) kernels take minutes of
    ptxas per shape. Runs in a spawned child (never fork after CUDA init)
    with a timeout, so a stuck compile fails the test instead of the run."""
    import multiprocessing as mp
    import os

    if os.environ.get(CHUNK_ENV) != "1":
        pytest.skip(
            f"set {CHUNK_ENV}=1 (and optionally {CHUNK_TIMEOUT_ENV}, s) to compare "
            "with the slow-to-compile upstream Triton chunk kernels"
        )
    import _gdn_ref

    timeout = float(os.environ.get(CHUNK_TIMEOUT_ENV, "1800"))
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_gdn_ref._child, args=(h, hv, child), daemon=True)
    proc.start()
    child.close()
    try:
        if not parent.poll(timeout):
            pytest.fail(f"Triton chunk comparison did not finish in {timeout:.0f} s")
        status, payload = parent.recv()
    finally:
        proc.join(timeout=10)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=10)
    assert status == "ok", payload
    for key, err in payload.items():
        assert err < TOL, (key, payload)


def _decode_inputs(h, hv, indices, slots=6, seed=1):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    T = len(indices)

    def rn(*s):
        return torch.randn(*s, generator=gen, device=dev)

    return dict(
        mixed_qkv=rn(T, 2 * h * D + hv * D).half(),
        a=rn(T, hv).half(),
        b=rn(T, hv).half(),
        A_log=torch.empty(hv, device=dev).uniform_(0, 2.7, generator=gen),
        dt_bias=rn(hv),
        ssm_state=0.1 * rn(slots, hv, D, D),
        state_indices=torch.tensor(indices, dtype=torch.int32, device=dev),
        out=torch.empty(T, hv, D, dtype=torch.float16, device=dev),
    )


def _ref_decode(args, h, hv):
    mixed = args["mixed_qkv"].double()
    q = F.normalize(mixed[:, : h * D].view(-1, h, D), dim=-1)
    k = F.normalize(mixed[:, h * D : 2 * h * D].view(-1, h, D), dim=-1)
    v = mixed[:, 2 * h * D :].view(-1, hv, D)
    x = args["a"].double() + args["dt_bias"].double()
    g = -args["A_log"].double().exp() * F.softplus(x)
    beta = args["b"].double().sigmoid()
    outs, states = [], []
    for t, slot in enumerate(args["state_indices"].tolist()):
        o, s = ref_recurrence(
            q[t : t + 1],
            k[t : t + 1],
            v[t : t + 1],
            g[t : t + 1],
            beta[t : t + 1],
            args["ssm_state"][slot],
            D**-0.5,
        )
        outs.append(o[0])
        states.append(s)
    return torch.stack(outs), torch.stack(states)


@pytest.mark.parametrize("h, hv", SHAPES)
def test_decode_matches_triton_and_fp64(gdn_gpu, h, hv):
    from vllm.third_party.flash_linear_attention.ops import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )

    indices = [3, 5]  # 2 requests
    args = _decode_inputs(h, hv, indices)
    tr_state = args["ssm_state"].clone()
    tr_out = torch.empty(len(indices), 1, hv, D, dtype=torch.float16, device="cuda")
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=args["mixed_qkv"],
        a=args["a"],
        b=args["b"],
        A_log=args["A_log"],
        dt_bias=args["dt_bias"],
        scale=D**-0.5,
        initial_state=tr_state,
        out=tr_out,
        ssm_state_indices=args["state_indices"],
        use_qk_l2norm_in_kernel=True,
    )
    o_ref, s_ref = _ref_decode(args, h, hv)
    before = args["ssm_state"].clone()
    assert gdn_gpu.flashqla_decode(**args) is True
    out, state = args["out"], args["ssm_state"]
    idx = torch.tensor(indices, device="cuda")
    errors = {
        "o vs triton": rel_l2(out, tr_out[:, 0]),
        "state vs triton": rel_l2(state[idx], tr_state[idx]),
        "o vs fp64": rel_l2(out, o_ref),
        "state vs fp64": rel_l2(state[idx], s_ref),
    }
    for key, err in errors.items():
        assert err < TOL, (key, errors)
    untouched = [i for i in range(state.shape[0]) if i not in indices]
    torch.testing.assert_close(state[untouched], before[untouched], rtol=0, atol=0)


def test_decode_null_and_pad_slots(gdn_gpu):
    """Slot 0 (NULL_BLOCK_ID) and -1 (PAD_SLOT_ID) write zeros, no state."""
    args = _decode_inputs(8, 16, [0, -1, 2])
    before = args["ssm_state"].clone()
    args["out"].fill_(1.0)
    assert gdn_gpu.flashqla_decode(**args) is True
    assert torch.count_nonzero(args["out"][:2]) == 0
    assert torch.count_nonzero(args["out"][2]) > 0
    keep = [0, 1, 3, 4, 5]
    torch.testing.assert_close(args["ssm_state"][keep], before[keep], rtol=0, atol=0)


def test_decode_kill_switch_runs_nothing(monkeypatch, gdn_gpu):
    monkeypatch.setenv("VLLM_SM70_GDN_DECODE_FLASHQLA", "0")
    args = _decode_inputs(8, 16, [3, 5])
    before = args["ssm_state"].clone()
    assert gdn_gpu.flashqla_decode(**args) is False
    torch.testing.assert_close(args["ssm_state"], before, rtol=0, atol=0)


# ------------------------------------------------------------ spec decode


def _spec_inputs(
    h, hv, slots_per_seq, accepted, width=2, slots=8, seed=2, state_dtype=torch.float32
):
    """Inputs as the layer passes them: mixed_qkv a column view of the qkvz
    projection, a and b column views of ba; one row of pages per sequence."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    T = width * len(slots_per_seq)

    def rn(*s):
        return torch.randn(*s, generator=gen, device=dev)

    qkv = 2 * h * D + hv * D
    ba = rn(T, 2 * hv).half()
    i32 = dict(dtype=torch.int32, device=dev)
    return dict(
        mixed_qkv=rn(T, qkv + hv * D).half()[:, :qkv],
        a=ba[:, hv:],
        b=ba[:, :hv],
        A_log=torch.empty(hv, device=dev).uniform_(0, 2.7, generator=gen),
        dt_bias=rn(hv),
        ssm_state=(0.1 * rn(slots, hv, D, D)).to(state_dtype),
        state_indices=torch.tensor(slots_per_seq, **i32),
        num_accepted=torch.tensor(accepted, **i32),
        cu_seqlens=torch.arange(0, T + 1, width, **i32),
        out=torch.empty(T, hv, D, dtype=torch.float16, device=dev),
    )


def _ref_spec(args, h, hv):
    """float64: each sequence runs its tokens from page [n, accepted - 1]."""
    mixed = args["mixed_qkv"].double()
    q = F.normalize(mixed[:, : h * D].view(-1, h, D), dim=-1)
    k = F.normalize(mixed[:, h * D : 2 * h * D].view(-1, h, D), dim=-1)
    v = mixed[:, 2 * h * D :].reshape(-1, hv, D)
    g = -args["A_log"].double().exp() * F.softplus(
        args["a"].double() + args["dt_bias"].double()
    )
    beta = args["b"].double().sigmoid()
    cu = args["cu_seqlens"].tolist()
    outs, states = [], {}
    for n, row in enumerate(args["state_indices"].tolist()):
        s, e = cu[n], cu[n + 1]
        h0 = args["ssm_state"][row[args["num_accepted"][n] - 1]]
        state = h0
        for t in range(s, e):
            o, state = ref_recurrence(
                q[t : t + 1],
                k[t : t + 1],
                v[t : t + 1],
                g[t : t + 1],
                beta[t : t + 1],
                state,
                D**-0.5,
            )
            outs.append(o[0])
            states[row[t - s]] = state
    return torch.stack(outs), states


def _run_spec(gdn_gpu, args):
    assert gdn_gpu.spec_decode_rejection(**args) is None
    gdn_gpu.gdn_decode_spec(*args.values(), D**-0.5, 1.0, True)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("h, hv", SHAPES)
def test_spec_decode_matches_triton_and_fp64(gdn_gpu, h, hv, state_dtype):
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )

    rows, accepted = [[1, 2], [3, 4], [5, 6]], [1, 2, 1]
    args = _spec_inputs(h, hv, rows, accepted, state_dtype=state_dtype)
    before = args["ssm_state"].clone()
    tr_state = args["ssm_state"].clone()
    T = args["mixed_qkv"].shape[0]
    mixed = args["mixed_qkv"]
    q = mixed[:, : h * D].reshape(1, T, h, D)
    k = mixed[:, h * D : 2 * h * D].reshape(1, T, h, D)
    v = mixed[:, 2 * h * D :].reshape(1, T, hv, D)
    tr_out, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=args["A_log"],
        a=args["a"],
        b=args["b"],
        dt_bias=args["dt_bias"],
        q=q,
        k=k,
        v=v,
        initial_state=tr_state,
        inplace_final_state=True,
        cu_seqlens=args["cu_seqlens"],
        ssm_state_indices=args["state_indices"],
        num_accepted_tokens=args["num_accepted"],
        use_qk_l2norm_in_kernel=True,
    )
    o_ref, s_ref = _ref_spec(args, h, hv)
    _run_spec(gdn_gpu, args)
    out, state = args["out"], args["ssm_state"]
    written = sorted(s_ref)
    idx = torch.tensor(written, device="cuda")
    errors = {
        "o vs triton": rel_l2(out, tr_out[0]),
        "state vs triton": rel_l2(state[idx], tr_state[idx]),
        "o vs fp64": rel_l2(out, o_ref),
        "state vs fp64": rel_l2(state[idx], torch.stack([s_ref[i] for i in written])),
    }
    tol = TOL if state_dtype == torch.float32 else 5e-3
    for key, err in errors.items():
        assert err < tol, (key, errors)
    untouched = [i for i in range(state.shape[0]) if i not in written]
    torch.testing.assert_close(state[untouched], before[untouched], rtol=0, atol=0)


def test_spec_decode_null_pad_and_empty_sequences(gdn_gpu):
    """A start page of 0 (NULL_BLOCK_ID) or -1 (PAD_SLOT_ID) writes zero
    outputs and no state; an empty sequence (CUDA-graph padding) writes
    nothing; a pad page after a token skips only that state write."""
    args = _spec_inputs(8, 16, [[0, 0], [-1, -1], [3, -1], [5, 6]], [1, 1, 1, 1])
    args["cu_seqlens"] = torch.tensor([0, 2, 4, 6, 6], dtype=torch.int32, device="cuda")
    before = args["ssm_state"].clone()
    args["out"].fill_(1.0)
    _run_spec(gdn_gpu, args)
    out, state = args["out"], args["ssm_state"]
    assert torch.count_nonzero(out[:4]) == 0
    assert torch.count_nonzero(out[4:6]) > 0
    assert not torch.equal(state[3], before[3])
    keep = [0, 1, 2, 4, 5, 6, 7]
    torch.testing.assert_close(state[keep], before[keep], rtol=0, atol=0)


def test_spec_decode_is_graph_capturable(gdn_gpu):
    args = _spec_inputs(8, 16, [[1, 2], [3, 4]], [1, 2])
    eager = {k: v.clone() for k, v in args.items()}
    _run_spec(gdn_gpu, eager)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        state0 = args["ssm_state"].clone()
        with torch.cuda.graph(graph, stream=stream):
            gdn_gpu.gdn_decode_spec(*args.values(), D**-0.5, 1.0, True)
        args["ssm_state"].copy_(state0)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(args["out"], eager["out"], rtol=0, atol=0)
    torch.testing.assert_close(args["ssm_state"], eager["ssm_state"], rtol=0, atol=0)
