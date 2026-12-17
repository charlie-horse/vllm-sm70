# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 routing kernels (inkling2_sm70/ops/routing.py) on an SM70 GPU.

At the Inkling 2 Mini sizes (hidden 2304, 128 experts, top-8, route scale 8)
and decode batches of 1 to 8 tokens:
- the router GEMV against cuBLAS F.linear in fp32;
- ``route`` against the torch routing on CUDA (torch.topk's CUDA kernel),
  identical ids and weights within 1e-6, also on tied logits;
- the slot sort, offsets, row gather and ``combine`` against moe_tm.py;
- the grouped and the TurboMind module routes against the switch-off
  forward, and a CUDA graph of the fused routing captured with
  ``torch.cuda.set_sync_debug_mode("error")`` and replayed on new inputs.
At a small size (hidden 64, 8 experts, top-2) and at Mini, the same kernels
again, plus the lowest-id tie rule, the tiny checkpoint's recorded router,
``route_blocks`` and the module route of a large batch that is not
decode-only (VLLM_SM70_INKLING_MIXED_SMALL_OPS), and the module forward of
a small layer and of the tiny checkpoint's TurboMind layer without a host
sync. CPU checks: test_m12_inkling2_routing_cpu.py.

    pytest -m gpu sm70/tests/ops/test_m12_inkling2_routing_gpu.py
"""

from __future__ import annotations

import json
import pathlib
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

pytestmark = pytest.mark.gpu

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "models"))
import _inkling2_routing as cases
from inkling2_sync_guard import no_host_sync

HIDDEN, EXPERTS, TOP_K, SCALE = 2304, 128, 8, 8.0
INTERMEDIATE = 1152
TOKENS = [1, 2, 4, 8]
SWITCH = "VLLM_SM70_INKLING_FUSED_ROUTING"
MIXED_SWITCH = "VLLM_SM70_INKLING_MIXED_SMALL_OPS"
GROUPED_SWITCH = "VLLM_SM70_INKLING_GROUPED_MOE"
TINY = HERE.parent / "models" / "fixtures" / "inkling2_tiny"
TINY_CONTRACT = (64, 32, 8, 2)
MINI = (HIDDEN, EXPERTS, TOP_K, SCALE)
SMALL = (cases.SMALL_HIDDEN, cases.SMALL_EXPERTS, cases.SMALL_TOP_K, 2.0)


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    for name in (SWITCH, MIXED_SWITCH, GROUPED_SWITCH):
        monkeypatch.delenv(name, raising=False)
    torch.cuda.set_device(0)


def _routing():
    from vllm_sm70.models.inkling2_sm70.ops import routing

    return routing


def inputs(tokens, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, HIDDEN, generator=g).half().cuda()
    weight = (torch.randn(EXPERTS, HIDDEN, generator=g) / HIDDEN**0.5).cuda()
    bias = (torch.randn(EXPERTS, generator=g) * 0.05).cuda()
    return x, weight, bias


def padding(tokens, rows):
    flags = torch.zeros(tokens, dtype=torch.bool, device="cuda")
    flags[list(rows)] = True
    return flags


def max_abs_rel(out, ref):
    return float((out.float() - ref.float()).abs().max() / ref.float().abs().max())


@pytest.mark.parametrize("tokens", TOKENS)
def test_router_logits_match_cublas(tokens):
    x, weight, _ = inputs(tokens, tokens)
    got = _routing().router_logits(x, weight)
    want = torch.nn.functional.linear(x.float(), weight)
    assert float((got - want).abs().max()) <= 1e-5 * float(want.abs().max())


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("pad_id", [-1, EXPERTS])
def test_route_matches_the_torch_routing(tokens, pad_id):
    x, weight, bias = inputs(tokens, 10 + tokens)
    logits = torch.nn.functional.linear(x.float(), weight)
    flags = padding(tokens, [tokens - 1] if tokens > 1 else [])
    routed = _routing().route(logits, bias, TOP_K, SCALE, flags, pad_id=pad_id)
    want = cases.torch_route(logits, bias, TOP_K, SCALE, flags, pad_id)
    assert cases.check_route(routed, *want) <= cases.WEIGHT_TOL


@pytest.mark.parametrize("seed", range(6))
def test_ties_match_torch_topk_on_cuda(seed):
    logits = cases.tie_logits(8, EXPERTS, seed, "cuda")
    bias = torch.zeros(EXPERTS, device="cuda")
    if seed % 2:
        bias = cases.tie_logits(1, EXPERTS, seed + 10, "cuda")[0] * 0.5
    routed = _routing().route(logits, bias, TOP_K, SCALE, None, pad_id=EXPERTS)
    torch_ids = cases.torch_route(logits, bias, TOP_K, SCALE)
    lowest = cases.lowest_id_route(logits, bias, TOP_K, SCALE)
    assert torch.equal(torch_ids[0], lowest[0])  # torch.topk on CUDA: lowest id
    assert cases.check_route(routed, *torch_ids) <= cases.WEIGHT_TOL


@pytest.mark.parametrize("tokens", TOKENS)
def test_dispatch_and_combine_match_the_torch_sort(tokens):
    x, weight, bias = inputs(tokens, 20 + tokens)
    logits = _routing().router_logits(x, weight)
    flags = padding(tokens, [0] if tokens > 1 else [])
    routed, rows, sorted_ids, offsets = cases.run_dispatch(
        logits, bias, TOP_K, SCALE, flags, x, pad_id=EXPERTS
    )
    cases.check_dispatch(routed, x, rows, sorted_ids, offsets, EXPERTS)
    y = torch.randn(tokens * TOP_K, HIDDEN, device="cuda").half()
    out = torch.empty_like(x)
    _routing().combine(y, routed, EXPERTS, out)
    want = cases.combine_reference(y, routed, EXPERTS, torch.float32)
    assert float((out.float() - want).abs().max()) <= 2e-3 * float(want.abs().max())


def grouped_module():
    from vllm_sm70.models.inkling2_sm70 import moe

    config = SimpleNamespace(
        n_routed_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_experts_per_tok=TOP_K,
        route_scale=SCALE,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_SM70_INKLING_NVFP4_TM", "0")
        module = moe.Inkling2Sm70Experts(config, tp_size=2).cuda()
    g = torch.Generator().manual_seed(0)
    module.w13.copy_(torch.randn(module.w13.shape, generator=g) * 0.05)
    module.w2.copy_(torch.randn(module.w2.shape, generator=g) * 0.05)
    module.gate.weight.data.copy_(torch.randn(EXPERTS, HIDDEN, generator=g) / 48)
    module.gate.bias.data.copy_(torch.randn(EXPERTS, generator=g) * 0.05)
    return module


def tm_module():
    sys.path.insert(0, str(HERE.parent / "quant"))
    import test_m12_inkling2_nvfp4_tm_gpu as tm_test

    from vllm_sm70.models.inkling2_sm70 import moe, moe_tm

    if moe_tm.turbomind() is None:
        pytest.skip("_sm70_C lacks the TurboMind ops")
    module = grouped_module()
    module.tm_route = moe_tm.build(
        tm_test.random_codes("w13", INTERMEDIATE, HIDDEN, 1),
        tm_test.random_codes("w2", HIDDEN, INTERMEDIATE // 2, 2),
        device=torch.device("cuda"), gate_cap=4.0, up_cap=25.0, top_k=TOP_K,
    )  # fmt: skip
    assert isinstance(module, moe.Inkling2Sm70Experts)
    return module


def forward(module, x, flags):
    out = torch.full_like(x, float("nan"))
    module(x, out, flags)
    return out


@pytest.mark.parametrize("route", ["grouped", "turbomind"])
@pytest.mark.parametrize("tokens", TOKENS)
def test_module_forward_matches_the_switch_off_forward(monkeypatch, route, tokens):
    module = grouped_module() if route == "grouped" else tm_module()
    x = inputs(tokens, 30 + tokens)[0]
    flags = padding(tokens, [tokens - 1] if tokens > 1 else [])
    assert module._fused_routing(x)
    got = forward(module, x, flags)
    monkeypatch.setenv(SWITCH, "0")
    assert not module._fused_routing(x)
    want = forward(module, x, flags)
    assert max_abs_rel(got, want) <= 2e-3
    if tokens > 1:
        assert bool((got[-1] == 0).all())


@pytest.mark.parametrize("route", ["grouped", "turbomind"])
def test_fused_routing_captures_and_replays(route):
    module = grouped_module() if route == "grouped" else tm_module()
    tokens = 4
    x = inputs(tokens, 40)[0]
    flags = padding(tokens, [])
    out = torch.empty_like(x)
    module(x, out, flags)  # eager warmup (Triton compiles, tuning measures)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(graph):
            module(x, out, flags)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for seed in (41, 42):
        x.copy_(inputs(tokens, seed)[0])
        flags.copy_(padding(tokens, [seed % tokens]))
        graph.replay()
        want = forward(module, x, flags)
        assert torch.equal(out, want)


# --- small and Mini sizes: router -----------------------------------------------------


def sized_inputs(tokens, size, seed, dtype=torch.float16):
    """x [tokens, H] in `dtype`, fp32 gate weight [E, H] and bias [E] of
    `size` (H, E, k, scale), drawn on the CPU and moved to the GPU."""
    hidden, experts, _, _ = size
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, hidden, generator=g).to(dtype)
    weight = torch.randn(experts, hidden, generator=g) / hidden**0.5
    bias = torch.randn(experts, generator=g) * 0.05
    return x.cuda(), weight.cuda(), bias.cuda()


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("size", [SMALL, MINI], ids=["small", "mini"])
def test_router_logits_match_f_linear(dtype, size):
    x, weight, _ = sized_inputs(3, size, 0, dtype)
    got = _routing().router_logits(x, weight)
    want = torch.nn.functional.linear(x.float(), weight)
    assert got.dtype == torch.float32
    assert float((got - want).abs().max()) <= 2e-6 * max(1.0, float(want.abs().max()))


@pytest.mark.parametrize("tokens", [1, 2, 5, 8])
@pytest.mark.parametrize("size", [SMALL, MINI], ids=["small", "mini"])
@pytest.mark.parametrize("pad_id", [-1, None], ids=["pad-1", "padE"])
def test_route_and_padding_rows_match_the_torch_routing(tokens, size, pad_id):
    _, experts, top_k, scale = size
    pad_id = experts if pad_id is None else pad_id
    x, weight, bias = sized_inputs(tokens, size, tokens)
    logits = torch.nn.functional.linear(x.float(), weight)
    flags = padding(tokens, [tokens // 2] if tokens > 1 else [])
    routed = _routing().route(logits, bias, top_k, scale, flags, pad_id=pad_id)
    want = cases.torch_route(logits, bias, top_k, scale, flags, pad_id)
    assert cases.check_route(routed, *want) <= cases.WEIGHT_TOL
    if tokens > 1:
        assert bool((routed.ids[tokens // 2] == pad_id).all())
        assert bool((routed.weights[tokens // 2] == 0).all())
    assert routed.pos is None
    unpadded = _routing().route(logits, bias, top_k, scale, None, pad_id=pad_id)
    want = cases.torch_route(logits, bias, top_k, scale)
    assert cases.check_route(unpadded, *want) <= cases.WEIGHT_TOL


@pytest.mark.parametrize("size", [SMALL, MINI], ids=["small", "mini"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ties_keep_the_lowest_expert_id(size, seed):
    _, experts, top_k, scale = size
    tokens = 8 if top_k == 8 else 16
    logits = cases.tie_logits(tokens, experts, seed, "cuda")
    bias = torch.zeros(experts, device="cuda")
    if seed == 2:  # ties made of sigmoid + bias
        bias = cases.tie_logits(1, experts, seed + 10, "cuda")[0] * 0.5
    flags = padding(tokens, [3])
    routed = _routing().route(logits, bias, top_k, scale, flags, pad_id=experts)
    want = cases.lowest_id_route(logits, bias, top_k, scale, flags, experts)
    assert cases.check_route(routed, *want) <= cases.WEIGHT_TOL
    # Every row has a tie across the top-k edge, so this checks the rule.
    choice = (torch.sigmoid(logits) + bias).sort(dim=1, descending=True).values
    live = ~flags
    assert bool((choice[live, top_k - 1] == choice[live, top_k]).any())


def test_all_equal_logits_choose_the_first_experts():
    logits = torch.zeros(2, 128, device="cuda")
    bias = torch.zeros(128, device="cuda")
    routed = _routing().route(logits, bias, 8, 8.0, None, pad_id=128)
    assert routed.ids.tolist() == [list(range(8))] * 2
    ones = torch.ones(2, 8, device="cuda")
    assert torch.allclose(routed.weights, ones, atol=1e-6, rtol=0)


def test_tiny_checkpoint_router_end_to_end():
    """Layer 1's recorded router (the reference's fp32 routing of 20 real
    hidden states): same experts, weights within 1e-6, and a strictly
    positive gap at every top-k edge, so no tie rule decides a pick."""
    from safetensors.torch import load_file

    native = load_file(TINY / "model.safetensors", device="cuda")
    ops = load_file(TINY / "ops.safetensors", device="cuda")
    config = json.loads((TINY / "config.json").read_text())["text_config"]
    top_k, scale = config["num_experts_per_tok"], config["route_scale"]
    weight = native["model.llm.layers.1.mlp.gate.weight"].float()
    bias = native["model.llm.layers.1.mlp.gate.bias"].float()
    x = ops["router.0.in.hidden_states"]
    logits = _routing().router_logits(x, weight)
    assert float((logits - ops["router.0.out.0"]).abs().max()) <= 1e-5
    routed = _routing().route(logits, bias, top_k, scale, None, pad_id=-1)
    want = cases.by_id(ops["router.0.out.2"], ops["router.0.out.1"])
    assert cases.check_route(routed, *want) <= cases.WEIGHT_TOL
    choice = (torch.sigmoid(ops["router.0.out.0"]) + bias).sort(1, descending=True)
    gap = choice.values[:, top_k - 1] - choice.values[:, top_k]
    assert float(gap.min()) > 1e-4


# --- small and Mini sizes: route_blocks -----------------------------------------------


@pytest.mark.parametrize("tokens", [1, 15, 16, 17, 40])
@pytest.mark.parametrize("size", [SMALL, MINI], ids=["small", "mini"])
def test_route_blocks_match_the_torch_routing(tokens, size):
    _, experts, top_k, scale = size
    x, weight, bias = sized_inputs(tokens, size, 20 + tokens)
    logits = torch.nn.functional.linear(x.float(), weight)
    rows = [0, tokens // 2, tokens - 1] if tokens > 2 else []
    flags = padding(tokens, rows)
    for pad in (flags, None):
        weights, ids = _routing().route_blocks(
            logits, bias, top_k, scale, pad, pad_id=experts
        )
        assert ids.dtype == torch.int64 and weights.dtype == torch.float32
        want_ids, want_weights = cases.torch_route(logits, bias, top_k, scale, pad)
        assert torch.equal(ids, want_ids)
        assert float((weights - want_weights).abs().max()) <= cases.WEIGHT_TOL
    weights, ids = _routing().route_blocks(
        logits, bias, top_k, scale, flags, pad_id=experts
    )
    assert bool((ids[rows] == experts).all()) and bool((weights[rows] == 0).all())


def test_route_blocks_ties_keep_the_lowest_expert_id():
    _, experts, top_k, scale = SMALL
    logits = cases.tie_logits(33, experts, 3, "cuda")
    bias = torch.zeros(experts, device="cuda")
    weights, ids = _routing().route_blocks(logits, bias, top_k, scale, None, pad_id=-1)
    want_ids, want_weights = cases.lowest_id_route(logits, bias, top_k, scale)
    assert torch.equal(ids, want_ids)
    assert float((weights - want_weights).abs().max()) <= cases.WEIGHT_TOL


@pytest.mark.parametrize("decode_only", [False, True], ids=["mixed", "decode_only"])
def test_module_route_of_a_large_batch(monkeypatch, decode_only):
    """Above the slot bound, a batch that is not decode-only routes through
    route_blocks; VLLM_SM70_INKLING_MIXED_SMALL_OPS=0 and a decode-only
    batch keep the torch router. Same ids, weights within the tolerance."""
    module = cases.small_module(torch.float32, "cuda")
    tokens = 40
    x = sized_inputs(tokens, SMALL, 7)[0]
    flags = padding(tokens, [3, tokens - 1])
    calls = []
    launch = _routing().route_blocks
    monkeypatch.setattr(
        _routing(), "route_blocks", lambda *a, **k: calls.append(1) or launch(*a, **k)
    )
    logits, weights, ids = module.route(x, flags, decode_only)
    assert len(calls) == (0 if decode_only else 1)
    monkeypatch.setenv(MIXED_SWITCH, "0")
    want_logits, want_weights, want_ids = module.route(x, flags, decode_only)
    assert len(calls) == (0 if decode_only else 1)
    assert torch.equal(logits, want_logits)
    ids, weights = cases.by_id(ids, weights)
    assert torch.equal(ids, cases.by_id(want_ids, want_weights)[0])
    want = cases.by_id(want_ids, want_weights)[1]
    assert float((weights - want).abs().max()) <= cases.WEIGHT_TOL
    assert bool((ids[[3, tokens - 1]] == cases.SMALL_EXPERTS).all())


# --- small and Mini sizes: dispatch and combine ---------------------------------------


@pytest.mark.parametrize(
    "tokens, pad", [(1, ()), (3, (1,)), (8, (0, 7)), (4, (0, 1, 2, 3))]
)
@pytest.mark.parametrize("size", [SMALL, MINI], ids=["small", "mini"])
def test_dispatch_matches_the_torch_sort(tokens, pad, size):
    _, experts, top_k, scale = size
    x, weight, bias = sized_inputs(tokens, size, 10 + tokens)
    logits = torch.nn.functional.linear(x.float(), weight)
    if tokens == 8 and size is SMALL:  # ties: experts shared across tokens
        logits = cases.tie_logits(tokens, experts, 5, "cuda")
    flags = padding(tokens, pad)
    routed, rows, sorted_ids, offsets = cases.run_dispatch(
        logits, bias, top_k, scale, flags, x, pad_id=experts
    )
    want = cases.torch_route(logits, bias, top_k, scale, flags, experts)
    if tokens == 8 and size is SMALL:
        want = cases.lowest_id_route(logits, bias, top_k, scale, flags, experts)
    assert cases.check_route(routed, *want) <= cases.WEIGHT_TOL
    cases.check_dispatch(routed, x, rows, sorted_ids, offsets, experts)
    slots = tokens * top_k
    assert bool(torch.isnan(rows[slots:].float()).all())
    assert bool((sorted_ids[slots:] == -7).all())


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("dispatch", [False, True], ids=["by_token", "sorted"])
def test_combine_matches_the_index_add_sum(dtype, dispatch):
    hidden, experts, top_k, scale = SMALL
    tokens = 6
    x, weight, bias = sized_inputs(tokens, SMALL, 3)
    logits = torch.nn.functional.linear(x.float(), weight)
    flags = padding(tokens, [2])
    if dispatch:
        routed = cases.run_dispatch(logits, bias, top_k, scale, flags, x, experts)[0]
    else:
        routed = _routing().route(logits, bias, top_k, scale, flags, pad_id=-1)
    g = torch.Generator().manual_seed(4)
    y = (torch.randn(tokens * top_k, hidden, generator=g) * 3).to("cuda", dtype)
    # A padding slot's row is never added, whatever it holds.
    y[routed.pos[2] if dispatch else torch.arange(2 * top_k, 3 * top_k)] = float("inf")
    out = torch.full((tokens, hidden), float("nan"), dtype=dtype, device="cuda")
    got = _routing().combine(y, routed, experts, out)
    assert got is out
    want = cases.combine_reference(y, routed, experts, dtype)
    assert torch.equal(out, want)
    assert bool((out[2] == 0).all())


# --- small layer and tiny checkpoint: the module --------------------------------------


@pytest.fixture
def tiny_tm_module(monkeypatch):
    """Layer 1 (NVFP4) of the tiny checkpoint on the TurboMind route of
    moe_tm.py, its shape admitted, and the stage calls it makes. Compact
    slots take the TurboMind stage, not the NVFP4 GEMV."""
    from safetensors.torch import load_file

    from vllm_sm70.models.inkling2_sm70 import expert_weights as ew
    from vllm_sm70.models.inkling2_sm70 import (
        moe,
        moe_tm,
        quant_config,
        sm70_configs,
    )

    if moe_tm.turbomind() is None:
        pytest.skip("_sm70_C lacks the TurboMind ops")
    monkeypatch.setenv(moe_tm.SWITCH, "1")
    monkeypatch.setattr(
        moe_tm, "INKLING_CONTRACTS", moe_tm.INKLING_CONTRACTS | {TINY_CONTRACT}
    )
    monkeypatch.setattr(moe_tm, "INKLING_TP_SIZES", (1, 2))
    moe_tm.Workspace.clear()
    native = load_file(TINY / "model.safetensors")
    formats = quant_config.expert_formats(
        json.loads((TINY / "hf_quant_config.json").read_text())
    )
    config = sm70_configs.Inkling2LoopSm70MMConfig(
        **json.loads((TINY / "config.json").read_text())
    )
    module = moe.Inkling2Sm70Experts(config).cuda()
    module.load_expert_layer(
        ew.load_expert_layers(native, config, tp_size=1, tp_rank=0, formats=formats)[1]
    )
    prefix = "model.llm.layers.1.mlp.gate."
    module.gate.weight.data.copy_(native[prefix + "weight"])
    module.gate.bias.data.copy_(native[prefix + "bias"])
    assert module.tm_route is not None, module.tm_rejection
    module.tm_route.slot_gemv = False
    stage = module.tm_route.tm.nvfp4_moe_dense_stage_sm70_out
    stages = []

    def recorded(out, inp, offsets, ids, pw, ps, ne, k, n, g):
        stages.append((inp.shape[0], ne, k, n, offsets.clone(), ids.clone()))
        return stage(out, inp, offsets, ids, pw, ps, ne, k, n, g)

    module.tm_route.tm = types.SimpleNamespace(nvfp4_moe_dense_stage_sm70_out=recorded)
    yield module, stages
    moe_tm.Workspace.clear()


def tiny_hidden(tokens):
    """`tokens` rows of the tiny checkpoint's recorded router input."""
    from safetensors.torch import load_file

    x = load_file(TINY / "ops.safetensors")["router.0.in.hidden_states"]
    return x[torch.arange(tokens) % x.shape[0]].half().cuda()


@pytest.mark.parametrize("tokens", [1, 3, 8])
def test_small_grouped_module_forward(monkeypatch, tokens):
    module = cases.small_module(torch.float16, "cuda")
    x = sized_inputs(tokens, SMALL, tokens)[0]
    flags = padding(tokens, [tokens - 1] if tokens > 1 else [])
    assert module._fused_routing(x)
    calls = []
    monkeypatch.setattr(module, "route", lambda *a: calls.append(a))
    with no_host_sync():
        got = forward(module, x, flags)
    assert calls == []
    monkeypatch.undo()
    monkeypatch.setenv(SWITCH, "0")
    assert not module._fused_routing(x)
    want = forward(module, x, flags)
    assert max_abs_rel(got, want) <= 2e-3
    if tokens > 1:
        assert bool((got[-1] == 0).all())


@pytest.mark.parametrize("tokens", [1, 2, 8, 20, 40])
@pytest.mark.parametrize("compact", [True, False])
def test_tiny_turbomind_module_forward(monkeypatch, tiny_tm_module, tokens, compact):
    module, stages = tiny_tm_module
    top_k = module.top_k
    module.tm_route.compact = compact
    x = tiny_hidden(tokens)
    flags = padding(tokens, [0] if tokens > 1 else [])
    fused = module._fused_routing(x)
    assert fused is (tokens * top_k <= _routing().MAX_SLOTS)
    stages.clear()
    with no_host_sync():
        got = forward(module, x, flags)
    fused_stages = list(stages)
    monkeypatch.setenv(SWITCH, "0")
    assert not module._fused_routing(x)
    stages.clear()
    want = forward(module, x, flags)
    # The same stage calls: groups, offsets and expert ids.
    assert len(fused_stages) == len(stages) == 2
    for a, b in zip(fused_stages, stages, strict=True):
        assert a[:4] == b[:4]
        assert torch.equal(a[4], b[4]) and torch.equal(a[5], b[5])
    assert torch.equal(got, want) or max_abs_rel(got, want) <= 1e-3
    if tokens > 1:
        assert bool((got[0] == 0).all())


@pytest.mark.parametrize("route", ["grouped", "turbomind"])
def test_fused_forward_ops_do_not_depend_on_the_routing(monkeypatch, request, route):
    if route == "grouped":
        module = cases.small_module(torch.float16, "cuda")
    else:
        module = request.getfixturevalue("tiny_tm_module")[0]
        # A stage that runs the same ops for any routing.
        module.tm_route.tm = types.SimpleNamespace(
            nvfp4_moe_dense_stage_sm70_out=lambda out, *args: out.zero_()
        )
    traces = []
    for seed in (5, 6):
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(4, cases.SMALL_HIDDEN, generator=g).half().cuda()
        flags = padding(4, [seed - 5])
        trace: list = []
        out = torch.empty_like(x)
        with no_host_sync(trace):
            module(x, out, flags)
        traces.append(trace)
        assert bool(torch.isfinite(out).all())
    assert traces[0] == traces[1] and len(traces[0]) > 0
