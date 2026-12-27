# SPDX-License-Identifier: Apache-2.0
"""Tiny Qwen4 checks for test_q4_qwen4_model_cpu.py, each run in its own
process (``python qwen4_tiny.py <check>``): they swap vLLM's platform to
CPU and set up a TP world of one, which must not leak into other tests.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace

import torch

DATA = pathlib.Path(__file__).resolve().parent / "data" / "qwen4_35b_a3b"
BLOCK = 8
RATIO = 4


def tiny_config(budget: int, ple: bool = False) -> dict:
    cfg = json.loads((DATA / "config.json").read_text())
    text = cfg["text_config"]
    text.update(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        indexer_n_heads=2, indexer_head_dim=16, indexer_budget=budget,
        indexer_compress_ratio=RATIO, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=32,
        shared_expert_intermediate_size=32, hc_lowrank=8,
        ple_layer_ids=[2] if ple else [], ple_embed_dim=64, ngram_vocab_size_base=1000,
        split_ngram_parts=4, make_ngram_vocab_size_divisible_by=8,
        vocab_size=256, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        max_position_embeddings=4096,
    )  # fmt: skip
    text["rope_parameters"]["mrope_section"] = [2, 1, 1]
    cfg["vision_config"].update(
        depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64
    )
    return cfg


def build(
    dtype: torch.dtype,
    budget: int = 8,
    ple: bool = False,
    tokenizer: str | None = None,
    speculative_config: dict | None = None,
    model_weights: str = "",
    kv_cache_dtype: str = "auto",
    indexer_kv_dtype: str = "auto",
    config_format: str = "auto",
    load_format: str = "auto",
):
    """(vllm_config, model) for the tiny config, on CPU, TP 1. With a
    `tokenizer` folder the vision tower is built too."""
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    old = vllm.platforms.current_platform
    vllm.platforms._current_platform = cpu = CpuPlatform()
    # Modules imported before the swap hold the old platform object.
    for module in list(sys.modules.values()):
        if getattr(module, "current_platform", None) is old:
            module.current_platform = cpu
    import vllm_sm70

    vllm_sm70.register()
    import vllm.triton_utils
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import set_default_torch_dtype

    # CI's CPU env has no triton-cpu; the tiny model needs none, so pass that check.
    def check_and_update_config(vllm_config, _orig=cpu.check_and_update_config):
        had, vllm.triton_utils.HAS_TRITON = vllm.triton_utils.HAS_TRITON, True
        try:
            return _orig(vllm_config)
        finally:
            vllm.triton_utils.HAS_TRITON = had

    cpu.check_and_update_config = check_and_update_config
    path = pathlib.Path(tempfile.mkdtemp())
    (path / "config.json").write_text(json.dumps(tiny_config(budget, ple)))
    config = EngineArgs(
        model=str(path), dtype=str(dtype).removeprefix("torch."),
        tokenizer=tokenizer, skip_tokenizer_init=tokenizer is None,
        max_model_len=256, enforce_eager=True,
        block_size=BLOCK, max_num_batched_tokens=256, max_num_seqs=4,
        limit_mm_per_prompt={"image": int(tokenizer is not None), "video": 0},
        speculative_config=speculative_config, model_weights=model_weights,
        kv_cache_dtype=kv_cache_dtype,
        attention_config={"indexer_kv_dtype": indexer_kv_dtype},
        config_format=config_format,
        load_format=load_format,
    ).create_engine_config()  # fmt: skip
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(dtype):
        init_distributed_environment(1, 0, f"file://{path}/dist", 0, "gloo")
        initialize_model_parallel(1, 1)
        model = cls(vllm_config=config, prefix="")
    return config, model


def build_draft(config, dtype: torch.dtype):
    """The draft model of a `build` config with a speculative config."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.utils.torch_utils import set_default_torch_dtype

    spec = config.speculative_config
    with set_current_vllm_config(config), set_default_torch_dtype(dtype):
        return initialize_model(
            spec.apply_draft_overrides(config), model_config=spec.draft_model_config
        )


def check_params() -> None:
    from vllm_sm70.models.qwen4_sm70.model import Qwen4Sm70ForConditionalGeneration
    from vllm_sm70.models.qwen4_sm70.qsa_layer import Qwen4Sm70QSAAttention

    _, model = build(torch.float16)
    assert type(model) is Qwen4Sm70ForConditionalGeneration
    layers = model.language_model.model.layers
    assert isinstance(layers[1].self_attn, Qwen4Sm70QSAAttention)
    bf16 = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    bf16 += [n for n, b in model.named_buffers() if b.dtype == torch.bfloat16]
    assert not bf16, bf16
    hc = [p.dtype for n, p in model.named_parameters() if "hyper_connection" in n]
    assert hc and set(hc) == {torch.float16}
    # The swaps are undone after the build.
    from vllm.models.qwen4_exp.nvidia import model as up_model
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention

    assert up_model.Qwen4ExpQSAAttention is Qwen4ExpQSAAttention


def check_gguf_table() -> None:
    """From GGUF, the n-gram table is the attachable stand-in, no table."""
    from vllm_sm70.models.qwen4_sm70 import model as sm70_model
    from vllm_sm70.models.qwen4_sm70.ngram_table import Qwen4Sm70NGramTable

    sm70_model.is_gguf = lambda model_config: True
    _, model = build(torch.float16, ple=True)
    tables = [m for m in model.modules() if isinstance(m, Qwen4Sm70NGramTable)]
    assert len(tables) == 1 and tables[0].table is None
    assert tables[0].embedding_dim * 16 == 64  # 2 orders x 8 heads
    # Upstream's owner loads its hash buffers around the stand-in.
    owner = next(
        m for m in model.modules() if getattr(m, "ngram_embedding", None) is tables[0]
    )
    buffers = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
    weights = [(n, getattr(owner, n).clone()) for n in buffers]
    assert owner.load_weights(weights) == set(buffers)


def _oracle(layer, positions, hidden, budget, picked, layout=None):
    """Dense QSA of one request from position 0: indexer over pooled keys,
    top blocks plus the tail as a mask on gated causal attention. ``picked``
    holds the layer's blocks per row; they must be a top set of the oracle's
    scores (relu sums tie at 0), and the mask uses them. ``positions`` are
    the RoPE positions of the main attention ([T] or MRoPE [3, T]); the
    mask and the indexer use each token's sequence index. With a PackedKV
    ``layout``, K, V (and packed raw indexer keys) go through its NVFP4
    round trip first."""
    from vllm_sm70.models.qwen4_sm70 import reference as ops
    from vllm_sm70.models.qwen4_sm70.qsa_layer import apply_rope_1d

    ix = layer.indexer
    n, di = hidden.shape[0], ix.index_head_dim
    qkv, _ = layer.qkv_proj(hidden)
    pqk, _ = layer.indexer.index_qk_proj(hidden)
    q, k, v, gate = layer._project_qkv_gate(qkv, positions)
    q = q.view(n, layer.num_heads, -1).float()
    k = k.view(n, layer.num_kv_heads, -1).float()
    v = v.view(n, layer.num_kv_heads, -1).float()
    q_idx, raw = pqk.split([ix.index_n_heads * di, di], -1)
    if layout is not None:
        from vllm_sm70.models.qwen4_sm70 import kv_nvfp4 as fp4

        def trip(x, s):
            return fp4.nvfp4_dequantize(*fp4.nvfp4_quantize(x, s), s)

        k = trip(k, layout.k_scale).to(hidden.dtype).float()
        v = trip(v, layout.v_scale).to(hidden.dtype).float()
        if layout.index_fp4:
            raw = trip(raw, layout.index_scale).to(hidden.dtype)
    q_idx = ops._rms_gemma(q_idx.view(n, -1, di), ix.q_layernorm.weight, 1e-6)
    seq = torch.arange(n)
    q_idx = apply_rope_1d(layer.rotary_emb, seq, q_idx.to(hidden.dtype)).float()
    nb = n // RATIO
    first = torch.arange(nb) * RATIO
    pooled = ops.pool_block_keys(
        raw[: nb * RATIO].view(nb, RATIO, di), ix.k_layernorm.weight, 1e-6,
        lambda x, p: apply_rope_1d(layer.rotary_emb, p, x[:, None])[:, 0], first,
    ).float()  # fmt: skip
    group = layer.num_heads // layer.num_kv_heads
    out = torch.zeros(n, layer.num_heads, q.shape[-1])
    for t in range(n):
        vis = (t + 1) // RATIO
        keep = set(range(vis * RATIO, t + 1))
        if vis:
            s = (q_idx[t] @ pooled[:vis].T).clamp_min(0).sum(0)
            chosen = picked[t]
            assert len(chosen) == min(vis, budget // RATIO), (t, chosen)
            rest = [b for b in range(vis) if b not in chosen]
            if rest:
                slack = 1e-3 * (1.0 + float(s.abs().max()))
                assert min(s[chosen]) >= max(s[rest]) - slack, (t, s, chosen)
            for b in chosen:
                keep |= set(range(b * RATIO, b * RATIO + RATIO))
        idx = torch.tensor(sorted(keep))
        for h in range(layer.num_heads):
            p = torch.softmax(layer.scaling * (k[idx, h // group] @ q[t, h]), 0)
            out[t, h] = p @ v[idx, h // group]
    out = out * torch.sigmoid(gate.view(n, layer.num_heads, -1).float())
    o, _ = layer.o_proj(out.view(n, -1).to(hidden.dtype))
    return o


def _fake_capture() -> list:
    """Make every eager_break_during_capture call see a breakable CUDA graph
    capture that records its eager segments (returned list) and runs them."""
    from vllm.compilation import breakable_cudagraph as bc

    segments: list = []

    class Capture:
        _capturing = True

        def add_eager(self, fn):
            segments.append(fn)
            return fn()

    bc.BreakableCUDAGraphCapture.current = staticmethod(lambda: Capture())
    bc._weak_ref_capture_arg = lambda a: a  # needs vLLM's CUDA ops
    return segments


def _tiny_layer(dtype: torch.dtype, budget: str, cache: str):
    """(QSA layer of the tiny model with random weights, generator)."""
    kv = "auto" if cache == "auto" else "nvfp4"
    index = "nvfp4" if cache == "nvfp4-index" else "auto"
    _, model = build(dtype, int(budget), kv_cache_dtype=kv, indexer_kv_dtype=index)
    layer = model.language_model.model.layers[1].self_attn
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in layer.parameters():
            p.copy_(torch.randn(p.shape, generator=gen) * 0.2)
    # CPUs with AMX would take a packed-weight path that needs vLLM's
    # compiled ops; the plain torch matmul path works on every CPU.
    from vllm.model_executor.layers import utils as layer_utils

    layer_utils.check_cpu_sgl_kernel = lambda *args: False
    for module in layer.modules():
        method = getattr(module, "quant_method", None)
        if method is not None:
            method.process_weights_after_loading(module)
    return layer, gen


def _zero_cache(layer, dtype: torch.dtype, cache: str) -> None:
    """A zeroed 10-page KV cache for ``layer``."""
    layout = layer.kv_layout
    if layout is None:
        hkv = layer.num_kv_heads + 1
        shape = (10, hkv, BLOCK, 2 * layer.head_dim)
        layer.kv_cache = torch.zeros(shape, dtype=dtype)
    else:
        assert layout.index_fp4 == (cache == "nvfp4-index")
        shape = (10, 1, BLOCK, layout.row_bytes)
        layer.kv_cache = torch.zeros(shape, dtype=torch.uint8)


def check_layer_forward(
    dtype_name: str,
    budget: str,
    kind: str = "text",
    cache: str = "auto",
    capture: str = "none",
) -> None:
    """kind "image": MRoPE positions of text, a 2x4 image grid, then text,
    so the RoPE positions fall behind the sequence index after the image.
    cache "nvfp4": packed K and V; "nvfp4-index": the raw indexer key too.
    capture "break": each step runs under a (fake) breakable graph capture,
    where the attention must be one eager segment that fills the output."""
    from vllm_sm70.models.qwen4_sm70 import qsa_layer

    segments = _fake_capture() if capture == "break" else None
    dtype = getattr(torch, dtype_name)
    layer, gen = _tiny_layer(dtype, budget, cache)
    pages, total = 6, 19  # prefill 15 tokens, then 4 one-token decode steps
    layout = layer.kv_layout
    assert (layout is None) == (cache == "auto")
    _zero_cache(layer, dtype, cache)
    table = torch.tensor([[7, 2, 9, 0, 4, 5, 1, 3][:pages]], dtype=torch.int32)
    hidden = (torch.randn(total, 64, generator=gen) * 0.5).to(dtype)
    positions = torch.arange(total)
    if kind == "image":
        grid = torch.stack(
            [torch.zeros(8), torch.arange(8) // 4, torch.arange(8) % 4]
        ).long()
        positions = torch.cat(
            [
                torch.arange(4).expand(3, 4),
                4 + grid,
                (8 + torch.arange(total - 12)).expand(3, -1),
            ],
            dim=1,
        )

    def slot(p):
        return int(table[0, p // BLOCK]) * BLOCK + p % BLOCK

    from vllm_sm70.models.qwen4_sm70 import reference as ops

    picked: list[list[int]] = []
    select = ops.qsa_select_ref

    def recording_select(scores, visible, pos, token_topk, ratio):
        packed = select(scores, visible, pos, token_topk, ratio)
        for row, vis in zip(packed.tolist(), visible.tolist()):
            n = min(vis, token_topk // ratio) * ratio
            picked.append(sorted({x // ratio for x in row[:n]}))
        return packed

    ops.qsa_select_ref = recording_select
    outs = []
    # Decode steps carry one padding row (slot -1), as a CUDA graph batch
    # does; it may only write into page 0, vLLM's null block.
    for start, end in [(0, 15), (15, 16), (16, 17), (17, 18), (18, 19)]:
        pad = int(end - start == 1)
        md = SimpleNamespace(
            num_actual_tokens=end - start + pad,
            slot_mapping=torch.tensor(
                [slot(p) for p in range(start, end)] + [-1] * pad
            ),
            query_start_loc=torch.tensor([0, end - start], dtype=torch.int32),
            seq_lens=torch.tensor([end], dtype=torch.int32),
            max_seq_len=end,
            block_table=table,
        )
        ctx = SimpleNamespace(attn_metadata={layer.layer_name: md})
        qsa_layer.get_forward_context = lambda c=ctx: c
        pos = torch.cat([positions[..., start:end], positions[..., :pad]], dim=-1)
        with torch.no_grad():
            outs.append(
                layer(pos, torch.cat([hidden[start:end], hidden[:pad]]))[: end - start]
            )
        if segments is not None:
            assert len(segments) == len(outs), (len(segments), len(outs))
        del picked[len(picked) - pad :]  # the padding row's selection
    got = torch.cat(outs).float()
    untouched = [p for p in range(layer.kv_cache.shape[0]) if p not in (0, 7, 2, 9)]
    assert not layer.kv_cache[untouched].any()
    with torch.no_grad():
        want = _oracle(layer, positions, hidden, int(budget), picked, layout)
        want = want.float()
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    err = (got - want).abs().max().item()
    assert torch.isfinite(got).all() and err <= tol * max(
        1.0, want.abs().max().item()
    ), err


# Mixed steps of three requests (A, B, C): (request, first position, rows)
# in batch order. With MIN_ROWS = 6, A's and B's chunks of 6+ rows take
# SDPA when routed; the decode-sized requests take the sparse op.
MIXED_STEPS = [
    [("C", 0, 2), ("B", 0, 7)],
    [("B", 7, 1), ("A", 0, 10), ("C", 2, 3)],
    [("A", 10, 8), ("B", 8, 2), ("C", 5, 1)],
    [("C", 6, 1), ("B", 10, 3), ("A", 18, 1)],
]
MIXED_PAGES = {"A": [7, 2, 9], "B": [4, 5], "C": [1, 3]}


def check_layer_mixed(dtype_name: str, cache: str, route: str) -> None:
    """Mixed prefill and decode steps (MIXED_STEPS, one padding row each)
    match the dense oracle per request. route "on": metadata from
    qsa_backend, SDPA only for the long requests and no host read inside
    it. route "off": VLLM_SM70_QWEN4_QSA_ROUTE_ROWS=0, the plain Triton
    backend and SDPA for every whole step."""
    import os

    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionMetadata,
    )

    from vllm_sm70.models.qwen4_sm70 import qsa_backend, qsa_layer, qsa_sdpa
    from vllm_sm70.models.qwen4_sm70 import reference as ops

    if route == "off":
        os.environ[qsa_sdpa.ROUTE_SWITCH] = "0"
    dtype = getattr(torch, dtype_name)
    layer, gen = _tiny_layer(dtype, "8", cache)
    backend = layer.get_attn_backend()
    want_backend = qsa_backend.Qwen4QSABackend
    assert backend is (TritonAttentionBackend if route == "off" else want_backend)
    _zero_cache(layer, dtype, cache)
    qsa_sdpa.MIN_ROWS = 6
    names = sorted(MIXED_PAGES)
    width = max(map(len, MIXED_PAGES.values()))
    table = torch.zeros((len(names), width), dtype=torch.int32)
    for r, name in enumerate(names):
        table[r, : len(MIXED_PAGES[name])] = torch.tensor(MIXED_PAGES[name])
    total = {name: 0 for name in names}
    for step in MIXED_STEPS:
        for name, first, rows in step:
            assert first == total[name]
            total[name] += rows
    hidden = {
        n: (torch.randn(total[n], 64, generator=gen) * 0.5).to(dtype) for n in names
    }

    picked: dict[str, list] = {n: [] for n in names}
    step_rows: list = []
    select = ops.qsa_select_ref

    def recording_select(scores, visible, pos, token_topk, ratio):
        packed = select(scores, visible, pos, token_topk, ratio)
        for row, vis in zip(packed.tolist(), visible.tolist()):
            n = min(vis, token_topk // ratio) * ratio
            step_rows.append(sorted({x // ratio for x in row[:n]}))
        return packed

    ops.qsa_select_ref = recording_select
    calls: list = []
    sdpa = qsa_sdpa.qsa_sparse_attention_sdpa

    def no_host(*a, **k):
        raise AssertionError("SDPA read the device on the host")

    def recording_sdpa(q, *args, **kw):
        calls.append(("sdpa", q.shape[0]))
        if route == "off":
            return sdpa(q, *args, **kw)
        saved = {m: getattr(torch.Tensor, m) for m in ("tolist", "item", "__int__")}
        for m in saved:
            setattr(torch.Tensor, m, no_host)
        try:
            return sdpa(q, *args, **kw)
        finally:
            for m, f in saved.items():
                setattr(torch.Tensor, m, f)

    qsa_sdpa.qsa_sparse_attention_sdpa = recording_sdpa

    def recording(fn):
        def run(q, *args):
            calls.append(("sparse", q.shape[0]))
            return fn(q, *args)

        return run

    for op in ("qsa_sparse_attention", "qsa_sparse_attention_nvfp4"):
        setattr(ops, op, recording(getattr(ops, op)))

    got = {n: [] for n in names}
    for step in MIXED_STEPS:
        order = [names.index(name) for name, _, _ in step]
        lens = [rows for _, _, rows in step]
        qsl = torch.tensor(
            [0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32
        )
        seq = torch.tensor([first + rows for _, first, rows in step], dtype=torch.int32)
        n = int(qsl[-1]) + 1  # one padding row (slot -1), joined to the last request

        def slot(name, p):
            return MIXED_PAGES[name][p // BLOCK] * BLOCK + p % BLOCK

        slots = [slot(nm, p) for nm, f, r in step for p in range(f, f + r)] + [-1]
        hid = torch.cat(
            [hidden[nm][f : f + r] for nm, f, r in step] + [hidden["A"][:1]]
        )
        pos = torch.cat(
            [torch.arange(f, f + r) for _, f, r in step] + [torch.zeros(1).long()]
        )
        cm = CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl.clone(),
            seq_lens=seq,
            num_reqs=len(step),
            num_actual_tokens=n,
            max_query_len=max(lens),
            max_seq_len=int(seq.max()),
            block_table_tensor=table[order],
            slot_mapping=torch.tensor(slots),
            seq_lens_cpu_upper_bound=seq.clone(),
        )
        base = TritonAttentionMetadata(
            num_actual_tokens=n, max_query_len=max(lens), query_start_loc=qsl,
            max_seq_len=int(seq.max()), seq_lens=seq, block_table=table[order],
            slot_mapping=torch.tensor(slots), seq_threshold_3D=0,
            num_par_softmax_segments=0, softmax_segm_output=None,
            softmax_segm_max=None, softmax_segm_expsum=None, causal=True,
        )  # fmt: skip
        md = base if route == "off" else qsa_backend.with_spans(base, cm)
        ctx = SimpleNamespace(attn_metadata={layer.layer_name: md})
        qsa_layer.get_forward_context = lambda c=ctx: c
        calls.clear()
        step_rows.clear()
        with torch.no_grad():
            out = layer(pos, hid)
        if route == "off":
            assert calls == [("sdpa", n)], calls
        else:
            want = []
            for (_, _, rows), last in zip(step, [False] * (len(step) - 1) + [True]):
                kind = "sdpa" if rows >= qsa_sdpa.MIN_ROWS else "sparse"
                rows += int(last)  # the padding row
                if want and want[-1][0] == kind == "sparse":
                    want[-1] = (kind, want[-1][1] + rows)
                elif kind == "sdpa" and last:
                    want += [(kind, rows - 1), ("sparse", 1)]
                else:
                    want.append((kind, rows))
            assert calls == want, (calls, want)
        at = 0
        for name, _, rows in step:
            got[name].append(out[at : at + rows])
            picked[name] += step_rows[at : at + rows]
            at += rows
    layout = layer.kv_layout
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    for name in names:
        with torch.no_grad():
            want = _oracle(
                layer, torch.arange(total[name]), hidden[name], 8, picked[name], layout
            ).float()
        err = (torch.cat(got[name]).float() - want).abs().max().item()
        assert err <= tol * max(1.0, want.abs().max().item()), (name, err)


def check_kv_spec() -> None:
    """With nvfp4 the QSA spec counts one packed row per token; with
    VLLM_SM70_QWEN4_KV_NVFP4=0 it is the fp16 cache with the extra head."""
    import os

    config, model = build(torch.float16, kv_cache_dtype="nvfp4")
    layer = model.language_model.model.layers[1].self_attn
    spec = layer.get_kv_cache_config(config).spec
    fp16_row = 2 * (layer.num_kv_heads + 1) * 2 * layer.head_dim
    if os.environ.get("VLLM_SM70_QWEN4_KV_NVFP4") == "0":
        assert layer.kv_layout is None and spec.dtype == torch.float16
        assert spec.page_size_bytes == BLOCK * fp16_row
        return
    row = layer.kv_layout.row_bytes
    assert spec.dtype == torch.uint8 and spec.page_size_bytes == BLOCK * row
    assert row < fp16_row / 2, (row, fp16_row)


MTP_SPEC = {"method": "mtp", "num_speculative_tokens": 1}


def _mtp_hf_state(config) -> dict[str, torch.Tensor]:
    """Random HF-checkpoint tensors for the tiny config's MTP layer, plus a
    trunk tensor, lm_head and embed_tokens, which the draft skips."""
    t = config.model_config.hf_text_config
    g = torch.Generator().manual_seed(1)
    H, hc, lr, E = t.hidden_size, t.hidden_size * t.hc_count, t.hc_lowrank, 4
    nh, nkv, hd, mi = 4, 2, 32, 32

    def r(*shape):
        return torch.randn(*shape, generator=g) * 0.2

    p, a = "mtp.layers.0", "mtp.layers.0.self_attn"
    sd = {
        "lm_head.weight": r(t.vocab_size, H),
        "model.language_model.embed_tokens.weight": r(t.vocab_size, H),
        "model.language_model.layers.0.mlp.gate.weight": r(E, H),
        "mtp.fc_embedding.weight": r(H, H),
        "mtp.fc_hidden.weight": r(H, H),
        "mtp.pre_fc_norm_embedding.weight": r(H),
        "mtp.pre_fc_norm_hidden.weight": r(hc),
        "mtp.hyper_connection_mixer.hc_norm.weight": r(hc),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": r(lr, hc),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": r(hc, lr),
        f"{a}.q_proj.weight": r(2 * nh * hd, H),
        f"{a}.k_proj.weight": r(nkv * hd, H),
        f"{a}.v_proj.weight": r(nkv * hd, H),
        f"{a}.o_proj.weight": r(H, nh * hd),
        f"{a}.q_norm.weight": r(hd),
        f"{a}.k_norm.weight": r(hd),
        f"{a}.indexer.index_qk_proj.weight": r(48, H),
        f"{a}.indexer.q_layernorm.weight": r(16),
        f"{a}.indexer.k_layernorm.weight": r(16),
        f"{p}.mlp.gate.weight": r(E, H),
        f"{p}.mlp.shared_expert_gate.weight": r(1, H),
        f"{p}.mlp.shared_expert.gate_proj.weight": r(mi, H),
        f"{p}.mlp.shared_expert.up_proj.weight": r(mi, H),
        f"{p}.mlp.shared_expert.down_proj.weight": r(H, mi),
    }
    for e in range(E):
        for name, shape in (("gate", (mi, H)), ("up", (mi, H)), ("down", (H, mi))):
            sd[f"{p}.mlp.experts.{e}.{name}_proj.weight"] = r(*shape)
    for h in ("attn", "mlp"):
        q = f"{p}.{h}_hyper_connection"
        sd[f"{q}.hc_norm.weight"] = r(hc)
        sd[f"{q}.input_mix_weight_down.weight"] = r(lr, hc)
        sd[f"{q}.block_inject_weight.weight"] = r(t.hc_count, hc)
        sd[f"{q}.input_mix_weight_up.weight"] = r(hc, lr)
    return sd


def check_mtp_config() -> None:
    """A qwen4_moe target with method mtp gets the SM70 MTP draft config,
    and the composed override survives pickling (engine-core processes)."""
    import pickle

    from vllm.config.speculative import SpeculativeConfig

    from vllm_sm70.models.qwen4_sm70 import mtp_config

    config, model = build(torch.float16, speculative_config=MTP_SPEC)
    draft = config.speculative_config.draft_model_config
    assert draft.architectures == [mtp_config.MTP_ARCH]
    assert draft.hf_config.model_type == "qwen4_exp_mtp"
    assert draft.hf_config.n_predict == 1 and draft.hf_config.hc_mult == 4
    assert config.speculative_config.method == "mtp"
    # The target keeps its multi-stream hidden state for the draft.
    buffer = model.get_mtp_target_hidden_states()
    assert buffer is not None and buffer.shape == (256, 4 * 64)
    override = SpeculativeConfig.compose_draft_hf_overrides(None)
    assert pickle.loads(pickle.dumps(override)).func is mtp_config.hf_config_override


def check_mtp_gguf_paths() -> None:
    """With a GGUF target (config folder as `model`, GGUF file as
    `model_weights`) the draft reads the same pair, through the SM70
    speculator config."""
    from vllm_sm70.models.qwen4_sm70.speculator_config import (
        Qwen4Sm70MTPSpeculatorConfig,
    )

    weights = "/nonexistent/qwen4-00001-of-00002.gguf"
    config, _ = build(torch.float16, speculative_config=MTP_SPEC, model_weights=weights)
    spec = config.speculative_config
    target, draft = config.model_config, spec.draft_model_config
    assert target.model_weights == weights
    assert draft.model == target.model and draft.model_weights == weights
    assert draft.architectures == ["Qwen4Sm70MTP"]
    assert type(spec.speculator_config) is Qwen4Sm70MTPSpeculatorConfig


def check_mtp_gguf_separate_file() -> None:
    """With a GGUF target and a GGUF file as the speculative config's
    `model`, the draft reads its config from the target's config folder and
    its weights from that file, quantized like the target."""
    weights = "/nonexistent/qwen4.gguf"
    mtp = "/nonexistent/mtp-qwen4.gguf"
    spec_cfg = dict(MTP_SPEC, model=mtp)
    config, _ = build(torch.float16, speculative_config=spec_cfg, model_weights=weights)
    spec = config.speculative_config
    target, draft = config.model_config, spec.draft_model_config
    assert target.model_weights == weights
    assert draft.model == target.model and draft.model_weights == mtp
    assert draft.architectures == ["Qwen4Sm70MTP"]
    assert spec.quantization == target.quantization


def check_mtp_switch_off() -> None:
    """VLLM_SM70_QWEN4_MTP=0 (set by the caller): the target refuses MTP."""
    try:
        build(torch.float16, speculative_config=MTP_SPEC)
    except NotImplementedError as e:
        assert "VLLM_SM70_QWEN4_MTP=0" in str(e), e
    else:
        raise AssertionError("MTP was not refused")


def check_mtp_load_and_step() -> None:
    """The draft builds in fp16 with the SM70 QSA layer, loads every own
    tensor of the MTP checkpoint layer (not lm_head, embed_tokens or trunk
    tensors), and one draft step feeds its layer the fused token embedding
    and backbone hidden state."""
    from vllm.models.qwen4_exp.nvidia import model as up_model
    from vllm.models.qwen4_exp.nvidia import mtp as up_mtp

    from vllm_sm70.models.qwen4_sm70.mtp import Qwen4Sm70MTP
    from vllm_sm70.models.qwen4_sm70.qsa_layer import Qwen4Sm70QSAAttention

    hc_config = up_mtp.HyperConnectionConfig
    config, model = build(torch.float16, speculative_config=MTP_SPEC)
    draft = build_draft(config, torch.float16)
    assert type(draft) is Qwen4Sm70MTP
    assert up_mtp.HyperConnectionConfig is hc_config  # swaps undone
    assert up_model.Qwen4ExpQSAAttention is not Qwen4Sm70QSAAttention
    assert isinstance(draft.model.layers[0].self_attn, Qwen4Sm70QSAAttention)
    dtypes = {p.dtype for p in draft.parameters()}
    assert dtypes == {torch.float16}, dtypes

    sd = _mtp_hf_state(config)
    loaded = draft.load_weights(iter(sd.items()))
    own = {n for n, _ in draft.named_parameters()}
    shared = {"lm_head.weight", "model.embed_tokens.weight"}
    assert loaded == own - shared, sorted(own ^ loaded)
    m = draft.model
    torch.testing.assert_close(
        m.fc_embedding.weight.float(), sd["mtp.fc_embedding.weight"].half().float()
    )
    q = sd["mtp.layers.0.self_attn.q_proj.weight"]
    torch.testing.assert_close(
        m.layers[0].self_attn.qkv_proj.weight[: q.shape[0]].float(),
        q.half().float(),
    )

    # One draft step. The HC kernels and the MoE are Triton/CUDA-only, so the
    # pre-FC norms run as torch and the layer and final mixer are recorded.
    from vllm.model_executor.layers import utils as layer_utils

    layer_utils.check_cpu_sgl_kernel = lambda *args: False
    for fc in (m.fc_embedding, m.fc_hidden):
        fc.quant_method.process_weights_after_loading(fc)
    m.embed_tokens = model.language_model.model.embed_tokens
    gen = torch.Generator().manual_seed(2)
    with torch.no_grad():
        m.embed_tokens.weight.copy_(torch.randn(256, 64, generator=gen) * 0.5)
    H, hc, T = 64, 4, 3
    seen = {}

    def norms(e, h, we, wh, eps):
        def rms(x, w):
            x = x.float()
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
            return (y * (w.float() + 1)).to(e.dtype)

        return rms(e, we), rms(h, wh)

    def layer(**kw):
        seen.update(kw)
        return kw["hidden_states"], kw["prev_block_output"], None

    def mix(hidden, block_output, injection):
        return hidden, hidden[:, :H], None

    up_mtp.fused_pre_fc_norms_split = norms
    m.layers[0].forward = layer
    m.hyper_connection_mixer.combine_and_mix = mix
    ids = torch.tensor([5, 17, 200])
    hidden = (torch.randn(T, hc * H, generator=gen) * 0.5).half()
    with torch.no_grad():
        sample, multi = draft(ids, torch.arange(T), hidden)
        e, h = norms(
            m.embed_tokens(ids), hidden, m.pre_fc_norm_embedding.weight,
            m.pre_fc_norm_hidden.weight, 1e-6,
        )  # fmt: skip
        want_e = e @ m.fc_embedding.weight.T
        want_h = (h.view(T, hc, H) @ m.fc_hidden.weight.T).flatten(-2)
    assert sample.shape == (T, H) and multi.shape == (T, hc * H)
    torch.testing.assert_close(seen["prev_block_output"], want_e)
    torch.testing.assert_close(seen["hidden_states"], want_h)


def _dflash_spec(path: pathlib.Path) -> dict:
    """A DFlash2 speculative config whose draft (the Qwen4 DFlash2 config at
    the tiny size) reads target layer 0, which vLLM takes as layer 1."""
    cfg = json.loads((DATA / "dflash2_config.json").read_text())
    cfg.update(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        intermediate_size=128, num_hidden_layers=1, vocab_size=256,
        draft_vocab_size=256, layer_types=["sliding_attention"],
        max_position_embeddings=4096,
    )  # fmt: skip
    cfg["dflash_config"].update(target_layer_ids=[0], mask_token_id=255)
    draft = path / "tiny-dflash2"
    draft.mkdir()
    (draft / "config.json").write_text(json.dumps(cfg))
    return {
        "method": "dflash", "model": str(draft), "num_speculative_tokens": 7,
        "kv_cache_dtype": "auto",
    }  # fmt: skip


def check_dflash_taps() -> None:
    """With method dflash the target takes upstream's aux layers from the
    draft config and its forward returns (hidden, [attention input of each
    aux layer]), copies made as the attention sublayer is called."""
    from vllm.model_executor.models.interfaces import supports_eagle3
    from vllm.models.qwen4_exp.nvidia import model as up_model
    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
        set_eagle3_aux_hidden_state_layers,
    )

    spec_cfg = _dflash_spec(pathlib.Path(tempfile.mkdtemp()))
    config, model = build(torch.float16, speculative_config=spec_cfg)
    spec = config.speculative_config
    assert spec.method == "dflash" and spec.uses_aux_hidden_states
    assert spec.draft_model_config.architectures == ["DFlash2DraftModel"]
    assert get_eagle3_aux_layers_from_config(spec) == (1,)
    assert supports_eagle3(model)
    from vllm_sm70.models.qwen4_sm70.dflash import attention_sublayer

    layers = model.language_model.model.layers

    def stub(self, hidden_states, **kwargs):
        hidden_states.add_(1)  # the copy must not see later in-place writes
        return hidden_states

    for layer in layers:
        sub = attention_sublayer(layer)
        sub.forward = stub.__get__(sub)
    final = torch.zeros(3, 64)
    inputs = [torch.full((3, 64), 10.0 + i) for i in range(len(layers))]

    def up_forward(self, *args, **kwargs):
        for layer, x in zip(layers, inputs):
            attention_sublayer(layer)(hidden_states=x, positions=None)
        return final

    up_model.Qwen4ExpForConditionalGeneration.forward = up_forward
    assert model(None, torch.arange(3)) is final  # no aux layers yet
    set_eagle3_aux_hidden_state_layers(model, spec)
    assert model.aux_taps.layer_ids == (1,)
    inputs = [torch.full((3, 64), 10.0 + i) for i in range(len(layers))]
    hidden, aux = model(None, torch.arange(3))
    assert hidden is final and len(aux) == 1
    torch.testing.assert_close(aux[0], torch.full((3, 64), 11.0))
    model.set_aux_hidden_state_layers((0, 1, 1))
    inputs = [torch.full((3, 64), 10.0 + i) for i in range(len(layers))]
    _, aux = model(None, torch.arange(3))
    assert [float(a[0, 0]) for a in aux] == [10.0, 11.0]
    try:
        model.set_aux_hidden_state_layers((2,))
    except ValueError as e:
        assert "outside" in str(e), e
    else:
        raise AssertionError("an aux layer past the last layer was accepted")


def check_dflash_gguf_target() -> None:
    """With the GGUF plugin's config format on the target (as for a GGUF
    file), the draft still reads its own config.json and architecture, and
    loads its weights with the default loader."""
    from vllm.plugins import load_general_plugins

    load_general_plugins()  # the caller sets VLLM_PLUGINS=sm70,gguf
    spec_cfg = _dflash_spec(pathlib.Path(tempfile.mkdtemp()))
    config, _ = build(
        torch.float16,
        speculative_config=spec_cfg,
        config_format="gguf",
        load_format="gguf",
    )
    assert config.model_config.config_format == "gguf"
    draft = config.speculative_config.draft_model_config
    assert draft.architectures == ["DFlash2DraftModel"], draft.architectures
    from vllm.model_executor.model_loader.utils import get_draft_load_config

    assert get_draft_load_config(config).load_format == "auto"


def check_dflash_switch_off() -> None:
    """VLLM_SM70_QWEN4_DFLASH=0 (set by the caller): the target refuses dflash."""
    try:
        build(
            torch.float16,
            speculative_config=_dflash_spec(pathlib.Path(tempfile.mkdtemp())),
        )
    except NotImplementedError as e:
        assert "VLLM_SM70_QWEN4_DFLASH=0" in str(e), e
    else:
        raise AssertionError("dflash was not refused")


if __name__ == "__main__":
    {
        "params": check_params,
        "gguf_table": check_gguf_table,
        "layer_forward": check_layer_forward,
        "layer_mixed": check_layer_mixed,
        "kv_spec": check_kv_spec,
        "mtp_config": check_mtp_config,
        "mtp_switch_off": check_mtp_switch_off,
        "mtp_gguf_paths": check_mtp_gguf_paths,
        "mtp_gguf_separate_file": check_mtp_gguf_separate_file,
        "mtp_load_and_step": check_mtp_load_and_step,
        "dflash_taps": check_dflash_taps,
        "dflash_gguf_target": check_dflash_gguf_target,
        "dflash_switch_off": check_dflash_switch_off,
    }[sys.argv[1]](*sys.argv[2:])
    print("OK")
