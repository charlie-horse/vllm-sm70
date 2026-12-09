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
    dtype: torch.dtype, budget: int = 8, ple: bool = False, tokenizer: str | None = None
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
    ).create_engine_config()  # fmt: skip
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(dtype):
        init_distributed_environment(1, 0, f"file://{path}/dist", 0, "gloo")
        initialize_model_parallel(1, 1)
        model = cls(vllm_config=config, prefix="")
    return config, model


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


def _oracle(layer, positions, hidden, budget, picked):
    """Dense QSA of one request from position 0: indexer over pooled keys,
    top blocks plus the tail as a mask on gated causal attention. ``picked``
    holds the layer's blocks per row; they must be a top set of the oracle's
    scores (relu sums tie at 0), and the mask uses them."""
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
    q_idx = ops._rms_gemma(q_idx.view(n, -1, di), ix.q_layernorm.weight, 1e-6)
    q_idx = apply_rope_1d(layer.rotary_emb, positions, q_idx.to(hidden.dtype)).float()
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


def check_layer_forward(dtype_name: str, budget: str) -> None:
    from vllm_sm70.models.qwen4_sm70 import qsa_layer

    dtype = getattr(torch, dtype_name)
    _, model = build(dtype, int(budget))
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
    pages, total = 6, 19  # prefill 15 tokens, then 4 one-token decode steps
    hkv = layer.num_kv_heads + 1
    layer.kv_cache = torch.zeros(10, hkv, BLOCK, 2 * layer.head_dim, dtype=dtype)
    table = torch.tensor([[7, 2, 9, 0, 4, 5, 1, 3][:pages]], dtype=torch.int32)
    hidden = (torch.randn(total, 64, generator=gen) * 0.5).to(dtype)
    positions = torch.arange(total)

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
            block_table=table,
        )
        ctx = SimpleNamespace(attn_metadata={layer.layer_name: md})
        qsa_layer.get_forward_context = lambda c=ctx: c
        pos = torch.cat([positions[start:end], positions[:pad]])
        with torch.no_grad():
            outs.append(
                layer(pos, torch.cat([hidden[start:end], hidden[:pad]]))[: end - start]
            )
        del picked[len(picked) - pad :]  # the padding row's selection
    got = torch.cat(outs).float()
    untouched = [p for p in range(layer.kv_cache.shape[0]) if p not in (0, 7, 2, 9)]
    assert not layer.kv_cache[untouched].any()
    with torch.no_grad():
        want = _oracle(layer, positions, hidden, int(budget), picked).float()
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    err = (got - want).abs().max().item()
    assert torch.isfinite(got).all() and err <= tol * max(
        1.0, want.abs().max().item()
    ), err


if __name__ == "__main__":
    {
        "params": check_params,
        "gguf_table": check_gguf_table,
        "layer_forward": check_layer_forward,
    }[sys.argv[1]](*sys.argv[2:])
    print("OK")
