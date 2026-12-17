# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the fused q/k RMSNorm + RoPE + FP16 KV write that need no
kernel run: the custom op's schema, and that attention after the fused
write skips the KV-cache update. The kernel itself is checked on a GPU in
test_k15_qk_norm_rope_kv_gpu.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

D = 128


def test_custom_op_schema_mutates_only_q_and_k_out():
    import vllm_sm70.flint.qk_norm_rope_kv as mod

    op = getattr(torch.ops.vllm, mod.OP_NAME).default
    written = [
        a.name
        for a in op._schema.arguments
        if a.alias_info is not None and a.alias_info.is_write
    ]
    assert written == ["q_out", "k_out"]
    assert len(op._schema.returns) == 0


def test_attention_after_fused_write_skips_the_kv_update(monkeypatch):
    import vllm.model_executor.layers.attention.attention as attention_mod

    import vllm_sm70.flint.qk_norm_rope_kv as mod

    seen = []

    def fake_attention(query, key, value, output, layer_name, **kwargs):
        seen.append((query.shape, key.shape, value.shape, output.shape, layer_name))
        output.fill_(1.0)

    def no_kv_update(*args, **kwargs):
        raise AssertionError("the fused route must not write the cache again")

    monkeypatch.setattr(attention_mod, "unified_attention_with_output", fake_attention)
    monkeypatch.setattr(attention_mod, "unified_kv_cache_update", no_kv_update)
    attn = SimpleNamespace(
        num_heads=16,
        num_kv_heads=2,
        head_size=D,
        head_size_v=D,
        layer_name="layers.0.attn",
        use_direct_call=True,
    )
    tokens = 3
    q = torch.zeros(tokens, 16 * D, dtype=torch.float16)
    k = torch.zeros(tokens, 2 * D, dtype=torch.float16)
    v = torch.zeros(tokens, 2 * D, dtype=torch.float16)
    out = mod.attention_after_fused_write(attn, q, k, v)
    assert out.shape == (tokens, 16 * D) and torch.all(out == 1.0)
    assert seen == [
        (
            (tokens, 16, D),
            (tokens, 2, D),
            (tokens, 2, D),
            (tokens, 16, D),
            "layers.0.attn",
        )
    ]
