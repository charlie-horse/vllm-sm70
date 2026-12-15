# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF adapter on CPU: tiny synthetic qwen4exp files written with gguf-py.

`convert` restates llama.cpp's forward transforms (conversion/qwen4exp.py,
qwen.py); the tests check that mapping.to_hf gives back the HF tensors.
"""

from __future__ import annotations

import pathlib
import types

import pytest
import torch

gguf = pytest.importorskip("gguf")
if not hasattr(gguf.MODEL_ARCH, "QWEN4EXP"):
    pytest.skip("gguf-py without qwen4exp", allow_module_level=True)

import numpy as np

from vllm_sm70.models.qwen4_gguf import (
    mapping,
    ngram_q51,
)

Q = gguf.GGMLQuantizationType
LM = "model.language_model"


def _dims(v_dim: int) -> mapping.Dims:
    return mapping.Dims(
        n_layer=4,
        hidden=64,
        hc_count=2,
        hc_lowrank=32,
        k_heads=2,
        v_heads=4,
        k_dim=32,
        v_dim=v_dim,
        indexer_q=64,
    )


def _hf_state(d: mapping.Dims) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g) * 0.5
    H, hc = d.hidden, d.hidden * d.hc_count
    qkv = 2 * d.k_heads * d.k_dim + d.v_heads * d.v_dim
    vz = d.v_heads * d.v_dim
    sd: dict[str, torch.Tensor] = {
        f"{LM}.embed_tokens.weight": r(96, H),
        "lm_head.weight": r(96, H),
        f"{LM}.hyper_connection_mixer.hc_norm.weight": r(hc),
        f"{LM}.hyper_connection_mixer.input_mix_weight_down.weight": r(
            d.hc_lowrank, hc
        ),
        f"{LM}.hyper_connection_mixer.input_mix_weight_up.weight": r(hc, d.hc_lowrank),
        "mtp.fc_embedding.weight": r(H, H),
        "mtp.fc_hidden.weight": r(H, H),
        "mtp.pre_fc_norm_embedding.weight": r(H),
        "mtp.pre_fc_norm_hidden.weight": r(hc),
        "mtp.hyper_connection_mixer.hc_norm.weight": r(hc),
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": r(d.hc_lowrank, hc),
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": r(hc, d.hc_lowrank),
        "model.visual.patch_embed.proj.weight": r(32, 3, 2, 4, 4),
        "model.visual.patch_embed.proj.bias": r(32),
        "model.visual.pos_embed.weight": r(16, 32),
        "model.visual.blocks.0.attn.qkv.weight": r(96, 32),
        "model.visual.blocks.0.attn.qkv.bias": r(96),
        "model.visual.blocks.0.norm1.weight": r(32),
        "model.visual.merger.linear_fc1.weight": r(128, 128),
        "model.visual.merger.linear_fc2.weight": r(H, 128),
    }
    for p in [f"{LM}.layers.{i}" for i in range(4)] + ["mtp.layers.0"]:
        for h in ("attn", "mlp"):
            sd[f"{p}.{h}_hyper_connection.hc_norm.weight"] = r(hc)
            sd[f"{p}.{h}_hyper_connection.input_mix_weight_down.weight"] = r(
                d.hc_lowrank, hc
            )
            sd[f"{p}.{h}_hyper_connection.block_inject_weight.weight"] = r(
                d.hc_count, hc
            )
            sd[f"{p}.{h}_hyper_connection.input_mix_weight_up.weight"] = r(
                hc, d.hc_lowrank
            )
        sd[f"{p}.mlp.gate.weight"] = r(4, H)
        sd[f"{p}.mlp.experts.gate_up_proj"] = r(4, 64, H)
        sd[f"{p}.mlp.experts.down_proj"] = r(4, H, 32)
        sd[f"{p}.mlp.shared_expert.gate_proj.weight"] = r(32, H)
        sd[f"{p}.mlp.shared_expert.up_proj.weight"] = r(32, H)
        sd[f"{p}.mlp.shared_expert.down_proj.weight"] = r(H, 32)
        sd[f"{p}.mlp.shared_expert_gate.weight"] = r(1, H)
    for p in (f"{LM}.layers.0",):
        a = f"{p}.linear_attn"
        sd |= {
            f"{a}.in_proj_qkv.weight": r(qkv, H),
            f"{a}.in_proj_z.weight": r(vz, H),
            f"{a}.in_proj_b.weight": r(d.v_heads, H),
            f"{a}.in_proj_a.weight": r(d.v_heads, H),
            f"{a}.A_log": r(d.v_heads),
            f"{a}.dt_bias": r(d.v_heads),
            f"{a}.conv1d.weight": r(qkv, 1, 4),
            f"{a}.norm.weight": r(d.v_dim),
            f"{a}.out_proj.weight": r(H, vz),
        }
    for p in (f"{LM}.layers.3", "mtp.layers.0"):
        s = f"{p}.self_attn"
        sd |= {
            f"{s}.q_proj.weight": r(128, H),
            f"{s}.k_proj.weight": r(32, H),
            f"{s}.v_proj.weight": r(32, H),
            f"{s}.o_proj.weight": r(H, 64),
            f"{s}.q_norm.weight": r(16),
            f"{s}.k_norm.weight": r(16),
            f"{s}.indexer.index_qk_proj.weight": r(d.indexer_q + 32, H),
            f"{s}.indexer.q_layernorm.weight": r(32),
            f"{s}.indexer.k_layernorm.weight": r(32),
        }
    p = f"{LM}.layers.1.ple"
    sd |= {
        f"{p}.key_proj.weight": r(hc, H),
        f"{p}.value_proj.weight": r(H, H),
        f"{p}.conv1d.weight": r(hc, 1, 4),
        **{f"{p}.norm_{n}.weight": r(hc) for n in ("key", "query", "conv")},
    }
    return sd


def convert(sd: dict[str, torch.Tensor], d: mapping.Dims) -> dict[str, torch.Tensor]:
    """llama.cpp's forward transforms, restated for the names in `_hf_state`."""
    fwd = mapping.fwd_v_order
    qk = 2 * d.k_heads * d.k_dim

    def blk(name: str) -> tuple[str, str]:
        if name.startswith("mtp.layers.0."):
            return f"blk.{d.n_layer}", name[len("mtp.layers.0.") :]
        i, rest = name[len(LM) + len(".layers.") :].split(".", 1)
        return f"blk.{i}", rest

    out: dict[str, torch.Tensor] = {}
    top = {
        f"{LM}.embed_tokens.weight": "token_embd.weight",
        "lm_head.weight": "output.weight",
        f"{LM}.hyper_connection_mixer.hc_norm.weight": "output_hc_norm.weight",
        f"{LM}.hyper_connection_mixer.input_mix_weight_down.weight": "output_hc_down.weight",
        f"{LM}.hyper_connection_mixer.input_mix_weight_up.weight": "output_hc_up.weight",
        "mtp.pre_fc_norm_embedding.weight": "blk.4.nextn.enorm.weight",
        "mtp.pre_fc_norm_hidden.weight": "blk.4.nextn.hnorm.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight": "blk.4.nextn.hc_head_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": "blk.4.nextn.hc_head_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": "blk.4.nextn.hc_head_up.weight",
        "model.visual.patch_embed.proj.bias": "v.patch_embd.bias",
        "model.visual.pos_embed.weight": "v.position_embd.weight",
        "model.visual.blocks.0.attn.qkv.weight": "v.blk.0.attn_qkv.weight",
        "model.visual.blocks.0.attn.qkv.bias": "v.blk.0.attn_qkv.bias",
        "model.visual.blocks.0.norm1.weight": "v.blk.0.ln1.weight",
        "model.visual.merger.linear_fc1.weight": "mm.0.weight",
        "model.visual.merger.linear_fc2.weight": "mm.2.weight",
    }
    simple = {
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "self_attn.q_norm.weight": "attn_q_norm.weight",
        "self_attn.k_norm.weight": "attn_k_norm.weight",
        "self_attn.indexer.q_layernorm.weight": "indexer.q_norm.weight",
        "self_attn.indexer.k_layernorm.weight": "indexer.k_norm.weight",
        "mlp.gate.weight": "ffn_gate_inp.weight",
        "mlp.shared_expert.gate_proj.weight": "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight": "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight": "ffn_down_shexp.weight",
        "mlp.experts.down_proj": "ffn_down_exps.weight",
        "linear_attn.norm.weight": "ssm_norm.weight",
        "linear_attn.out_proj.weight": "ssm_out.weight",
        "ple.key_proj.weight": "ple_key.weight",
        "ple.value_proj.weight": "ple_value.weight",
        "ple.norm_key.weight": "ple_norm_key.weight",
        "ple.norm_query.weight": "ple_norm_query.weight",
        "ple.norm_conv.weight": "ple_norm_conv.weight",
        "ple.conv1d.weight": "ple_conv1d.weight",
        "attn_hyper_connection.hc_norm.weight": "hc_attn_norm.weight",
        "attn_hyper_connection.input_mix_weight_up.weight": "hc_attn_up.weight",
        "mlp_hyper_connection.hc_norm.weight": "hc_ffn_norm.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight": "hc_ffn_up.weight",
    }
    for name, x in sd.items():
        # Qwen3NextModel: +1 on norm gammas except linear_attn.norm. It sees
        # the MTP pre-fc norms as "enorm"/"hnorm"; the Qwen4 rule adds +1 to
        # the ple and indexer norms.
        hf_norm = (
            name.endswith("norm.weight")
            or ".ple.norm_" in name
            or name.startswith("mtp.pre_fc_norm_")
        )
        if (
            hf_norm
            and not name.endswith("linear_attn.norm.weight")
            and "visual" not in name
        ):
            x = x + 1
        if name in top:
            out[top[name]] = x
            continue
        if name == "model.visual.patch_embed.proj.weight":
            out["v.patch_embd.weight"] = x[:, :, 0]
            out["v.patch_embd.weight.1"] = x[:, :, 1]
            continue
        if name.startswith("mtp.fc_"):
            continue
        b, rest = blk(name)
        if rest in simple:
            if rest == "linear_attn.out_proj.weight":
                x = fwd(x, 1, d)
            if rest == "ple.conv1d.weight":
                x = x.squeeze()
            out[f"{b}.{simple[rest]}"] = x
        elif rest == "mlp.shared_expert_gate.weight":
            out[f"{b}.ffn_gate_inp_shexp.weight"] = x.reshape(-1)
        elif rest == "mlp.experts.gate_up_proj":
            out[f"{b}.ffn_gate_exps.weight"] = x[:, :32]
            out[f"{b}.ffn_up_exps.weight"] = x[:, 32:]
        elif rest == "self_attn.indexer.index_qk_proj.weight":
            out[f"{b}.indexer.q_proj.weight"] = x[: d.indexer_q]
            out[f"{b}.indexer.k_proj.weight"] = x[d.indexer_q :]
        elif rest.endswith("hyper_connection.input_mix_weight_down.weight"):
            g = "attn" if rest.startswith("attn") else "ffn"
            inj = sd[name.replace("input_mix_weight_down", "block_inject_weight")]
            out[f"{b}.hc_{g}_down_inject.weight"] = torch.cat([x, inj])
        elif rest.endswith("block_inject_weight.weight"):
            continue
        elif rest == "linear_attn.in_proj_qkv.weight":
            z = fwd(sd[name.replace("qkv", "z")], 0, d)
            x = torch.cat([x[:qk], fwd(x[qk:], 0, d)])
            out[f"{b}.attn_qkv_gate.weight"] = torch.cat([x, z])
        elif rest == "linear_attn.in_proj_b.weight":
            a = sd[name.replace("in_proj_b", "in_proj_a")]
            out[f"{b}.ssm_beta_alpha.weight"] = torch.cat([fwd(x, 0, d), fwd(a, 0, d)])
        elif rest == "linear_attn.A_log":
            out[f"{b}.ssm_a"] = fwd(-torch.exp(x), 0, d)
        elif rest == "linear_attn.dt_bias":
            out[f"{b}.ssm_dt.bias"] = fwd(x, 0, d)
        elif rest == "linear_attn.conv1d.weight":
            x = x.squeeze()
            out[f"{b}.ssm_conv1d.weight"] = torch.cat([x[:qk], fwd(x[qk:], 0, d)])
        elif rest in ("linear_attn.in_proj_z.weight", "linear_attn.in_proj_a.weight"):
            continue
        else:
            raise AssertionError(name)
    out["blk.4.nextn.eh_proj.weight"] = torch.cat(
        [sd["mtp.fc_embedding.weight"], sd["mtp.fc_hidden.weight"]], dim=1
    )
    return out


# Storage types of the synthetic file, as in the real UD-Q5_K_M file.
def _qtype(name: str) -> Q:
    if name.startswith(("v.", "mm.")):
        return Q.F16 if name.endswith("weight") and "ln" not in name else Q.F32
    if (
        ".indexer.q_proj" in name
        or ".indexer.k_proj" in name
        or ".ple_key" in name
        or ".ple_value" in name
    ):
        return Q.BF16
    if name.endswith("ple_conv1d.weight"):
        return Q.F16
    if any(
        k in name for k in ("norm", "ssm_a", "ssm_dt", "ssm_conv1d", "ffn_gate_inp")
    ):
        return Q.F32
    return Q.Q8_0


PLE_KV = {
    "layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
    "head_offsets": [0, 10000019],
    "head_vocab_sizes": [10000019, 10000079],
}


def _write(path, tensors: dict[str, torch.Tensor], kv: bool = False) -> None:
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    if kv:
        w.add_array("qwen4exp.ple.layers", [1])
        for k, v in PLE_KV.items():
            arr, u64 = gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT64
            w.add_key_value(f"qwen4exp.ple.{k}", v, arr, sub_type=u64)
    for name, x in tensors.items():
        a = x.float().numpy()
        q = _qtype(name) if name != ngram_q51.TABLE_NAME else Q.Q5_1
        if q == Q.F32:
            w.add_tensor(name, a)
        elif q == Q.F16:
            w.add_tensor(name, a.astype(np.float16))
        else:
            w.add_tensor(name, gguf.quants.quantize(a, q), raw_dtype=q)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _expected(sd, name: str, d) -> torch.Tensor:
    if ".mlp.experts." in name:
        p, rest = name.split(".mlp.experts.")
        e, proj = rest.split(".")[:2]
        if proj == "down_proj":
            return sd[f"{p}.mlp.experts.down_proj"][int(e)]
        gu = sd[f"{p}.mlp.experts.gate_up_proj"][int(e)]
        return gu[:32] if proj == "gate_proj" else gu[32:]
    return sd[name]


@pytest.fixture(params=[32, 16], ids=["v_dim32-bytes", "v_dim16-dequant"])
def files(request, tmp_path):
    d = _dims(request.param)
    sd = _hf_state(d)
    g = convert(sd, d)
    table = torch.randn(50, 128) * 0.1
    main = tmp_path / "m-00001-of-00002.gguf"
    side = tmp_path / "m-00002-of-00002.gguf"
    _write(main, g, kv=True)
    _write(side, {ngram_q51.TABLE_NAME: table})
    return d, sd, g, [str(main), str(side)]


def test_round_trip(files):
    d, sd, g, paths = files
    got = dict(mapping.to_hf(mapping.read_gguf(paths), d))
    want = {
        n for n in sd if not n.endswith(("experts.gate_up_proj", "experts.down_proj"))
    }
    want |= {
        f"{p}.mlp.experts.{e}.{h}.weight"
        for p in [f"{LM}.layers.{i}" for i in range(4)] + ["mtp.layers.0"]
        for e in range(4)
        for h in ("gate_proj", "up_proj", "down_proj")
    }
    assert set(got) == want
    for name, t in got.items():
        ref = _expected(sd, name, d)
        if t.quantized:
            # Row and block-aligned column ops commute with Q8_0: exact bytes.
            assert t.qtype == Q.Q8_0, name
            want_bytes = gguf.quants.quantize(ref.float().numpy(), Q.Q8_0)
            assert np.array_equal(t.data.numpy(), want_bytes), name
            continue
        x = t.data.float()
        assert x.shape == ref.shape, (name, x.shape, ref.shape)
        src = [k for k, v in g.items() if _qtype(k) == Q.Q8_0]
        tol = 0.05 if t.qtype == Q.F32 and src else 0.02
        assert torch.allclose(x, ref.float(), atol=tol, rtol=0.02), name


def test_ple_constants_exact(files):
    *_, paths = files
    got = {n: t.data.tolist() for n, t in mapping.ple_constants(paths)}
    p = f"{LM}.layers.1.ple.ple_embedding"
    assert got == {
        f"{p}.layer_multipliers": PLE_KV["layer_multipliers"],
        f"{p}.ngram_heads_offsets": PLE_KV["head_offsets"],
        f"{p}.ngram_heads_vocab_sizes": PLE_KV["head_vocab_sizes"],
    }


def test_ple_constants_reach_the_plugin_as_int64(files):
    """Integer tensors go to the plugin unchanged, not as quantized bytes."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_sm70.models.qwen4_gguf import adapter

    *_, paths = files
    want = {n: t.data.tolist() for n, t in mapping.ple_constants(paths)}
    out = dict(adapter.plugin_format(mapping.ple_constants(paths), torch.float16))
    assert {n: x.tolist() for n, x in out.items()} == want
    assert all(x.dtype == torch.int64 for x in out.values())


def test_out_proj_route(files):
    d, _, _, paths = files
    got = dict(mapping.to_hf(mapping.read_gguf(paths), d))
    out = got[f"{LM}.layers.0.linear_attn.out_proj.weight"]
    assert out.quantized == (d.v_dim % 32 == 0)
    rule = mapping.find_rule("blk.0.ssm_out.weight")[0]
    assert mapping.output_is_float(rule, Q.Q8_0, d) == (not out.quantized)


def test_unquantized_modules_are_weight_owners(files):
    """A parent of a float parameter (linear_attn for A_log) is not listed:
    the plugin would then build every linear under it unquantized."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_sm70.models.qwen4_gguf import adapter

    d, _, _, paths = files
    names = adapter.unquantized_modules(paths, d)
    assert f"{LM}.layers.0.linear_attn.A_log" not in names
    assert not [n for n in names if n.endswith(".linear_attn")], names
    assert f"{LM}.layers.0.linear_attn.norm" in names


def test_embed_tokens_comes_out_float(files):
    """vLLM's Qwen4 embed_tokens has no quant method, so it takes floats."""
    d, _, _, paths = files
    got = dict(mapping.to_hf(mapping.read_gguf(paths), d))
    assert not got[f"{LM}.embed_tokens.weight"].quantized


def test_mtp_draft_reads_only_the_mtp_layer(files, monkeypatch):
    """For the MTP draft config the adapter hands over only the MTP block's
    tensors, and the draft renames its unquantized modules to its layers."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin.weights_adapter.base import GGUFLoadSpec

    from vllm_sm70.models.qwen4_gguf import adapter

    d, _, _, paths = files
    monkeypatch.setattr(mapping.Dims, "from_config", lambda cfg: d)
    a = adapter.Qwen4GGUFAdapter(types.SimpleNamespace(model_type="qwen4_exp_mtp"))
    assert a.matches(a.config) and a.is_mtp
    a.load_spec = GGUFLoadSpec(weights_source=paths, unquantized_modules=[])
    mc = types.SimpleNamespace(dtype=torch.float16)
    names = {n for n, _ in a.prepare_weights(mc)}
    assert names and all(n.startswith("mtp.") for n in names), sorted(names)
    assert "mtp.fc_embedding.weight" in names or "mtp.fc_embedding.qweight" in names
    trunk = adapter.Qwen4GGUFAdapter(types.SimpleNamespace(model_type="qwen4_moe"))
    assert not trunk.is_mtp

    from vllm_sm70.models.qwen4_sm70.mtp import mtp_unquantized_modules

    listed = adapter.unquantized_modules(paths, d)
    got = mtp_unquantized_modules(listed, d.n_layer)
    assert got and all(n.startswith("mtp.") for n in got)
    assert not [n for n in got if n.startswith("mtp.layers.0.")]
    assert f"mtp.layers.{d.n_layer}.attn_hyper_connection.hc_norm" in got


def test_mtp_draft_reads_a_separate_mtp_file(files, tmp_path, monkeypatch):
    """An MTP file apart from the trunk (its MTP block plus copies of
    token_embd and output) gives the draft the same tensors as one file."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin.weights_adapter.base import GGUFLoadSpec

    from vllm_sm70.models.qwen4_gguf import adapter

    d, _, g, paths = files
    mtp_blk = f"blk.{d.n_layer}."
    shared = ("token_embd.weight", "output.weight")
    mtp = tmp_path / "mtp-m.gguf"
    _write(mtp, {n: x for n, x in g.items() if n.startswith(mtp_blk) or n in shared})
    trunk = tmp_path / "trunk.gguf"
    _write(trunk, {n: x for n, x in g.items() if not n.startswith(mtp_blk)}, kv=True)
    monkeypatch.setattr(mapping.Dims, "from_config", lambda cfg: d)
    mc = types.SimpleNamespace(dtype=torch.float16)

    def draft(sources):
        a = adapter.Qwen4GGUFAdapter(types.SimpleNamespace(model_type="qwen4_exp_mtp"))
        a.load_spec = GGUFLoadSpec(weights_source=sources, unquantized_modules=[])
        return {n: x for n, x in a.prepare_weights(mc)}

    whole, apart = draft(paths), draft([str(mtp)])
    assert whole and set(apart) == set(whole)
    assert all(torch.equal(apart[n], whole[n]) for n in whole)
    from vllm_sm70.models.qwen4_sm70.mtp import mtp_unquantized_modules

    def draft_modules(sources):
        listed = adapter.unquantized_modules(sources, d)
        return mtp_unquantized_modules(listed, d.n_layer)

    assert draft_modules([str(mtp)]) == draft_modules(paths)
    trunk_names = dict(mapping.to_hf(mapping.read_gguf([str(trunk)]), d))
    assert not [n for n in trunk_names if n.startswith("mtp.")]


def test_draft_load_keeps_the_target_hf_config():
    """The plugin's load_model puts the loaded model's hf_config on
    vllm_config.model_config; for a draft the target's comes back."""
    from vllm_sm70.models.qwen4_gguf import plugin_compat

    def plugin_load_model(self, vllm_config, model_config, prefix=""):
        vllm_config.model_config.hf_config = model_config.hf_config
        return "model"

    load = plugin_compat._keep_target_hf_config(plugin_load_model)
    target = types.SimpleNamespace(hf_config="target")
    draft = types.SimpleNamespace(hf_config="draft")
    vc = types.SimpleNamespace(model_config=target)
    assert load(None, vc, draft) == "model" and target.hf_config == "target"
    assert load(None, vc, target) == "model" and vc.model_config is target


def test_weight_type_loader_takes_tuple_shard_ids(monkeypatch):
    """A tuple shard id stores the GGUF type once per shard and records the
    shards on the layer; other ids go to the plugin's own loader."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin.quantization import linear, params

    from vllm_sm70.models.qwen4_gguf import plugin_compat

    calls = []
    plain = lambda layer, fallback=None: lambda p, w, s=None: calls.append(("plain", s))
    for module in (params, linear):
        monkeypatch.setattr(module, "_resolve_gguf_weight_type_loader", plain)
    plugin_compat.patch()
    plugin_compat.patch()
    layer = types.SimpleNamespace(
        validate_shard_id=lambda s, p: calls.append(("ok", s))
    )
    param = types.SimpleNamespace(
        _store=lambda w, shard_id: calls.append(("store", shard_id))
    )
    load = linear._resolve_gguf_weight_type_loader(layer)
    load(param, torch.tensor(13), (0, 1, 2))
    load(param, torch.tensor(13), 3)
    assert calls == [
        ("ok", (0, 1, 2)),
        ("store", 0),
        ("store", 1),
        ("store", 2),
        ("plain", 3),
    ]


def test_moe_apply_sends_padding_rows_to_expert_zero(monkeypatch):
    """Padding rows (expert -1) reach the plugin's MoE as expert 0 with weight
    0; real rows pass through unchanged."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin.quantization import fused_moe

    from vllm_sm70.models.qwen4_gguf import plugin_compat

    seen = {}

    def plain(self, layer, x, topk_weights, topk_ids, *args, **kw):
        seen.update(ids=topk_ids, weights=topk_weights)
        return x

    monkeypatch.setattr(fused_moe.GGUFMoEMethod, "apply", plain)
    plugin_compat.patch()
    plugin_compat.patch()
    ids = torch.tensor([[3, 7], [-1, -1]], dtype=torch.int32)
    weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]])
    fused_moe.GGUFMoEMethod.apply(
        None, None, torch.zeros(2, 4), weights, ids, None, None
    )
    assert seen["ids"].dtype == torch.int32
    assert seen["ids"].tolist() == [[3, 7], [0, 0]]
    assert torch.equal(seen["weights"], torch.tensor([[0.6, 0.4], [0.0, 0.0]]))


def _fake_dequantize(monkeypatch):
    """The plugin's ggml_dequantize, done by gguf-py on the CPU."""
    from vllm_gguf_plugin import ops

    def dequantize(w, qtype, m, n, dtype):
        out = gguf.quants.dequantize(w.numpy(), gguf.GGMLQuantizationType(qtype))
        return torch.from_numpy(out.reshape(m, n)).to(dtype)

    monkeypatch.setattr(ops, "ggml_dequantize", dequantize)


def _q8(w: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(gguf.quants.quantize(w.numpy(), Q.Q8_0))


def test_long_linear_batches_use_dequantized_gemm(monkeypatch):
    """From DEQUANT_ROWS rows a GGUF linear is x @ dequant(W).T; shorter
    batches stay on the plugin's matmul."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin import quantization

    from vllm_sm70.models.qwen4_gguf import plugin_compat

    calls = []
    plain = lambda x, w, t: calls.append(x.shape[0]) or torch.zeros(1)
    monkeypatch.setattr(quantization, "fused_mul_mat_gguf", plain)
    monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_DEQUANT", raising=False)
    _fake_dequantize(monkeypatch)
    plugin_compat.patch()
    plugin_compat.patch()
    w = torch.randn(48, 64)
    qw = _q8(w)
    x = torch.randn(plugin_compat.DEQUANT_ROWS, 64)
    want = x @ torch.from_numpy(gguf.quants.dequantize(qw.numpy(), Q.Q8_0)).T
    torch.testing.assert_close(quantization.fused_mul_mat_gguf(x, qw, Q.Q8_0), want)
    quantization.fused_mul_mat_gguf(x[:4], qw, Q.Q8_0)
    assert calls == [4]


def test_dequant_switch_off_keeps_the_plugin_matmul(monkeypatch):
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin import quantization
    from vllm_gguf_plugin.quantization import fused_moe

    from vllm_sm70.models.qwen4_gguf import plugin_compat

    plain = lambda x, w, t: x
    monkeypatch.setattr(quantization, "fused_mul_mat_gguf", plain)
    monkeypatch.setattr(fused_moe.GGUFMoEMethod, "apply", lambda *a: None)
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF_DEQUANT", "0")
    plugin_compat.patch()
    assert quantization.fused_mul_mat_gguf is plain
    assert not getattr(fused_moe.GGUFMoEMethod.apply, "_sm70_dequant", False)


@pytest.mark.parametrize("group_rows", [16384, 4, 1])
def test_moe_dequant_gemm_matches_per_token_experts(monkeypatch, group_rows):
    """Groups of experts (one left empty), padded to the busiest expert, at
    the default row budget and at one that splits every group: each token
    gets sum_k w_k * W2[e_k] @ (silu(gate) * up)."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_sm70.models.qwen4_gguf import plugin_compat

    _fake_dequantize(monkeypatch)
    monkeypatch.setattr(plugin_compat, "MOE_EXPERT_GROUP", 2)
    monkeypatch.setattr(plugin_compat, "MOE_GROUP_ROWS", group_rows)
    g = torch.Generator().manual_seed(0)
    E, T, K, I, H, top_k = 5, 9, 32, 32, 64, 2
    w1 = torch.randn(E, 2 * I, K, generator=g) * 0.2
    w2 = torch.randn(E, H, I, generator=g) * 0.2
    q1 = torch.stack([_q8(w) for w in w1])
    q2 = torch.stack([_q8(w) for w in w2])
    d1 = torch.stack(
        [torch.from_numpy(gguf.quants.dequantize(q.numpy(), Q.Q8_0)) for q in q1]
    )
    d2 = torch.stack(
        [torch.from_numpy(gguf.quants.dequantize(q.numpy(), Q.Q8_0)) for q in q2]
    )
    x = torch.randn(T, K, generator=g)
    ids = torch.randint(0, E - 1, (T, top_k), generator=g)  # expert E-1 unused
    ids[:, 1] = (ids[:, 0] + 1) % (E - 1)
    weights = torch.rand(T, top_k, generator=g)
    got = plugin_compat.moe_dequant_gemm(x, q1, q2, weights, ids, Q.Q8_0, Q.Q8_0)
    want = torch.zeros(T, H)
    for t in range(T):
        for k in range(top_k):
            e = int(ids[t, k])
            gate, up = (d1[e] @ x[t]).chunk(2)
            want[t] += weights[t, k] * (d2[e] @ (torch.nn.functional.silu(gate) * up))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_long_moe_runs_as_one_eager_break_under_graph_capture(monkeypatch):
    """From MOE_DEQUANT_ROWS rows the routed experts take moe_dequant_gemm,
    which reads counts on the host: under a breakable CUDA graph capture
    (faked here) it runs as one eager segment that writes the layer output,
    and a short batch stays on the plugin's MoE inside the graph."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm.compilation import breakable_cudagraph as bc
    from vllm_gguf_plugin.quantization import fused_moe

    from vllm_sm70.models.qwen4_gguf import plugin_compat

    segments = []

    class Capture:
        _capturing = True

        def add_eager(self, fn):
            segments.append(fn)
            return fn()

    monkeypatch.setattr(bc.BreakableCUDAGraphCapture, "current", lambda: Capture())
    monkeypatch.setattr(bc, "_weak_ref_capture_arg", lambda a: a)
    plain = []
    monkeypatch.setattr(
        fused_moe.GGUFMoEMethod, "apply", lambda self, layer, x, *a: plain.append(x)
    )
    monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF_DEQUANT", raising=False)
    monkeypatch.setattr(plugin_compat, "MOE_DEQUANT_ROWS", 6)
    _fake_dequantize(monkeypatch)
    plugin_compat.patch()
    g = torch.Generator().manual_seed(1)
    E, T, K, I, H, top_k = 3, 6, 32, 32, 32, 2
    q1 = torch.stack([_q8(torch.randn(2 * I, K, generator=g) * 0.2) for _ in range(E)])
    q2 = torch.stack([_q8(torch.randn(H, I, generator=g) * 0.2) for _ in range(E)])
    kind = types.SimpleNamespace(weight_type=int(Q.Q8_0))
    layer = types.SimpleNamespace(
        w13_qweight=q1, w2_qweight=q2, w13_qweight_type=kind, w2_qweight_type=kind,
        activation=types.SimpleNamespace(value="silu"),
        apply_router_weight_on_input=False,
    )  # fmt: skip
    x = torch.randn(T, K, generator=g)
    ids = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 1], [1, 2], [2, 0]])
    weights = torch.rand(T, top_k, generator=g)
    method = fused_moe.GGUFMoEMethod.__new__(fused_moe.GGUFMoEMethod)
    got = fused_moe.GGUFMoEMethod.apply(method, layer, x, weights, ids)
    want = plugin_compat.moe_dequant_gemm(x, q1, q2, weights, ids, Q.Q8_0, Q.Q8_0)
    assert len(segments) == 1 and not plain
    torch.testing.assert_close(got, want)
    fused_moe.GGUFMoEMethod.apply(method, layer, x[:5], weights[:5], ids[:5])
    assert len(segments) == 1 and len(plain) == 1


def test_expert_groups_bound_padded_rows(monkeypatch):
    """Runs cover every expert with tokens, in order; a run holds at most
    MOE_EXPERT_GROUP experts and MOE_GROUP_ROWS padded rows, unless it is a
    single expert."""
    from vllm_sm70.models.qwen4_gguf import plugin_compat

    monkeypatch.setattr(plugin_compat, "MOE_EXPERT_GROUP", 4)
    monkeypatch.setattr(plugin_compat, "MOE_GROUP_ROWS", 10)
    counts = [1, 2, 0, 1, 1, 1, 1, 30, 2, 0, 0, 3, 3, 0]
    groups = plugin_compat.expert_groups(counts)
    assert groups == [(0, 4, 2), (4, 7, 1), (7, 8, 30), (8, 11, 2), (11, 14, 3)]
    assert plugin_compat.expert_groups([0, 0]) == []


def test_every_rule_names_vllm_params():
    for rule in mapping.RULES:
        assert len(rule.hf) == len(rule.vllm), rule
        assert rule.gguf and all(
            mapping.find_rule(g.replace("{bid}", "3"))[0] is rule for g in rule.gguf
        ), rule


def test_unknown_tensor_raises():
    t = mapping.Tensor("blk.0.surprise.weight", torch.zeros(1), Q.F32)
    with pytest.raises(KeyError):
        list(mapping.to_hf([t], _dims(32)))


def test_ngram_q51_gather_matches_gguf(files):
    *_, paths = files
    table = ngram_q51.NGramTable.from_gguf(paths)
    assert table is not None and table.row_dim == 128
    assert table.data.shape == (50, 4 * ngram_q51.BLOCK_BYTES)
    ids = torch.tensor([[0, 49, 7], [7, 3, 0]])
    from vllm_sm70.models.qwen4_sm70 import reference

    got = reference.ngram_q51_gather(table.data, ids)
    ref = gguf.quants.dequantize(table.data.numpy(), Q.Q5_1)[ids.reshape(-1).numpy()]
    assert got.dtype == torch.float16 and got.shape == (2, 3, 128)
    torch.testing.assert_close(
        got.reshape(-1, 128).float(), torch.from_numpy(ref).half().float()
    )


def test_fp16_overflow_flagged():
    vllm_gguf_plugin = pytest.importorskip("vllm_gguf_plugin")
    del vllm_gguf_plugin
    from vllm_sm70.models.qwen4_gguf import adapter

    big = mapping.Tensor("x", torch.tensor([7e4], dtype=torch.bfloat16), Q.BF16)
    with pytest.raises(ValueError, match="overflows fp16"):
        list(adapter.plugin_format([("x.weight", big)], torch.float16))
    q = mapping.Tensor("y", torch.zeros(2, 34, dtype=torch.uint8), Q.Q8_0)
    out = dict(
        adapter.plugin_format([("a.input_mix_weight_down.weight", q)], torch.float16)
    )
    assert set(out) == {
        "a.input_mix_weight_down.qweight",
        "a.input_mix_weight_down.qweight_type",
    }


def test_register_and_kill_switch(monkeypatch):
    pytest.importorskip("vllm_gguf_plugin")
    from vllm_gguf_plugin import weights_adapter

    from vllm_sm70.models import qwen4_gguf
    from vllm_sm70.models.qwen4_gguf.adapter import Qwen4GGUFAdapter

    registry = weights_adapter._ADAPTER_REGISTRY
    # Start without our adapter, even if a plugin load already added it.
    plain = [a for a in registry if a is not Qwen4GGUFAdapter]
    monkeypatch.setattr(weights_adapter, "_ADAPTER_REGISTRY", plain)
    monkeypatch.setenv("VLLM_SM70_QWEN4_GGUF", "0")
    assert not qwen4_gguf.register()
    assert Qwen4GGUFAdapter not in weights_adapter._ADAPTER_REGISTRY
    monkeypatch.delenv("VLLM_SM70_QWEN4_GGUF")
    assert qwen4_gguf.register() and qwen4_gguf.register()
    assert weights_adapter._ADAPTER_REGISTRY.count(Qwen4GGUFAdapter) == 1
    cfg = types.SimpleNamespace(model_type="qwen4_moe")
    assert isinstance(weights_adapter.get_weights_adapter(cfg), Qwen4GGUFAdapter)


def test_config_parser_keeps_qwen4_architectures(monkeypatch):
    """The "gguf" config parser reads the Qwen4-35B-A3B config.json and keeps
    its architectures; the plugin's own parser would refuse qwen4_moe when
    transformers' causal-LM table lacks it."""
    pytest.importorskip("vllm_gguf_plugin")
    from vllm.transformers_utils import config as vcfg

    from vllm_sm70.models import qwen4_gguf, qwen4_sm70
    from vllm_sm70.models.qwen4_gguf.adapter import Qwen4GGUFConfigParser

    monkeypatch.setattr(
        vcfg,
        "_CONFIG_FORMAT_TO_CONFIG_PARSER",
        dict(vcfg._CONFIG_FORMAT_TO_CONFIG_PARSER),
    )
    qwen4_sm70.register_configs()
    assert qwen4_gguf.register()
    parser = vcfg.get_config_parser("gguf")
    assert isinstance(parser, Qwen4GGUFConfigParser)
    data = pathlib.Path(__file__).resolve().parent / "data" / "qwen4_35b_a3b"
    _, config = parser.parse(str(data), trust_remote_code=False)
    assert config.model_type == "qwen4_moe"
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]


def test_dims_from_real_config():
    import json
    from pathlib import Path

    cfg = json.loads(
        (Path(__file__).parent / "data/qwen4_35b_a3b/config.json").read_text()
    )
    d = mapping.Dims.from_config(types.SimpleNamespace(**cfg.get("text_config", cfg)))
    # The UD-Q5_K_M header: hc_*_down_inject has 260 rows, attn_qkv_gate 12288.
    assert d.hc_lowrank + d.hc_count == 260
    assert 2 * d.k_heads * d.k_dim + 2 * d.v_heads * d.v_dim == 12288
    assert (d.n_layer, d.hidden, d.indexer_q) == (40, 2048, 512)
