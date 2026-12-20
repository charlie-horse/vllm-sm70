# SPDX-License-Identifier: Apache-2.0
"""CPU tests of sm70/tools/glimmer/quantize_nvfp4.py (BF16 -> ModelOpt NVFP4)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

TOOL = (
    pathlib.Path(__file__).resolve().parents[2]
    / "tools"
    / "glimmer"
    / "quantize_nvfp4.py"
)


@pytest.fixture(scope="module")
def q():
    spec = importlib.util.spec_from_file_location("glimmer_quantize_nvfp4", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_e2m1_round_nearest_ties_to_even(q):
    x = torch.tensor(
        [0.0, 0.2, 0.25, 0.3, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 7.0, 100.0]
    )
    want = [0, 0, 0, 1, 2, 2, 4, 4, 6, 6, 7, 7, 7]
    assert q.e2m1_round(x).tolist() == want


def test_representable_weights_round_trip_exactly(q):
    torch.manual_seed(0)
    gscale = 0.01
    levels = torch.tensor(q.E2M1_LEVELS)
    codes = torch.randint(0, 8, (8, 64))
    codes[:, ::16] = 7  # every block reaches 6, so amax / 6 is the block scale
    sign = torch.where(torch.rand(8, 64) < 0.5, -1.0, 1.0)
    block = torch.tensor([0.5, 1.0, 2.0, 0.25]).repeat_interleave(16)
    w = levels[codes] * sign * block * gscale
    packed, scales, stats = q.quantize_weight(w, gscale, multipliers=(1.0,))
    assert torch.equal(q.dequantize(packed, scales, gscale), w)
    assert stats["rel_rmse"] == 0.0


def test_gaussian_error_bound_and_search_helps(q):
    torch.manual_seed(1)
    w = torch.randn(64, 256) * 0.02
    gscale = q.global_scale(float(w.abs().max()))
    _, _, plain = q.quantize_weight(w, gscale, multipliers=(1.0,))
    p2, s2, searched = q.quantize_weight(w, gscale)
    assert plain["rel_rmse"] < 0.12
    assert searched["rel_rmse"] <= plain["rel_rmse"]
    assert searched["rel_rmse"] < 0.11
    err = (q.dequantize(p2, s2, gscale) - w).pow(2).sum() / w.pow(2).sum()
    assert float(err) ** 0.5 == pytest.approx(searched["rel_rmse"], rel=1e-4)
    # Block scales stay in E4M3 range and the global scale is amax / 2688.
    assert float(s2.float().max()) <= 448.0
    assert gscale == pytest.approx(float(w.abs().max()) / 2688.0)


def test_shapes_dtypes_and_zero_rows(q):
    w = torch.zeros(4, 32, dtype=torch.bfloat16)
    w[1, 3] = 1.0
    packed, scales, _ = q.quantize_weight(w, q.global_scale(1.0))
    assert packed.dtype == torch.uint8 and packed.shape == (4, 16)
    assert scales.dtype == torch.float8_e4m3fn and scales.shape == (4, 2)
    out = q.dequantize(packed, scales, q.global_scale(1.0))
    assert torch.equal(out, w.float())


def test_packing_matches_sm70_unpack(q):
    pytest.importorskip("vllm")
    from vllm_sm70.quant.nvfp4_linear import format_nvfp4_scales, unpack_fp4_weight

    torch.manual_seed(2)
    codes = torch.randint(0, 16, (6, 32), dtype=torch.uint8)
    packed = q.pack_codes(codes)
    assert torch.equal(unpack_fp4_weight(packed), codes.t())
    assert torch.equal(q.unpack_codes(packed), codes)

    w = torch.randn(6, 32) * 0.05
    gscale = q.global_scale(float(w.abs().max()))
    packed, scales, _ = q.quantize_weight(w, gscale)
    folded = format_nvfp4_scales(scales, torch.tensor(gscale))  # [K/16, N] fp16
    signed = torch.tensor(q.E2M1_LEVELS + tuple(-v for v in q.E2M1_LEVELS))
    values = signed[unpack_fp4_weight(packed).long()]  # [K, N]
    sm70 = values * folded.float().repeat_interleave(16, dim=0)
    ref = q.dequantize(packed, scales, gscale).t()
    torch.testing.assert_close(sm70, ref, rtol=1e-3, atol=0)


GLIMMER_NAMES = {
    "lm_head.weight": False,
    "model.language_model.embed_tokens.weight": False,
    "model.language_model.norm.weight": False,
    "model.language_model.layers.0.input_layernorm.weight": False,
    "model.language_model.layers.0.post_feedforward_layernorm.weight": False,
    "model.language_model.layers.0.self_attn.q_proj.weight": True,
    "model.language_model.layers.0.self_attn.k_proj.weight": True,
    "model.language_model.layers.0.self_attn.v_proj.weight": True,
    "model.language_model.layers.0.self_attn.gate_proj.weight": True,
    "model.language_model.layers.0.self_attn.o_proj.weight": True,
    "model.language_model.layers.51.mlp.gate_proj.weight": True,
    "model.language_model.layers.51.mlp.up_proj.weight": True,
    "model.language_model.layers.51.mlp.down_proj.weight": True,
    "model.vision_tower.layers.0.attn.q_proj.weight": False,
    "model.vision_tower.layers.0.mlp.fc1.weight": False,
    "model.vision_tower.patch_embedder.patch_embedding.weight": False,
    "model.vision_adapter.fc1.weight": False,
    "model.vision_projection.weight": False,
}


def test_exclusions(q):
    for name, quantized in GLIMMER_NAMES.items():
        assert q.is_quantized(name) is quantized, name


def test_scale_groups(q):
    p = "model.language_model.layers.7."
    attn = {
        q.scale_group(p + f"self_attn.{m}_proj.weight") for m in ("q", "k", "v", "gate")
    }
    assert attn == {"layer.7.qkvg"}
    mlp = {q.scale_group(p + f"mlp.{m}_proj.weight") for m in ("gate", "up")}
    assert mlp == {"layer.7.gate_up"}
    assert q.scale_group(p + "self_attn.o_proj.weight") == p + "self_attn.o_proj"
    assert q.scale_group(p + "mlp.down_proj.weight") == p + "mlp.down_proj"


def test_quantization_config_parses_as_modelopt_fp4(q):
    pytest.importorskip("vllm")
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4Config

    cfg = q.quantization_config()
    assert ModelOptNvFp4Config.override_quantization_method(cfg, None) == "modelopt_fp4"
    parsed = ModelOptNvFp4Config.from_config(cfg)
    assert parsed.is_layer_excluded("lm_head")
    assert not parsed.is_layer_excluded("model.layers.0.self_attn.qkv_proj")
    assert not parsed.is_layer_excluded("model.layers.0.mlp.down_proj")


def _tiny_checkpoint(path: pathlib.Path) -> dict[str, torch.Tensor]:
    torch.manual_seed(3)
    p = "model.language_model.layers.0."
    t = {
        p + "self_attn.q_proj.weight": torch.randn(64, 32) * 0.02,
        p + "self_attn.k_proj.weight": torch.randn(32, 32) * 0.5,
        p + "self_attn.v_proj.weight": torch.randn(32, 32) * 0.02,
        p + "self_attn.gate_proj.weight": torch.randn(64, 32) * 0.02,
        p + "self_attn.o_proj.weight": torch.randn(32, 64) * 0.02,
        p + "mlp.gate_proj.weight": torch.randn(48, 32) * 0.02,
        p + "mlp.up_proj.weight": torch.randn(48, 32) * 0.03,
        p + "mlp.down_proj.weight": torch.randn(32, 48) * 0.02,
        p + "input_layernorm.weight": torch.randn(32),
        "model.language_model.embed_tokens.weight": torch.randn(10, 32),
        "lm_head.weight": torch.randn(10, 32),
        "model.vision_tower.layers.0.mlp.fc1.weight": torch.randn(16, 32),
        "model.vision_tower.layers.0.mlp.fc1.bias": torch.randn(16),
    }
    t = {k: v.to(torch.bfloat16) for k, v in t.items()}
    names = sorted(t)
    # q_proj lands in the second shard, the rest of its fused group in the first.
    first = [n for n in names if "q_proj" not in n][:7]
    files = {"model-00001-of-00002.safetensors": first}
    files["model-00002-of-00002.safetensors"] = [n for n in names if n not in first]
    weight_map = {}
    for file, file_names in files.items():
        save_file({n: t[n] for n in file_names}, str(path / file))
        weight_map.update(dict.fromkeys(file_names, file))
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )
    (path / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    (path / "chat_template.jinja").write_text("{{ messages }}")
    (path / "tokenizer.json").write_text("{}")
    (path / "reproduce").mkdir()
    return t


def _load(out: pathlib.Path) -> dict[str, torch.Tensor]:
    index = json.loads((out / "model.safetensors.index.json").read_text())
    tensors = {}
    for file in sorted(set(index["weight_map"].values())):
        with safe_open(str(out / file), framework="pt") as f:
            for name in f.keys():  # noqa: SIM118
                tensors[name] = f.get_tensor(name)
    assert set(tensors) == set(index["weight_map"])
    return tensors


def test_convert_tiny_checkpoint(q, tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    ref = _tiny_checkpoint(src)
    report = q.convert(str(src), str(out), max_shard_size=4096, verbose=False)
    got = _load(out)

    p = "model.language_model.layers.0."
    attn = [
        got[p + f"self_attn.{m}_proj.weight_scale_2"] for m in ("q", "k", "v", "gate")
    ]
    assert all(s.shape == () and s.dtype == torch.float32 for s in attn)
    assert len({float(s) for s in attn}) == 1
    k_amax = float(ref[p + "self_attn.k_proj.weight"].float().abs().max())
    assert float(attn[0]) == pytest.approx(k_amax / 2688.0)
    mlp = {float(got[p + f"mlp.{m}_proj.weight_scale_2"]) for m in ("gate", "up")}
    assert len(mlp) == 1

    for name, w in ref.items():
        base = name.removesuffix(".weight")
        if q.is_quantized(name):
            assert got[name].dtype == torch.uint8
            assert got[name].shape == (w.shape[0], w.shape[1] // 2)
            assert got[base + ".weight_scale"].dtype == torch.float8_e4m3fn
            deq = q.dequantize(
                got[name],
                got[base + ".weight_scale"],
                float(got[base + ".weight_scale_2"]),
            )
            rel = (deq - w.float()).norm() / w.float().norm()
            assert float(rel) < 0.15, name
        else:
            assert got[name].dtype == torch.bfloat16
            assert torch.equal(got[name], w), name
            assert base + ".weight_scale" not in got

    config = json.loads((out / "config.json").read_text())
    assert config["quantization_config"] == q.quantization_config()
    assert config["model_type"] == "muse_glimmer"
    assert (out / "chat_template.jinja").read_text() == "{{ messages }}"
    assert (out / "tokenizer.json").exists()
    assert not (out / "reproduce").exists()
    assert not list(out.glob("*.partial"))
    assert report["quantized_modules"] == 8
    assert report["passthrough_not_fp16"] == []
    shards = sorted(p.name for p in out.glob("*.safetensors"))
    assert len(shards) > 1 and shards[-1].endswith(f"-of-{len(shards):05d}.safetensors")

    with pytest.raises(FileExistsError):
        q.convert(str(src), str(out), verbose=False)
    q.convert(str(src), str(out), overwrite=True, verbose=False)


def test_snap_matches_round(q):
    x = torch.cat([torch.linspace(0, 8, 4097), torch.tensor(q._E2M1_BOUNDS)])
    levels = torch.tensor(q.E2M1_LEVELS)
    assert torch.equal(q.e2m1_snap(x), levels[q.e2m1_round(x)])
