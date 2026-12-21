# SPDX-License-Identifier: Apache-2.0
"""A tiny Muse Glimmer checkpoint in the layout of Meta's ModelOpt
MIXED_PRECISION package: text MLP NVFP4 (with input_scale), attention,
embeddings and LM head W4A16_NVFP4, vision q/k/v/proj and fc2 MXFP8
(``weight_scale_inv``), vision fc1 W4A16_NVFP4, excluded modules BF16.
Fused groups [q, k, v, gate] and [gate, up] share one ``weight_scale_2``.
Every quantized tensor also has its exact FP32 dequantized value in
``dense``, computed here from the stored codes and scales.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
E2M1_SIGNED = torch.cat((E2M1, -E2M1))


def nvfp4_quantize(w: torch.Tensor, amax: float | None = None):
    """ModelOpt NVFP4: weight_scale_2 = amax/2688, e4m3 block scales clamped
    to [2^-9, 448], E2M1 codes by nearest value. Returns (packed u8, block
    e4m3, scale_2 FP32 [1], dense FP32)."""
    n, k = w.shape
    amax = float(w.abs().amax()) if amax is None else amax
    g = torch.tensor([amax / 2688.0], dtype=torch.float32)
    blocks = w.reshape(n, k // 16, 16)
    block = (blocks.abs().amax(-1) / 6.0 / g).clamp(2.0**-9, 448.0)
    block = block.to(torch.float8_e4m3fn)
    scale = block.float() * g
    x = blocks / scale.unsqueeze(-1)
    codes = (x.abs().unsqueeze(-1) - E2M1).abs().argmin(-1)
    codes = codes + 8 * ((x < 0) & (codes > 0)).long()
    codes = codes.reshape(n, k).to(torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    dense = E2M1_SIGNED[codes.long()] * scale.repeat_interleave(16, dim=1)
    return packed, block, g, dense


def mxfp8_quantize(w: torch.Tensor):
    """MXFP8: one power-of-two scale per 32 values, e4m3 values. Returns
    (e4m3 weight, u8 E8M0 exponent, dense FP32)."""
    n, k = w.shape
    blocks = w.reshape(n, k // 32, 32)
    e = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-30) / 448.0))
    exponent = (e + 127).clamp(0, 254).to(torch.uint8)
    scale = torch.exp2(exponent.float() - 127)
    values = (blocks / scale.unsqueeze(-1)).reshape(n, k).to(torch.float8_e4m3fn)
    dense = values.float() * scale.repeat_interleave(32, dim=1)
    return values, exponent, dense


@dataclass
class StockCheckpoint:
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    dense: dict[str, torch.Tensor] = field(default_factory=dict)
    quantized_layers: dict[str, dict] = field(default_factory=dict)

    def quant_config(self) -> dict:
        return {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "exclude_modules": list(EXCLUDE),
            "quantized_layers": dict(self.quantized_layers),
        }

    def add_nvfp4(self, name: str, w: torch.Tensor, algo: str, amax=None) -> None:
        packed, block, g, dense = nvfp4_quantize(w, amax)
        self.tensors |= {
            f"{name}.weight": packed,
            f"{name}.weight_scale": block,
            f"{name}.weight_scale_2": g if algo == "W4A16_NVFP4" else g.reshape(()),
        }
        if algo == "NVFP4":
            self.tensors[f"{name}.input_scale"] = torch.tensor(0.01)
        self.dense[name] = dense
        self.quantized_layers[name] = {"quant_algo": algo, "group_size": 16}

    def add_mxfp8(self, name: str, w: torch.Tensor) -> None:
        values, exponent, dense = mxfp8_quantize(w)
        self.tensors |= {f"{name}.weight": values, f"{name}.weight_scale_inv": exponent}
        self.dense[name] = dense
        self.quantized_layers[name] = {"quant_algo": "MXFP8", "group_size": 32}

    def add_plain(self, name: str, w: torch.Tensor) -> None:
        self.tensors[name] = w.to(torch.bfloat16)


EXCLUDE = (
    "model.vision_tower.patch_embedder.patch_embedding",
    "model.vision_adapter.fc1",
    "model.vision_adapter.fc2",
    "model.vision_projection",
)


def build(
    hidden=64, inter=96, heads=4, kv_heads=2, head_dim=16, vocab=128,
    v_hidden=64, v_inter=96, proj_hidden=48, patch_dim=24, seed=0,
) -> StockCheckpoint:  # fmt: skip
    """One text layer and one vision layer, every format of the package."""
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, std=0.05):
        return torch.randn(*shape, generator=g) * std

    ck = StockCheckpoint()
    t = "model.language_model."
    ck.add_nvfp4(f"{t}embed_tokens", rnd(vocab, hidden, std=1.0), "W4A16_NVFP4")
    attn = {
        "q_proj": rnd(heads * head_dim, hidden),
        "k_proj": rnd(kv_heads * head_dim, hidden),
        "v_proj": rnd(kv_heads * head_dim, hidden),
        "gate_proj": rnd(heads * head_dim, hidden),
    }
    amax = max(float(w.abs().amax()) for w in attn.values())
    for n, w in attn.items():
        ck.add_nvfp4(f"{t}layers.0.self_attn.{n}", w, "W4A16_NVFP4", amax)
    ck.add_nvfp4(f"{t}layers.0.self_attn.o_proj", rnd(hidden, heads * head_dim), "W4A16_NVFP4")
    mlp = {"gate_proj": rnd(inter, hidden), "up_proj": rnd(inter, hidden)}
    amax = max(float(w.abs().amax()) for w in mlp.values())
    for n, w in mlp.items():
        ck.add_nvfp4(f"{t}layers.0.mlp.{n}", w, "NVFP4", amax)
    ck.add_nvfp4(f"{t}layers.0.mlp.down_proj", rnd(hidden, inter), "NVFP4")
    for n in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
        ck.add_plain(f"{t}layers.0.{n}_layernorm.weight", rnd(hidden))
    ck.add_plain(f"{t}norm.weight", 1 + rnd(hidden))
    ck.add_nvfp4("lm_head", rnd(vocab, hidden), "W4A16_NVFP4")

    v = "model.vision_tower."
    for n in ("q_proj", "k_proj", "v_proj", "proj"):
        ck.add_mxfp8(f"{v}layers.0.attn.{n}", rnd(v_hidden, v_hidden))
        ck.add_plain(f"{v}layers.0.attn.{n}.bias", rnd(v_hidden))
    ck.add_nvfp4(f"{v}layers.0.mlp.fc1", rnd(v_inter, v_hidden), "W4A16_NVFP4")
    ck.add_plain(f"{v}layers.0.mlp.fc1.bias", rnd(v_inter))
    ck.add_mxfp8(f"{v}layers.0.mlp.fc2", rnd(v_hidden, v_inter))
    ck.add_plain(f"{v}layers.0.mlp.fc2.bias", rnd(v_hidden))
    ck.add_plain(f"{v}patch_embedder.patch_embedding.weight", rnd(v_hidden, patch_dim))
    ck.add_plain("model.vision_adapter.fc1.weight", rnd(proj_hidden, 4 * v_hidden))
    ck.add_plain("model.vision_adapter.fc2.weight", rnd(proj_hidden, proj_hidden))
    ck.add_plain("model.vision_projection.weight", rnd(hidden, proj_hidden))
    return ck
