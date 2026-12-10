# SPDX-License-Identifier: Apache-2.0
"""Qwen4 GGUF tensors (arch "qwen4exp") back to Hugging Face checkpoint form.

llama.cpp's converter (conversion/qwen4exp.py and qwen.py) merges, splits,
reorders and shifts tensors. Each op in this module undoes one of those
steps. Rows are independent in every GGUF type, so a row split or row
reorder works on the quantized bytes. A column split or reorder works on
bytes only at whole quant blocks; otherwise the tensor is dequantized.
Plain torch and gguf only: no vLLM import.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import gguf
import numpy as np
import torch

Q = gguf.GGMLQuantizationType
FLOAT_TYPES = (Q.F32, Q.F16, Q.BF16)
INT_TYPES = (Q.I8, Q.I16, Q.I32, Q.I64)


@dataclass
class Tensor:
    """One tensor. Quantized: uint8 bytes shaped [..., rows, row_bytes]."""

    name: str
    data: torch.Tensor
    qtype: Q

    @property
    def quantized(self) -> bool:
        return self.qtype not in FLOAT_TYPES + INT_TYPES


@dataclass(frozen=True)
class Dims:
    """The config sizes that the inverse ops need."""

    n_layer: int  # trunk layers; GGUF blocks >= n_layer are MTP layers
    hidden: int
    hc_count: int
    hc_lowrank: int
    k_heads: int  # linear-attention key heads
    v_heads: int  # linear-attention value heads
    k_dim: int
    v_dim: int
    indexer_q: int  # indexer heads x indexer head dim

    @classmethod
    def from_config(cls, cfg: Any) -> Dims:
        t = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        return cls(
            n_layer=t.num_hidden_layers,
            hidden=t.hidden_size,
            hc_count=t.hc_count,
            hc_lowrank=t.hc_lowrank,
            k_heads=t.linear_num_key_heads,
            v_heads=t.linear_num_value_heads,
            k_dim=t.linear_key_head_dim,
            v_dim=t.linear_value_head_dim,
            indexer_q=t.indexer_n_heads * t.indexer_head_dim,
        )

    @property
    def v_per_k(self) -> int:
        return self.v_heads // self.k_heads


@dataclass(frozen=True)
class Rule:
    """GGUF name(s) -> HF checkpoint name(s) -> vLLM parameter(s), via `op`.

    `{bid}` is the GGUF block. In `hf`, `{L}` is the HF layer prefix
    (trunk or MTP) and `{e}` the expert. `vllm` names the parameter of
    Qwen4ExpForConditionalGeneration (or Qwen4ExpMTP for `mtp.`) that vLLM's
    load_weights puts the HF tensor in; `[n]` is its shard. Several `gguf`
    names are inputs joined by one op.
    """

    gguf: tuple[str, ...]
    hf: tuple[str, ...]
    op: str
    vllm: tuple[str, ...]


def _r(
    gguf_: str | tuple[str, ...],
    hf: str | tuple[str, ...],
    op: str,
    vllm: str | tuple[str, ...],
) -> Rule:
    t = lambda x: (x,) if isinstance(x, str) else x
    return Rule(t(gguf_), t(hf), op, t(vllm))


_LM = "model.language_model"
_VL = "language_model.model"  # vLLM prefix of the text model
_HCX = ("hyper_connection.input_mix_weight_down_block_inject.weight",)
_SEQ = "{L}.linear_attn"
_VSEQ = "{V}.linear_attn"


def _hc(g: str, h: str) -> list[Rule]:
    p, v = f"{{L}}.{h}_hyper_connection", f"{{V}}.{h}_hyper_connection"
    blk = f"blk.{{bid}}.hc_{g}"
    return [
        _r(
            f"{blk}_norm.weight", f"{p}.hc_norm.weight", "minus1", f"{v}.hc_norm.weight"
        ),
        _r(
            f"{blk}_down_inject.weight",
            (f"{p}.input_mix_weight_down.weight", f"{p}.block_inject_weight.weight"),
            "split_down_inject",
            (
                f"{v}.input_mix_weight_down_block_inject.weight[0]",
                f"{v}.input_mix_weight_down_block_inject.weight[1]",
            ),
        ),
        _r(
            f"{blk}_down.weight",
            f"{p}.input_mix_weight_down.weight",
            "dequant",
            f"{v}.input_mix_weight_down_block_inject.weight[0]",
        ),
        _r(
            f"{blk}_inject.weight",
            f"{p}.block_inject_weight.weight",
            "dequant",
            f"{v}.input_mix_weight_down_block_inject.weight[1]",
        ),
        _r(
            f"{blk}_up.weight",
            f"{p}.input_mix_weight_up.weight",
            "dequant",
            f"{v}.input_mix_weight_up.weight",
        ),
    ]


def _keep(g: str, h: str, v: str | None = None) -> Rule:
    return _r(g, h, "keep", v or h)


_B = "blk.{bid}"
_FFN = [
    ("gate", "gate_proj", "[w1]"),
    ("up", "up_proj", "[w3]"),
    ("down", "down_proj", "[w2]"),
]

RULES: tuple[Rule, ...] = (
    # vLLM builds embed_tokens without the quant config: hand it floats.
    _r(
        "token_embd.weight",
        f"{_LM}.embed_tokens.weight",
        "dequant",
        f"{_VL}.embed_tokens.weight",
    ),
    _keep("output.weight", "lm_head.weight", "language_model.lm_head.weight"),
    _r(
        "output_hc_norm.weight",
        f"{_LM}.hyper_connection_mixer.hc_norm.weight",
        "minus1",
        f"{_VL}.hyper_connection_mixer.hc_norm.weight",
    ),
    _r(
        "output_hc_down.weight",
        f"{_LM}.hyper_connection_mixer.input_mix_weight_down.weight",
        "dequant",
        f"{_VL}.hyper_connection_mixer.input_mix_weight_down.weight",
    ),
    _r(
        "output_hc_up.weight",
        f"{_LM}.hyper_connection_mixer.input_mix_weight_up.weight",
        "dequant",
        f"{_VL}.hyper_connection_mixer.input_mix_weight_up.weight",
    ),
    # The n-gram table stays quantized outside vLLM's loader (ngram_q51.py).
    _r("per_layer_token_embd.weight", (), "ngram_table", ()),
    *_hc("attn", "attn"),
    *_hc("ffn", "mlp"),
    # Gated DeltaNet (linear attention) layers.
    _r(
        f"{_B}.attn_qkv_gate.weight",
        (f"{_SEQ}.in_proj_qkv.weight", f"{_SEQ}.in_proj_z.weight"),
        "split_qkv_gate",
        (f"{_VSEQ}.in_proj_qkvz.weight[0,1,2]", f"{_VSEQ}.in_proj_qkvz.weight[3]"),
    ),
    _r(
        f"{_B}.attn_qkv.weight",
        f"{_SEQ}.in_proj_qkv.weight",
        "v_qkv_rows",
        f"{_VSEQ}.in_proj_qkvz.weight[0,1,2]",
    ),
    _r(
        f"{_B}.attn_gate.weight",
        f"{_SEQ}.in_proj_z.weight",
        "v_rows",
        f"{_VSEQ}.in_proj_qkvz.weight[3]",
    ),
    _r(
        f"{_B}.ssm_beta_alpha.weight",
        (f"{_SEQ}.in_proj_b.weight", f"{_SEQ}.in_proj_a.weight"),
        "split_beta_alpha",
        (f"{_VSEQ}.in_proj_ba.weight[0]", f"{_VSEQ}.in_proj_ba.weight[1]"),
    ),
    _r(
        f"{_B}.ssm_beta.weight",
        f"{_SEQ}.in_proj_b.weight",
        "v_head_rows",
        f"{_VSEQ}.in_proj_ba.weight[0]",
    ),
    _r(
        f"{_B}.ssm_alpha.weight",
        f"{_SEQ}.in_proj_a.weight",
        "v_head_rows",
        f"{_VSEQ}.in_proj_ba.weight[1]",
    ),
    _r(
        f"{_B}.ssm_out.weight",
        f"{_SEQ}.out_proj.weight",
        "v_cols",
        f"{_VSEQ}.out_proj.weight",
    ),
    _r(
        f"{_B}.ssm_conv1d.weight",
        f"{_SEQ}.conv1d.weight",
        "v_conv",
        f"{_VSEQ}.conv1d.weight",
    ),
    _r(f"{_B}.ssm_a", f"{_SEQ}.A_log", "a_log", f"{_VSEQ}.A_log"),
    _r(f"{_B}.ssm_dt.bias", f"{_SEQ}.dt_bias", "v_head_rows", f"{_VSEQ}.dt_bias"),
    _keep(f"{_B}.ssm_norm.weight", f"{_SEQ}.norm.weight", f"{_VSEQ}.norm.weight"),
    # QSA (full attention) layers.
    _keep(
        f"{_B}.attn_q.weight",
        "{L}.self_attn.q_proj.weight",
        "{V}.self_attn.qkv_proj.weight[q]",
    ),
    _keep(
        f"{_B}.attn_k.weight",
        "{L}.self_attn.k_proj.weight",
        "{V}.self_attn.qkv_proj.weight[k]",
    ),
    _keep(
        f"{_B}.attn_v.weight",
        "{L}.self_attn.v_proj.weight",
        "{V}.self_attn.qkv_proj.weight[v]",
    ),
    _keep(
        f"{_B}.attn_output.weight",
        "{L}.self_attn.o_proj.weight",
        "{V}.self_attn.o_proj.weight",
    ),
    _r(
        f"{_B}.attn_q_norm.weight",
        "{L}.self_attn.q_norm.weight",
        "minus1",
        "{V}.self_attn.q_norm.weight",
    ),
    _r(
        f"{_B}.attn_k_norm.weight",
        "{L}.self_attn.k_norm.weight",
        "minus1",
        "{V}.self_attn.k_norm.weight",
    ),
    _r(
        (f"{_B}.indexer.q_proj.weight", f"{_B}.indexer.k_proj.weight"),
        "{L}.self_attn.indexer.index_qk_proj.weight",
        "join_rows",
        "{V}.self_attn.qkv_proj.weight[3]",
    ),
    _r(
        f"{_B}.indexer.q_norm.weight",
        "{L}.self_attn.indexer.q_layernorm.weight",
        "minus1",
        "{V}.self_attn.indexer.q_layernorm.weight",
    ),
    _r(
        f"{_B}.indexer.k_norm.weight",
        "{L}.self_attn.indexer.k_layernorm.weight",
        "minus1",
        "{V}.self_attn.indexer.k_layernorm.weight",
    ),
    # MoE.
    _keep(f"{_B}.ffn_gate_inp.weight", "{L}.mlp.gate.weight", "{V}.mlp.gate.weight"),
    _r(
        f"{_B}.ffn_gate_inp_shexp.weight",
        "{L}.mlp.shared_expert_gate.weight",
        "row",
        "{V}.mlp.shared_expert_gate.weight",
    ),
    _keep(
        f"{_B}.ffn_gate_shexp.weight",
        "{L}.mlp.shared_expert.gate_proj.weight",
        "{V}.mlp.shared_expert.gate_up_proj.weight[0]",
    ),
    _keep(
        f"{_B}.ffn_up_shexp.weight",
        "{L}.mlp.shared_expert.up_proj.weight",
        "{V}.mlp.shared_expert.gate_up_proj.weight[1]",
    ),
    _keep(
        f"{_B}.ffn_down_shexp.weight",
        "{L}.mlp.shared_expert.down_proj.weight",
        "{V}.mlp.shared_expert.down_proj.weight",
    ),
    *(
        _r(
            f"{_B}.ffn_{g}_exps.weight",
            f"{{L}}.mlp.experts.{{e}}.{h}.weight",
            "experts",
            f"{{V}}.mlp.experts.w{'2' if g == 'down' else '13'}_weight{s}",
        )
        for g, h, s in _FFN
    ),
    _r(
        f"{_B}.ffn_gate_up_exps.weight",
        ("{L}.mlp.experts.{e}.gate_proj.weight", "{L}.mlp.experts.{e}.up_proj.weight"),
        "experts_gate_up",
        ("{V}.mlp.experts.w13_weight[w1]", "{V}.mlp.experts.w13_weight[w3]"),
    ),
    # PLE layer (the n-gram table's projections).
    _keep(
        f"{_B}.ple_key.weight", "{L}.ple.key_proj.weight", "{V}.ple.kv_proj.weight[0]"
    ),
    _keep(
        f"{_B}.ple_value.weight",
        "{L}.ple.value_proj.weight",
        "{V}.ple.kv_proj.weight[1]",
    ),
    *(
        _r(
            f"{_B}.ple_norm_{n}.weight",
            f"{{L}}.ple.norm_{n}.weight",
            "minus1",
            f"{{V}}.ple.norm_{n}.weight",
        )
        for n in ("key", "query", "conv")
    ),
    _r(
        f"{_B}.ple_conv1d.weight",
        "{L}.ple.conv1d.weight",
        "conv",
        "{V}.ple.conv1d.weight",
    ),
    # MTP head.
    _r(
        f"{_B}.nextn.eh_proj.weight",
        ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"),
        "split_cols",
        ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"),
    ),
    _r(
        f"{_B}.nextn.enorm.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "minus1",
        "mtp.pre_fc_norm_embedding.weight",
    ),
    _r(
        f"{_B}.nextn.hnorm.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "minus1",
        "mtp.pre_fc_norm_hidden.weight",
    ),
    _r(
        f"{_B}.nextn.hc_head_norm.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "minus1",
        "mtp.hyper_connection_mixer.hc_norm.weight",
    ),
    _r(
        f"{_B}.nextn.hc_head_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "dequant",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    ),
    _r(
        f"{_B}.nextn.hc_head_up.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "dequant",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    ),
    # Vision tower (mmproj file, projector qwen3vl_merger).
    *(
        _keep(
            f"v.blk.{{bid}}.{g}.{s}",
            f"model.visual.blocks.{{bid}}.{h}.{s}",
            f"visual.blocks.{{bid}}.{vh}.{s}",
        )
        for g, h, vh in (
            ("attn_qkv", "attn.qkv", "attn.qkv"),
            ("attn_out", "attn.proj", "attn.proj"),
            ("ffn_up", "mlp.linear_fc1", "mlp.linear_fc1"),
            ("ffn_down", "mlp.linear_fc2", "mlp.linear_fc2"),
            ("ln1", "norm1", "norm1"),
            ("ln2", "norm2", "norm2"),
        )
        for s in ("weight", "bias")
    ),
    _r(
        ("v.patch_embd.weight", "v.patch_embd.weight.1"),
        "model.visual.patch_embed.proj.weight",
        "stack_t",
        "visual.patch_embed.proj.weight",
    ),
    _keep(
        "v.patch_embd.bias",
        "model.visual.patch_embed.proj.bias",
        "visual.patch_embed.proj.bias",
    ),
    _keep(
        "v.position_embd.weight",
        "model.visual.pos_embed.weight",
        "visual.pos_embed.weight",
    ),
    *(
        _keep(f"{g}.{s}", f"model.visual.merger.{h}.{s}", f"visual.merger.{h}.{s}")
        for g, h in (
            ("v.post_ln", "norm"),
            ("mm.0", "linear_fc1"),
            ("mm.2", "linear_fc2"),
        )
        for s in ("weight", "bias")
    ),
)


def _compile(t: str) -> re.Pattern[str]:
    return re.compile(re.escape(t).replace(r"\{bid\}", r"(?P<bid>\d+)") + "$")


_INDEX: list[tuple[re.Pattern[str], Rule, int]] = [
    (_compile(g), rule, i) for rule in RULES for i, g in enumerate(rule.gguf)
]


def find_rule(name: str) -> tuple[Rule, int, int | None] | None:
    """(rule, input position, block) for a GGUF name, or None."""
    for pat, rule, i in _INDEX:
        if m := pat.match(name):
            bid = m.groupdict().get("bid")
            return rule, i, None if bid is None else int(bid)
    return None


def layer_prefix(bid: int, dims: Dims) -> tuple[str, str]:
    """HF and vLLM name prefixes of GGUF block `bid` (MTP after the trunk)."""
    if bid < dims.n_layer:
        return f"{_LM}.layers.{bid}", f"{_VL}.layers.{bid}"
    return f"mtp.layers.{bid - dims.n_layer}", f"mtp.layers.{bid - dims.n_layer}"


def fill(template: str, bid: int | None, dims: Dims, e: int | None = None) -> str:
    if bid is not None:
        hf, vl = layer_prefix(bid, dims)
        template = template.replace("{L}", hf).replace("{V}", vl)
        template = template.replace("{bid}", str(bid))
    return template if e is None else template.replace("{e}", str(e))


# ---- tensor helpers --------------------------------------------------------


def block_bytes(qtype: Q) -> tuple[int, int]:
    """(elements, bytes) of one quant block."""
    return gguf.GGML_QUANT_SIZES[qtype]


def dequant(t: Tensor) -> torch.Tensor:
    """float32 values of `t`, in torch (row-major, ggml dims reversed)."""
    if not t.quantized:
        return t.data.float()
    arr = gguf.quants.dequantize(t.data.numpy(), t.qtype)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


def _swap_groups(x: torch.Tensor, dim: int, a: int, b: int) -> torch.Tensor:
    """View `dim` as [a, b, rest] and swap the a and b axes."""
    dim %= x.dim()
    shape = list(x.shape)
    rest = shape[dim] // (a * b)
    y = x.reshape(*shape[:dim], a, b, rest, *shape[dim + 1 :])
    return y.transpose(dim, dim + 1).contiguous().reshape(shape)


def inv_v_order(x: torch.Tensor, dim: int, dims: Dims) -> torch.Tensor:
    """Undo `_reorder_v_heads`: tiled [V/K, K] head order back to grouped [K, V/K]."""
    return _swap_groups(x, dim, dims.v_per_k, dims.k_heads)


def fwd_v_order(x: torch.Tensor, dim: int, dims: Dims) -> torch.Tensor:
    """The converter's `_reorder_v_heads` (used by the tests)."""
    return _swap_groups(x, dim, dims.k_heads, dims.v_per_k)


def _rows(t: Tensor, start: int, stop: int) -> torch.Tensor:
    return t.data[..., start:stop, :]


def _cols(t: Tensor, start: int, stop: int) -> Tensor:
    """Columns [start, stop) of `t`: bytes when on block edges, else float."""
    if not t.quantized:
        return Tensor(t.name, t.data[..., start:stop], t.qtype)
    blk, size = block_bytes(t.qtype)
    if start % blk == 0 and stop % blk == 0:
        return Tensor(
            t.name, t.data[..., start // blk * size : stop // blk * size], t.qtype
        )
    return Tensor(t.name, dequant(t)[..., start:stop], Q.F32)


def _with(t: Tensor, data: torch.Tensor, qtype: Q | None = None) -> Tensor:
    return Tensor(t.name, data, t.qtype if qtype is None else qtype)


def _float(data: torch.Tensor) -> Tensor:
    return Tensor("", data, Q.F32)


def apply_op(rule: Rule, ins: list[Tensor], dims: Dims) -> list[Tensor]:
    """Run `rule.op` on its GGUF inputs; one output per `rule.hf` name."""
    op, t = rule.op, ins[0]
    if op == "keep":
        return [t]
    if op == "dequant":
        return [_float(dequant(t))]
    if op == "minus1":
        return [_float(dequant(t) - 1)]
    if op == "row":
        return [_with(t, t.data.reshape(1, -1))]
    if op in ("conv", "v_conv"):
        x = dequant(t) if t.quantized else t.data
        if op == "v_conv":
            qk = 2 * dims.k_heads * dims.k_dim
            x = torch.cat([x[:qk], inv_v_order(x[qk:], 0, dims)])
        return [_with(t, x.unsqueeze(1), None if not t.quantized else Q.F32)]
    if op == "a_log":
        return [_float(torch.log(-inv_v_order(dequant(t), 0, dims)))]
    if op == "v_head_rows":
        return [_with(t, inv_v_order(t.data, -2 if t.data.dim() > 1 else 0, dims))]
    if op == "v_rows":
        return [_with(t, inv_v_order(t.data, -2, dims))]
    if op == "v_qkv_rows":
        return [_v_qkv(t, dims)]
    if op == "v_cols":
        return [_v_cols(t, dims)]
    if op == "split_qkv_gate":
        n = 2 * dims.k_heads * dims.k_dim + dims.v_heads * dims.v_dim
        qkv = _with(t, _rows(t, 0, n))
        z = _with(t, _rows(t, n, t.data.shape[-2]))
        return [_v_qkv(qkv, dims), _with(z, inv_v_order(z.data, -2, dims))]
    if op == "split_beta_alpha":
        n = dims.v_heads
        return [
            _with(t, inv_v_order(_rows(t, i * n, (i + 1) * n), -2, dims))
            for i in range(2)
        ]
    if op == "split_down_inject":
        x = dequant(t)
        return [_float(x[: dims.hc_lowrank]), _float(x[dims.hc_lowrank :])]
    if op == "join_rows":
        return [_with(t, torch.cat([i.data for i in ins], dim=-2))]
    if op == "stack_t":
        return [_with(t, torch.stack([i.data for i in ins], dim=2))]
    if op == "split_cols":
        return [_cols(t, 0, dims.hidden), _cols(t, dims.hidden, t_cols(t))]
    if op == "experts":
        return [t]
    if op == "experts_gate_up":
        half = t.data.shape[-2] // 2
        return [_with(t, _rows(t, 0, half)), _with(t, _rows(t, half, 2 * half))]
    raise ValueError(f"unknown op {op!r}")


def t_cols(t: Tensor) -> int:
    """Logical column count of `t`."""
    if not t.quantized:
        return t.data.shape[-1]
    blk, size = block_bytes(t.qtype)
    return t.data.shape[-1] // size * blk


def _v_qkv(t: Tensor, dims: Dims) -> Tensor:
    qk = 2 * dims.k_heads * dims.k_dim
    v = inv_v_order(_rows(t, qk, t.data.shape[-2]), -2, dims)
    return _with(t, torch.cat([_rows(t, 0, qk), v], dim=-2))


def _v_cols(t: Tensor, dims: Dims) -> Tensor:
    if t.quantized:
        blk = block_bytes(t.qtype)[0]
        if dims.v_dim % blk == 0:
            return _with(t, inv_v_order(t.data, -1, dims))
        t = _float(dequant(t))
    return _with(t, inv_v_order(t.data, -1, dims))


_FLOAT_OPS = ("dequant", "minus1", "split_down_inject", "a_log", "conv", "v_conv")


def output_is_float(rule: Rule, qtype: Q, dims: Dims) -> bool:
    """Whether `rule` turns a `qtype` input into float output."""
    if qtype in FLOAT_TYPES or rule.op in _FLOAT_OPS:
        return True
    blk = block_bytes(qtype)[0]
    if rule.op == "v_cols":
        return dims.v_dim % blk != 0
    if rule.op == "split_cols":
        return dims.hidden % blk != 0
    return False


# ---- streaming -------------------------------------------------------------


def read_gguf(paths: Iterable[str]) -> Iterator[Tensor]:
    """Every tensor of `paths` as Tensor (BF16 as torch.bfloat16)."""
    for path in paths:
        reader = gguf.GGUFReader(path, "c")
        for t in reader.tensors:
            data = np.asarray(t.data)
            if t.tensor_type == gguf.GGMLQuantizationType.BF16:
                data = torch.from_numpy(data.view(np.uint16)).view(torch.bfloat16)
            else:
                data = torch.from_numpy(data)
            yield Tensor(t.name, data, t.tensor_type)


_PLE_KV = {
    "layer_multipliers": "layer_multipliers",
    "head_offsets": "ngram_heads_offsets",
    "head_vocab_sizes": "ngram_heads_vocab_sizes",
}


def ple_constants(paths: Iterable[str]) -> Iterator[tuple[str, Tensor]]:
    """The n-gram hash constants, which the converter moved to GGUF KV.

    GGUF `ple.layers` is 0-based like the HF tensor names (the HF config's
    `ple_layer_ids` is 1-based). The values are int64 and stay exact.
    """
    for path in paths:
        fields = gguf.GGUFReader(path, "c").fields
        arch = fields.get("general.architecture")
        if arch is None or arch.contents() != "qwen4exp":
            continue
        layers = fields.get("qwen4exp.ple.layers")
        if layers is None:
            continue
        for layer in layers.contents():
            for kv, hf in _PLE_KV.items():
                vals = fields[f"qwen4exp.ple.{kv}"].contents()
                name = f"{_LM}.layers.{layer}.ple.ple_embedding.{hf}"
                yield name, Tensor(name, torch.tensor(vals, dtype=torch.int64), Q.I64)
        return


def to_hf(tensors: Iterable[Tensor], dims: Dims) -> Iterator[tuple[str, Tensor]]:
    """HF-named tensors for a stream of GGUF tensors.

    Experts come out one per expert. A rule with several inputs waits for
    all of them. Unknown names raise, so a new converter tensor is noticed.
    """
    pending: dict[tuple[int, int | None], dict[int, Tensor]] = {}
    for t in tensors:
        hit = find_rule(t.name)
        if hit is None:
            raise KeyError(f"no qwen4exp GGUF rule for tensor {t.name!r}")
        rule, pos, bid = hit
        if rule.op == "ngram_table":
            continue
        if len(rule.gguf) > 1:
            key = (RULES.index(rule), bid)
            got = pending.setdefault(key, {})
            got[pos] = t
            if len(got) < len(rule.gguf):
                continue
            ins = [got[i] for i in range(len(rule.gguf))]
            del pending[key]
        else:
            ins = [t]
        outs = apply_op(rule, ins, dims)
        for template, out in zip(rule.hf, outs, strict=True):
            if rule.op.startswith("experts"):
                for e, one in enumerate(out.data.unbind(0)):
                    yield fill(template, bid, dims, e), Tensor(t.name, one, out.qtype)
            else:
                yield fill(template, bid, dims), out
    if pending:
        raise ValueError(f"GGUF tensors missing their partner: {sorted(pending)}")
