# SPDX-License-Identifier: Apache-2.0
"""vllm-gguf-plugin weights adapter for Qwen4 GGUF files (arch "qwen4exp").

It reads every split of the model plus the mmproj file, turns the tensors
back into Hugging Face checkpoint names and layouts (mapping.py), and hands
them to the model's own load_weights in the plugin's format: quantized
tensors as `.qweight` bytes plus `.qweight_type`, the rest as floats. BF16
becomes fp16 (Volta has no bf16 maths); a value that overflows fp16 raises.
The n-gram table is not handed over: `ngram_table` holds it (ngram_q51.py).
For the MTP draft only the MTP layer's tensors are read.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING

import gguf
import torch
from vllm.transformers_utils.config import HFConfigParser
from vllm_gguf_plugin.config_parser import GGUFConfigParser
from vllm_gguf_plugin.gguf_utils import (
    detect_gguf_multimodal,
    is_gguf,
    maybe_patch_hf_config_from_gguf,
)
from vllm_gguf_plugin.weights_adapter.base import GGUFLoadSpec
from vllm_gguf_plugin.weights_adapter.default import GGUFWeightsAdapter

from vllm_sm70.models.qwen4_gguf import mapping
from vllm_sm70.models.qwen4_gguf.ngram_q51 import NGramTable

if TYPE_CHECKING:
    from vllm.config import ModelConfig


MTP_TYPE = "qwen4_exp_mtp"  # the MTP draft's config (qwen4_sm70/mtp_config.py)
MODEL_TYPES = (
    "qwen4_moe",
    "qwen4_moe_text",
    "qwen4_exp",
    "qwen4_exp_text",
    MTP_TYPE,
)


def to_fp16(name: str, x: torch.Tensor) -> torch.Tensor:
    """fp16 copy of a float tensor; raises if a finite value overflows."""
    y = x.to(torch.float16)
    if not torch.isfinite(y).all() and torch.isfinite(x).all():
        big = x.float().abs().max().item()
        raise ValueError(f"{name}: max |value| {big:g} overflows fp16")
    return y


def plugin_format(
    items: Iterable[tuple[str, mapping.Tensor]], float_dtype: torch.dtype
) -> Iterator[tuple[str, torch.Tensor]]:
    """(name, tensor) pairs as vllm-gguf-plugin's loaders expect them."""
    for name, t in items:
        if t.quantized:
            stem = name.removesuffix(".weight")
            yield stem + ".qweight_type", torch.tensor(int(t.qtype))
            yield stem + ".qweight", t.data
        elif t.data.is_floating_point() and t.qtype != gguf.GGMLQuantizationType.F32:
            yield (
                name,
                to_fp16(name, t.data) if float_dtype == torch.float16 else t.data,
            )
        else:
            yield name, t.data


def mtp_only(tensors: Iterable[mapping.Tensor], dims: mapping.Dims):
    """The tensors of GGUF blocks after the trunk (the MTP layers)."""
    for t in tensors:
        hit = mapping.find_rule(t.name)
        if hit is not None and hit[2] is not None and hit[2] >= dims.n_layer:
            yield t


def unquantized_modules(files: list[str], dims: mapping.Dims) -> list[str]:
    """HF module names that vLLM must build unquantized.

    Only modules that own a float `.weight`. The plugin matches these names
    as substrings of layer prefixes, so a parameter held directly by a
    parent (linear_attn.A_log) must not put the parent on the list.
    """
    out: set[str] = set()
    for path in files:
        for t in gguf.GGUFReader(path, "c").tensors:
            hit = mapping.find_rule(t.name)
            if hit is None or not hit[0].hf:
                continue
            rule, _, bid = hit
            if mapping.output_is_float(rule, t.tensor_type, dims):
                for h in rule.hf:
                    name = mapping.fill(h, bid, dims, 0)
                    if name.endswith(".weight"):
                        out.add(name.removesuffix(".weight"))
    return sorted(out)


class Qwen4GGUFAdapter(GGUFWeightsAdapter):
    """Adapter for Qwen4 GGUF files; see the module docstring."""

    ngram_table: NGramTable | None = None

    @classmethod
    def matches(cls, config) -> bool:
        return getattr(config, "model_type", None) in MODEL_TYPES

    @property
    def is_mtp(self) -> bool:
        return getattr(self.config, "model_type", None) == MTP_TYPE

    def _files(self, model_path: str) -> list[str]:
        files = self._get_all_gguf_files(model_path)
        mmproj = detect_gguf_multimodal(model_path)
        return files + ([mmproj] if mmproj else [])

    def unquantized_modules(self, files: list[str]) -> list[str]:
        return unquantized_modules(files, mapping.Dims.from_config(self.config))

    def prepare_loading(
        self, model_path: str, model_config: ModelConfig
    ) -> GGUFLoadSpec:
        model_config.hf_config = maybe_patch_hf_config_from_gguf(
            model_path, model_config.hf_config
        )
        self.config = model_config.hf_config
        files = self._files(model_path)
        if not self.is_mtp:
            self.ngram_table = NGramTable.from_gguf(files)
        self.load_spec = GGUFLoadSpec(
            weights_source=files,
            unquantized_modules=self.unquantized_modules(files),
        )
        return self.load_spec

    def prepare_weights(
        self, model_config: ModelConfig
    ) -> Iterator[tuple[str, torch.Tensor]]:
        dims = mapping.Dims.from_config(self.config)
        files = self.load_spec.weights_source
        tensors = mapping.read_gguf(files)
        if self.is_mtp:
            tensors = mtp_only(tensors, dims)
        else:
            yield from plugin_format(mapping.ple_constants(files), model_config.dtype)
        yield from plugin_format(mapping.to_hf(tensors, dims), model_config.dtype)


class Qwen4GGUFConfigParser(GGUFConfigParser):
    """The plugin's "gguf" config parser, plus the Qwen4 model types.

    The plugin's parser takes architectures from transformers' causal-LM
    table, which may lack qwen4_moe. A Qwen4 config keeps its own.
    """

    def parse(self, model, trust_remote_code, revision=None, code_revision=None, **kw):
        args = dict(revision=revision, code_revision=code_revision, **kw)
        config_dict, config = HFConfigParser().parse(
            self._resolve_config_source(model), trust_remote_code, **args
        )
        if config.model_type not in MODEL_TYPES:
            return super().parse(model, trust_remote_code, **args)
        if is_gguf(model):
            config = maybe_patch_hf_config_from_gguf(str(model), config)
        return config_dict, config
