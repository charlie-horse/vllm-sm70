# SPDX-License-Identifier: Apache-2.0
"""Qwen4 MTP draft (speculative decoding, method "mtp") for SM70.

MTP (multi-token prediction) is one extra model layer, shipped with the
checkpoint, that guesses the next token from the main model's last hidden
state. ``Qwen4Sm70MTP`` is upstream's ``Qwen4ExpMTP`` (UP models/qwen4_exp/
nvidia/mtp.py) built with model.py's swaps, plus hyper-connection weights in
the model dtype and, for GGUF, the checkpoint's float layers left unquantized.
It takes the input embedding and lm_head from the main model.
mtp_config.py maps a ``qwen4_moe`` config to this class.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from vllm.config import VllmConfig
from vllm.models.qwen4_exp.nvidia import mtp as up_mtp

from .model import _sm70_build, hc_config_in, use_custom_ops

__all__ = ["Qwen4Sm70MTP", "mtp_unquantized_modules"]

_SHARED_PREFIXES = ("lm_head.", "model.embed_tokens.")


def mtp_unquantized_modules(names: Iterable[str], start: int) -> list[str]:
    """The ``mtp.`` entries of a GGUF unquantized-module list, with checkpoint
    layer ``mtp.layers.i`` renamed to the draft's ``mtp.layers.<start + i>``."""
    mtp = [n for n in names if n.startswith("mtp.")]
    return sorted(set(up_mtp._remap_ignored_layers(mtp, start)))


def _draft_quant_config_with(unquantized: list[str]):
    get = up_mtp.get_draft_quant_config

    def get_draft_quant_config(vllm_config):
        qc = get(vllm_config)
        if qc is not None and hasattr(qc, "unquantized_modules"):
            qc.unquantized_modules = list(unquantized)
        return qc

    return get_draft_quant_config


class Qwen4Sm70MTP(up_mtp.Qwen4ExpMTP):
    # Take the main model's input embedding and lm_head (eagle/utils.py).
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        mc = vllm_config.model_config
        if mc.dtype == torch.bfloat16:
            raise ValueError("Qwen4 on SM70 runs in float16 (--dtype half)")
        use_custom_ops(vllm_config.compilation_config)
        start = mc.hf_text_config.num_hidden_layers
        # The GGUF loader lists the checkpoint's float layers on this config.
        names = getattr(vllm_config.quant_config, "unquantized_modules", None) or []
        extra = (
            (up_mtp, "HyperConnectionConfig", hc_config_in(mc.dtype)),
            (
                up_mtp,
                "get_draft_quant_config",
                _draft_quant_config_with(mtp_unquantized_modules(names, start)),
            ),
        )
        with _sm70_build(mc.dtype, False, extra):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def own(items):
            for name, w in items:
                mapped = up_mtp._remap_mtp_weight_name(name)
                if mapped is not None and not mapped.startswith(_SHARED_PREFIXES):
                    yield name, w

        return super().load_weights(own(weights))
