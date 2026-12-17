# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (qwen4_moe / Qwen4Exp) text model for SM70.

Upstream's ``Qwen4ExpForConditionalGeneration`` (UP models/qwen4_exp/nvidia/
model.py:937) built with swaps: QSA layers are ``Qwen4Sm70QSAAttention``
(qsa_layer.py), hyper-connection weights take the model dtype instead of
bf16 (UP model.py:267, 457), and the MoE shared expert is moe_glue.py's
``Qwen4Sm70SharedMLP``. From a GGUF checkpoint the n-gram table is also
swapped, for ngram_table.py's memory-mapped Q5_1 table. Each swap replaces
a name in an upstream module only while this class is built.
Speculative decoding takes method "mtp" (mtp.py) or "dflash": with aux
layers set (``SupportsEagle3``, dflash.py) ``forward`` returns
``(hidden, [attention input of each listed layer...])``. The model is never
torch.compiled, so vLLM's custom ops are switched on for it
(``use_custom_ops``); VLLM_SM70_QWEN4_CUSTOM_OPS=0 keeps vLLM's choice.
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterable, Iterator

import torch
from vllm.config import VllmConfig
from vllm.model_executor.models import qwen3_next as up_qwen3_next
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.models.qwen4_exp.nvidia import model as up_model
from vllm.models.qwen4_exp.nvidia import ngram_embedding as up_ngram

from .dflash import AuxTaps
from .ngram_table import Qwen4Sm70NGramTable, attach_ngram_tables
from .qsa_layer import Qwen4Sm70QSAAttention

__all__ = ["Qwen4Sm70ForConditionalGeneration"]


_TABLE_CLASSES = ("Qwen4ExpPLEDeviceEmbedding", "Qwen4ExpPLEPinnedHostEmbedding")


def is_gguf(model_config) -> bool:
    return model_config.quantization == "gguf" or str(model_config.model).endswith(
        ".gguf"
    )


def hc_config_in(dtype: torch.dtype):
    """Upstream's HyperConnectionConfig, with weights in `dtype`."""
    hc_config = up_model.HyperConnectionConfig

    def hc_config_in_model_dtype(**kwargs):
        return dataclasses.replace(hc_config(**kwargs), params_dtype=dtype)

    return hc_config_in_model_dtype


@contextlib.contextmanager
def _sm70_build(dtype: torch.dtype, gguf: bool, extra: tuple = ()) -> Iterator[None]:
    """Make the swaps (module docstring), plus `extra` (module, name, value)
    swaps, while a model is built."""
    swaps = [
        (up_model, "Qwen4ExpQSAAttention", Qwen4Sm70QSAAttention),
        (up_model, "HyperConnectionConfig", hc_config_in(dtype)),
        *extra,
    ]
    from vllm_sm70 import envs

    if envs.VLLM_SM70_QWEN4_SHARED_GATE:
        from .moe_glue import Qwen4Sm70SharedMLP

        swaps.append((up_qwen3_next, "Qwen3NextMLP", Qwen4Sm70SharedMLP))
    if gguf:
        swaps += [(up_ngram, name, Qwen4Sm70NGramTable) for name in _TABLE_CLASSES]
    saved = [(module, name, getattr(module, name)) for module, name, _ in swaps]
    try:
        for module, name, value in swaps:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def check_speculative_config(spec) -> None:
    """Refuse a speculative method other than "mtp" and "dflash", "mtp" with
    VLLM_SM70_QWEN4_MTP=0 and "dflash" with VLLM_SM70_QWEN4_DFLASH=0."""
    from vllm_sm70 import envs

    if spec is None:
        return
    method = getattr(spec, "method", None)
    switch = {"mtp": "VLLM_SM70_QWEN4_MTP", "dflash": "VLLM_SM70_QWEN4_DFLASH"}
    if method not in switch:
        raise NotImplementedError(
            "Qwen4 on SM70 supports only speculative methods mtp and dflash"
        )
    if not getattr(envs, switch[method]):
        raise NotImplementedError(
            f"Qwen4 on SM70: {switch[method]}=0 refuses speculative method {method}"
        )


def use_custom_ops(compilation_config) -> bool:
    """Turn vLLM's custom ops on where the config turned them all off (it
    does so for torch.compile, which never runs on this model). Returns
    whether it changed the config."""
    from vllm_sm70 import envs

    ops = compilation_config.custom_ops
    if not envs.VLLM_SM70_QWEN4_CUSTOM_OPS or "none" not in ops:
        return False
    ops[ops.index("none")] = "all"
    return True


class Qwen4Sm70ForConditionalGeneration(
    up_model.Qwen4ExpForConditionalGeneration, SupportsEagle3
):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        check_speculative_config(vllm_config.speculative_config)
        use_custom_ops(vllm_config.compilation_config)
        dtype = vllm_config.model_config.dtype
        if dtype == torch.bfloat16:
            raise ValueError("Qwen4 on SM70 runs in float16 (--dtype half)")
        with _sm70_build(dtype, is_gguf(vllm_config.model_config)):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.aux_taps = AuxTaps()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.aux_taps.set_layers(self.language_model.model.layers, layers)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        n = len(self.language_model.model.layers)
        return (2, n // 2, n - 3)

    def forward(self, *args, **kwargs):
        if not self.aux_taps.layer_ids:
            return super().forward(*args, **kwargs)
        return self.aux_taps.run(super().forward, *args, **kwargs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = super().load_weights(weights)
        # The GGUF file: with a separate --hf-config-path, `model` is that dir.
        mc = self.model_config
        attach_ngram_tables(self, str(getattr(mc, "model_weights", "") or mc.model))
        return loaded
