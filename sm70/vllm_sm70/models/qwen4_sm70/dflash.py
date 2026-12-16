# SPDX-License-Identifier: Apache-2.0
"""Feature taps of the Qwen4 target for a DFlash draft.

A DFlash draft reads "aux hidden states": copies of the target's inner
states at a few layers. For Qwen4 the tap of layer L is the input of L's
attention sublayer: the single stream the hyper-connection mix makes from
the residual streams (``block_input`` in upstream's decoder layer), the
same tap as SGLang's Qwen4 model. vLLM passes ids in its own "+1" form (target_layer_ids [19, 23] arrive as
layers 20, 24), so layer L is read directly.

``with_dflash`` lets upstream's Qwen4Exp config hook pass method "dflash".
``register`` makes a DFlash draft of a GGUF Qwen4 target read its own
config.json and weights: vLLM gives the draft the target's config and load
format, and the GGUF plugin's ones rename the draft's architecture and take
its folder for a GGUF file.
``AuxTaps`` hooks the attention sublayer of each listed layer and clones its
input into the list of the running forward. The hooks run inside CUDA graph
capture, so a replay rewrites the same tensors.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

__all__ = ["AuxTaps", "attention_sublayer", "register", "with_dflash"]

QWEN4_TYPES = ("qwen4_moe", "qwen4_moe_text")


def own_config_format(configure):
    """`configure` (a speculator config's classmethod body), run with the
    target's config format "auto" while it builds the draft config, when
    the target is a Qwen4 GGUF model and the draft is not a GGUF file. The
    draft then also gets load format "auto" unless it has a load config."""

    def wrapped(cls, spec) -> None:
        target = spec.target_model_config
        text = getattr(target, "hf_text_config", None)
        switch = (
            getattr(target, "config_format", None) == "gguf"
            and getattr(text, "model_type", None) in QWEN4_TYPES
            and isinstance(spec.model, str)
            and not spec.model.endswith(".gguf")
        )
        if not switch:
            return configure(cls, spec)
        from vllm.config import LoadConfig

        if spec.draft_load_config is None:
            spec.draft_load_config = LoadConfig(load_format="auto")
        target.config_format = "auto"
        try:
            return configure(cls, spec)
        finally:
            target.config_format = "gguf"

    wrapped._sm70_own_config_format = True
    return wrapped


def register() -> None:
    """Wrap the "dflash" speculator config's ``configure`` with
    ``own_config_format``. Idempotent."""
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

    configure = DFlashSpeculatorConfig.configure.__func__
    if not getattr(configure, "_sm70_own_config_format", False):
        DFlashSpeculatorConfig.configure = classmethod(own_config_format(configure))


def with_dflash(hook: type) -> type:
    """`hook` (a vLLM model config hook), also passing method "dflash"
    unless VLLM_SM70_QWEN4_DFLASH=0.

    Upstream's hook refuses every speculative method but MTP and n-gram in
    its last statement, after its config updates are done, so that refusal
    is dropped for "dflash".
    """

    class Qwen4Sm70ConfigHook(hook):
        @staticmethod
        def verify_and_update_config(vllm_config) -> None:
            from vllm_sm70 import envs

            spec = vllm_config.speculative_config
            try:
                hook.verify_and_update_config(vllm_config)
            except NotImplementedError as e:
                if spec is None or spec.method != "dflash":
                    raise
                if not envs.VLLM_SM70_QWEN4_DFLASH:
                    raise NotImplementedError(
                        "Qwen4 on SM70: VLLM_SM70_QWEN4_DFLASH=0 refuses "
                        "speculative method dflash"
                    ) from e

    return Qwen4Sm70ConfigHook


def attention_sublayer(layer: nn.Module) -> nn.Module:
    """The module a decoder layer feeds its mixed stream (GDN or QSA)."""
    kind = getattr(layer, "layer_type", None)
    name = "linear_attn" if kind == "linear_attention" else "self_attn"
    module = getattr(layer, name, None)
    if not isinstance(module, nn.Module):
        raise TypeError(f"Qwen4 layer of type {kind!r} has no {name}")
    return module


class AuxTaps:
    """Clones the attention input of chosen layers during a forward."""

    def __init__(self) -> None:
        self.layer_ids: tuple[int, ...] = ()
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._captured: list[torch.Tensor] | None = None

    def set_layers(self, layers: Iterable[nn.Module], layer_ids: Iterable[int]) -> None:
        """Hook layers[i] for each i in `layer_ids` (sorted, deduplicated),
        replacing any earlier hooks."""
        layers = list(layers)
        ids = tuple(sorted({int(i) for i in layer_ids}))
        bad = [i for i in ids if not 0 <= i < len(layers)]
        if bad:
            raise ValueError(f"aux layer ids {bad} outside 0..{len(layers) - 1}")
        for handle in self._handles:
            handle.remove()
        self._handles = [
            attention_sublayer(layers[i]).register_forward_pre_hook(
                self._capture, with_kwargs=True
            )
            for i in ids
        ]
        self.layer_ids = ids

    def _capture(self, module, args, kwargs) -> None:
        if self._captured is None:
            return
        hidden = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        self._captured.append(hidden.clone())

    def run(self, forward, *args, **kwargs):
        """`forward(*args, **kwargs)`, and the taps it passed, in layer order."""
        self._captured = captured = []
        try:
            out = forward(*args, **kwargs)
        finally:
            self._captured = None
        if len(captured) != len(self.layer_ids):
            raise RuntimeError(
                f"Qwen4 aux taps: {len(captured)} captured, "
                f"{len(self.layer_ids)} expected (layers {self.layer_ids})"
            )
        return out, captured
