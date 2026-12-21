# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer 1.5 for SM70: upstream's ``MuseGlimmerForCausalLM``
(UP models/muse_glimmer.py) with these changes:

* FP16 only (``--dtype half``); pipeline parallel is refused, because the
  residual check (fp16.py) needs every layer on one rank.
* Load: the quantized token embedding and vision tower of Meta's ModelOpt
  package become dense FP16 (weights.py); BF16/FP32 tensors that overflow
  FP16 are refused (Flint's ``check_fp16_range``), ``INTERIOR_SHIFTS``
  apply, and the residual-stream bound is checked.
* With ``vision_config.use_ij_pos_encoding`` the vision position table is
  read at (row, column), not (column, row).
* Video needs ``video_compression_ratio`` 1; other values raise.
* The RoPE cache covers ``max_model_len`` (rounded up to a power of two)
  instead of the config's 1M positions.
* Logits are scaled and soft-capped in FP32.
* A config whose non-zero ``layer_rope_theta`` differs from
  ``rope_parameters.rope_theta`` is refused: upstream uses one theta.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.models import muse_glimmer as up

from vllm_sm70.models.flint_sm70.fp16_rescale import check_fp16_range

from .fp16 import INTERIOR_SHIFTS, check_residual_bound, shift_interior
from .weights import dequantize_dense_modules

logger = init_logger("vllm.sm70.muse_glimmer")

__all__ = ["MuseGlimmerSm70ForConditionalGeneration", "check_text_config"]


def check_text_config(text_config) -> None:
    theta = float(text_config.rope_parameters["rope_theta"])
    other = {float(t) for t in text_config.layer_rope_theta if t} - {theta}
    if other:
        raise ValueError(
            f"Muse Glimmer on SM70: layer_rope_theta values {sorted(other)} "
            f"differ from rope_parameters.rope_theta {theta}"
        )


def rope_positions(max_model_len: int) -> int:
    return 1 << max(int(max_model_len) - 1, 1).bit_length()


@contextlib.contextmanager
def _rope_up_to(max_position: int) -> Iterator[None]:
    """Upstream's ``get_rope`` with ``max_position`` capped, while a model
    is built."""
    get_rope = up.get_rope

    def capped(*args, **kwargs):
        kwargs["max_position"] = min(kwargs["max_position"], max_position)
        return get_rope(*args, **kwargs)

    up.get_rope = capped
    try:
        yield
    finally:
        up.get_rope = get_rope


def soft_cap_logits(logits: torch.Tensor, multiplier: float, cap: float | None):
    logits = logits.float() * multiplier
    if cap is not None:
        logits = cap * torch.tanh(logits / cap)
    return logits


def use_ij_positions(encoder: up.MuseGlimmerVisionEncoder) -> None:
    """Read the position table at (row, column): upstream's layout swaps
    its two arguments, so pass them swapped."""
    layout = encoder._get_pos_emb_layout

    def ij_layout(grid_height: int, grid_width: int):
        return layout(grid_width, grid_height)

    encoder._get_pos_emb_layout = ij_layout


class MuseGlimmerSm70ForConditionalGeneration(up.MuseGlimmerForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        model_config = vllm_config.model_config
        if model_config.dtype == torch.bfloat16:
            raise ValueError("Muse Glimmer on SM70 runs in float16 (--dtype half)")
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            raise NotImplementedError("Muse Glimmer on SM70 has no pipeline parallel")
        check_text_config(up._text_config(model_config.hf_config))
        with _rope_up_to(rope_positions(model_config.max_model_len)):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        vision = getattr(self.config, "vision_config", None)
        if self.vision_encoder is not None and getattr(
            vision, "use_ij_pos_encoding", False
        ):
            use_ij_positions(self.vision_encoder)
        self.video_compression_ratio = int(
            getattr(vision, "video_compression_ratio", None) or 1
        )

    def embed_multimodal(self, **kwargs: object):
        if "pixel_values_videos" in kwargs and self.video_compression_ratio != 1:
            raise NotImplementedError(
                "Muse Glimmer on SM70: video_compression_ratio "
                f"{self.video_compression_ratio} is not supported; serve with "
                '--limit-mm-per-prompt \'{"video": 0}\''
            )
        return super().embed_multimodal(**kwargs)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return soft_cap_logits(
            logits, self.output_multiplier, self.final_logit_softcapping
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        dtype = self.model.embed_tokens.weight.dtype
        weights = dequantize_dense_modules(weights, dtype)
        weights = check_fp16_range(shift_interior(weights, INTERIOR_SHIFTS))
        loaded = super().load_weights(weights)
        bound = check_residual_bound(self.model.layers, self.text_config.hidden_size)
        logger.info_once("Muse Glimmer residual stream bound: %.0f", bound)
        return loaded
