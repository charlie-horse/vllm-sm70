# SPDX-License-Identifier: Apache-2.0
"""FP16 range of Muse Glimmer on SM70 (Volta has no BF16).

* Residual stream. Every sublayer adds a post-norm output, and an RMS norm
  output has at most sqrt(hidden) * max|1 + w| in any element. The token
  and image embeddings pass a weightless norm (at most sqrt(hidden)). So
  sqrt(hidden) * (1 + sum of max|1 + w| over the post norms) bounds every
  residual value; ``check_residual_bound`` refuses a checkpoint whose bound
  exceeds the FP16 range.
* Sublayer insides. ``INTERIOR_SHIFTS`` divides an MLP up projection or an
  attention o projection of one layer by a power of two at load. The post
  norm after it removes the scale, so only the exponents move.
  NVFP4 tensors move the FP32 global scale (``weight_scale_2``; the SM70
  linear keeps each fused part's own global), FP16/BF16 tensors the weight.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping

import regex as re
import torch

FP16_MAX = torch.finfo(torch.float16).max

# (layer index, "mlp.up_proj" | "self_attn.o_proj") -> divide by 2**shift.
INTERIOR_SHIFTS: dict[tuple[int, str], int] = {}
SHIFT_SITES = ("mlp.up_proj", "self_attn.o_proj")
_SITE = re.compile(r"(?:^|\.)layers\.(\d+)\.(mlp\.up_proj|self_attn\.o_proj)\.")


def shift_interior(
    weights: Iterable[tuple[str, torch.Tensor]],
    shifts: Mapping[tuple[int, str], int],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Divide the listed sites by ``2**shift`` (module docstring)."""
    for site in shifts:
        if site[1] not in SHIFT_SITES:
            raise ValueError(f"unknown FP16 shift site {site!r}")
    for name, tensor in weights:
        match = _SITE.search(name)
        shift = shifts.get((int(match[1]), match[2]), 0) if match else 0
        if shift and (
            name.endswith(".weight_scale_2")
            or (name.endswith(".weight") and tensor.is_floating_point())
        ):
            tensor = (tensor.float() / 2.0**shift).to(tensor.dtype)
        yield name, tensor


def residual_bound(post_norm_weights: Iterable[torch.Tensor], hidden_size: int) -> float:
    """Largest |value| the residual stream can reach (module docstring).
    The weights are Gemma-style: the norm multiplies by (1 + w)."""
    total = 1.0
    for w in post_norm_weights:
        total += float((1.0 + w.detach().float()).abs().max())
    return math.sqrt(hidden_size) * total


def check_residual_bound(layers: Iterable[torch.nn.Module], hidden_size: int) -> float:
    """``residual_bound`` of the decoder layers' post norms; raises when it
    exceeds the FP16 range."""
    weights = []
    for layer in layers:
        weights += [
            layer.post_attention_layernorm.weight,
            layer.post_feedforward_layernorm.weight,
        ]
    bound = residual_bound(weights, hidden_size)
    if bound > FP16_MAX:
        raise ValueError(
            f"Muse Glimmer residual stream can reach {bound:.0f}, above the "
            f"FP16 maximum {FP16_MAX:.0f}"
        )
    return bound
