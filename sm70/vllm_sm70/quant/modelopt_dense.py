# SPDX-License-Identifier: Apache-2.0
"""Decode ModelOpt NVFP4 and MXFP8 weights to dense floats (pure torch).

NVFP4 (``NVFP4``, ``W4A16_NVFP4``): ``weight`` [N, K/2] u8, two E2M1 codes
per byte (low nibble = even k); ``weight_scale`` [N, K/16] E4M3; FP32
``weight_scale_2``. Value = e2m1 * block * weight_scale_2.
MXFP8: ``weight`` [N, K] E4M3; ``weight_scale_inv`` (or ``weight_scale``)
[N, K/32] u8 E8M0 exponent. Value = e4m3 * 2 ** (exponent - 127).
``dense_weights_transform`` rewrites a checkpoint weight stream so the listed
layers arrive as one dense ``<layer>.weight``: for modules that a model
builds without a quant config, such as Muse Glimmer's vision tower.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping

import torch

NVFP4_ALGOS = frozenset({"NVFP4", "W4A16_NVFP4"})
MXFP8_ALGO = "MXFP8"
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
# Tensors of one layer, by algo. input_scale is optional and dropped.
_NVFP4_PARTS = ("weight", "weight_scale", "weight_scale_2")
_MXFP8_PARTS = ("weight", "weight_scale_inv")
_DROPPED = ("input_scale",)

WeightStream = Iterable[tuple[str, torch.Tensor]]


def e2m1_table(device: torch.device | str | None = None) -> torch.Tensor:
    """[16] FP32 value of each E2M1 code (bit 3 = sign)."""
    pos = torch.tensor(_E2M1, dtype=torch.float32, device=device)
    return torch.cat((pos, -pos))


def dequant_nvfp4(
    packed: torch.Tensor, block: torch.Tensor, global_scale: torch.Tensor | float
) -> torch.Tensor:
    """[N, K/2] u8 codes, [N, K/16] E4M3, scalar global -> [N, K] FP32."""
    if packed.dtype != torch.uint8 or block.dtype != torch.float8_e4m3fn:
        raise TypeError(f"NVFP4 needs u8 codes and e4m3 scales, got {packed.dtype}, {block.dtype}")
    n, half_k = packed.shape
    if block.shape != (n, 2 * half_k // NVFP4_BLOCK):
        raise ValueError(f"NVFP4 scale shape {tuple(block.shape)} for codes {tuple(packed.shape)}")
    codes = torch.stack((packed & 0x0F, packed >> 4), dim=-1).reshape(n, 2 * half_k)
    values = e2m1_table(packed.device)[codes.long()]
    scale = block.float() * torch.as_tensor(global_scale, dtype=torch.float32).reshape(())
    return values * scale.repeat_interleave(NVFP4_BLOCK, dim=1)


def dequant_mxfp8(weight: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    """[N, K] E4M3, [N, K/32] u8 E8M0 -> [N, K] FP32."""
    if weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"MXFP8 needs e4m3 values, got {weight.dtype}")
    exponent = exponent.view(torch.uint8)
    n, k = weight.shape
    if exponent.shape != (n, k // MXFP8_BLOCK):
        raise ValueError(f"MXFP8 scale shape {tuple(exponent.shape)} for weight {(n, k)}")
    scale = torch.exp2(exponent.float() - 127.0)
    return weight.float() * scale.repeat_interleave(MXFP8_BLOCK, dim=1)


def _parts(algo: str) -> tuple[str, ...]:
    if algo in NVFP4_ALGOS:
        return _NVFP4_PARTS
    if algo == MXFP8_ALGO:
        return _MXFP8_PARTS
    raise NotImplementedError(f"no dense decoder for ModelOpt {algo!r}")


def _decode(algo: str, t: Mapping[str, torch.Tensor]) -> torch.Tensor:
    if algo in NVFP4_ALGOS:
        return dequant_nvfp4(t["weight"], t["weight_scale"], t["weight_scale_2"])
    return dequant_mxfp8(t["weight"], t["weight_scale_inv"])


def dense_weights_transform(
    layers: Mapping[str, str],
) -> Callable[[WeightStream], Iterator[tuple[str, torch.Tensor]]]:
    """Stream transform: checkpoint layer prefix -> upper-case algo.

    Each listed layer's quantized tensors are held until all have arrived,
    then replaced by one FP32 ``<prefix>.weight``. ``weight_scale`` is
    accepted as the MXFP8 exponent name too. Biases and other tensors pass
    through. Raises at the end of the stream if a layer is incomplete.
    """
    layers = {p: a.upper() for p, a in layers.items()}
    for algo in layers.values():
        _parts(algo)

    def transform(weights: WeightStream) -> Iterator[tuple[str, torch.Tensor]]:
        pending: dict[str, dict[str, torch.Tensor]] = {}
        for name, tensor in weights:
            prefix, _, leaf = name.rpartition(".")
            algo = layers.get(prefix)
            if algo is None:
                yield name, tensor
                continue
            if leaf in _DROPPED:
                continue
            if algo == MXFP8_ALGO and leaf == "weight_scale":
                leaf = "weight_scale_inv"
            if leaf not in _parts(algo):
                yield name, tensor
                continue
            got = pending.setdefault(prefix, {})
            got[leaf] = tensor
            if len(got) == len(_parts(algo)):
                del pending[prefix]
                yield f"{prefix}.weight", _decode(algo, got)
        if pending:
            missing = {p: sorted(set(_parts(layers[p])) - set(t)) for p, t in pending.items()}
            raise ValueError(f"ModelOpt dense decode: incomplete layers {missing}")

    return transform
