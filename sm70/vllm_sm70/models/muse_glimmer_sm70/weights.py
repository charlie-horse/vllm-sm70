# SPDX-License-Identifier: Apache-2.0
"""Dense FP16 weights for modules upstream builds unquantized.

Meta's ModelOpt package of Muse Glimmer 1.5 quantizes the token embedding
(W4A16 NVFP4) and the vision tower (NVFP4 and MXFP8). Upstream v0.35.0
builds both as plain FP16 modules, so ``dequantize_dense_modules``
turns each quantized tensor group under ``DENSE_PREFIXES`` back into one
dense ``.weight`` while the checkpoint streams in:

* NVFP4: ``weight`` (two E2M1 codes per byte, low nibble first),
  ``weight_scale`` (E4M3, one per 16 inputs), ``weight_scale_2`` (FP32).
* MXFP8: ``weight`` (E4M3), ``weight_scale_inv`` (E8M0 exponent byte, one
  per 32 inputs; the value is ``2 ** (byte - 127)``).

``input_scale`` tensors there are dropped. A group still open at the end
of the stream raises.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch

__all__ = [
    "DENSE_PREFIXES",
    "dequantize_dense_modules",
    "dequantize_mxfp8",
    "dequantize_nvfp4",
]

DENSE_PREFIXES = ("model.language_model.embed_tokens.", "model.vision_tower.")
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
ROWS_PER_CHUNK = 4096
FP16_MAX = torch.finfo(torch.float16).max
_PARTS = ("weight", "weight_scale", "weight_scale_2", "weight_scale_inv", "input_scale")
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _byte_table() -> torch.Tensor:
    """[256, 2] FP32: the (low, high) E2M1 values of each byte."""
    codes = torch.arange(256)
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=1)
    signs = torch.where(nibbles >= 8, -1.0, 1.0)
    return _E2M1[nibbles & 0x7] * signs


_BYTES = _byte_table()


def _checked(out: torch.Tensor, dense: torch.Tensor, dtype: torch.dtype) -> None:
    if dtype == torch.float16 and float(dense.abs().max()) > FP16_MAX:
        raise ValueError("dequantized weight does not fit in FP16")
    out.copy_(dense)


def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scale: torch.Tensor,
    global_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """[N, K/2] u8, [N, K/16] E4M3, FP32 scalar -> [N, K] ``dtype``."""
    rows, half = packed.shape
    k = 2 * half
    if tuple(block_scale.shape) != (rows, k // NVFP4_BLOCK):
        raise ValueError(f"NVFP4 scale shape {tuple(block_scale.shape)} for {rows}x{k}")
    table = _BYTES.to(packed.device)
    glob = global_scale.to(packed.device, torch.float32).reshape(-1)
    if glob.numel() != 1:
        raise ValueError("NVFP4 weight_scale_2 must be one value")
    out = torch.empty(rows, k, dtype=dtype, device=packed.device)
    for a in range(0, rows, ROWS_PER_CHUNK):
        b = min(a + ROWS_PER_CHUNK, rows)
        values = table[packed[a:b].long()].reshape(b - a, k // NVFP4_BLOCK, NVFP4_BLOCK)
        scale = block_scale[a:b].view(torch.float8_e4m3fn).float() * glob
        _checked(out[a:b], (values * scale[..., None]).reshape(b - a, k), dtype)
    return out


def dequantize_mxfp8(
    weight: torch.Tensor, scale_exponent: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """[N, K] E4M3, [N, K/32] E8M0 bytes -> [N, K] ``dtype``."""
    rows, k = weight.shape
    if tuple(scale_exponent.shape) != (rows, k // MXFP8_BLOCK):
        raise ValueError(f"MXFP8 scale shape {tuple(scale_exponent.shape)} for {rows}x{k}")
    out = torch.empty(rows, k, dtype=dtype, device=weight.device)
    for a in range(0, rows, ROWS_PER_CHUNK):
        b = min(a + ROWS_PER_CHUNK, rows)
        values = weight[a:b].float().reshape(b - a, k // MXFP8_BLOCK, MXFP8_BLOCK)
        scale = torch.exp2(scale_exponent[a:b].view(torch.uint8).float() - 127.0)
        _checked(out[a:b], (values * scale[..., None]).reshape(b - a, k), dtype)
    return out


def _dense(parts: dict[str, torch.Tensor], dtype: torch.dtype) -> torch.Tensor | None:
    weight = parts.get("weight")
    if weight is None:
        return None
    if weight.dtype == torch.uint8:
        if "weight_scale" in parts and "weight_scale_2" in parts:
            return dequantize_nvfp4(
                weight, parts["weight_scale"], parts["weight_scale_2"], dtype
            )
        return None
    if "weight_scale_inv" in parts:
        return dequantize_mxfp8(weight, parts["weight_scale_inv"], dtype)
    return None


def _quantized_part(name: str, tensor: torch.Tensor) -> tuple[str, str] | None:
    module, _, part = name.rpartition(".")
    if part not in _PARTS:
        return None
    if part == "weight" and tensor.dtype not in (torch.uint8, torch.float8_e4m3fn):
        return None
    return module, part


def dequantize_dense_modules(
    weights: Iterable[tuple[str, torch.Tensor]],
    dtype: torch.dtype,
    prefixes: tuple[str, ...] = DENSE_PREFIXES,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Pass ``weights`` through, with quantized groups under ``prefixes``
    replaced by one dense ``<module>.weight`` (module docstring)."""
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in weights:
        found = _quantized_part(name, tensor) if name.startswith(prefixes) else None
        if found is None:
            yield name, tensor
            continue
        module, part = found
        if part == "input_scale":
            continue
        parts = pending.setdefault(module, {})
        parts[part] = tensor
        dense = _dense(parts, dtype)
        if dense is not None:
            del pending[module]
            yield f"{module}.weight", dense
    if pending:
        groups = {module: sorted(parts) for module, parts in pending.items()}
        raise ValueError(f"incomplete quantized weights: {groups}")
