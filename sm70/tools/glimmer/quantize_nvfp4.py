# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize a BF16 Muse Glimmer checkpoint to ModelOpt NVFP4 (W4A16).

    PYTHONPATH=sm70/tools python -m glimmer.quantize_nvfp4 SRC OUT

``SRC`` is a local Hugging Face checkpoint directory (``config.json``,
``model.safetensors.index.json`` and its shards). ``OUT`` gets the layout
that vLLM's ``modelopt_fp4`` loader reads: ``weight`` (uint8, two E2M1
codes per byte, low nibble = even column), ``weight_scale`` (E4M3, one per
16 columns) and a scalar FP32 ``weight_scale_2``. Only the text decoder's
attention and MLP linears are quantized; everything else is copied as is.
Values round to the nearest E2M1 (ties to even); each 16-value block keeps
the candidate block scale with the lowest squared error.
Fused groups ([q, k, v, gate] and [gate, up] of one layer) share one
``weight_scale_2``. It runs on the CPU and reads one tensor at a time.
"""

import argparse
import json
import os
import re
import shutil
import sys
import time
from collections.abc import Iterable, Sequence
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0
E4M3_MIN = 2.0**-9
# 2688 = 6 * 448: weight_scale_2 = amax / 2688, as ModelOpt writes it.
GLOBAL_DIVISOR = E2M1_MAX * E4M3_MAX
DEFAULT_MULTIPLIERS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)
DEFAULT_MAX_SHARD_SIZE = 5 * 10**9
CHUNK_ROWS = 512

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

INDEX_FILE = "model.safetensors.index.json"
CONFIG_FILE = "config.json"
REPORT_FILE = "conversion_report.json"

_LAYER = r"model\.language_model\.layers\.(\d+)"
QUANTIZED_RE = re.compile(
    rf"{_LAYER}\.(self_attn\.(?:q|k|v|gate|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight"
)
# Fused group of a quantized module: its layer and the group's member names.
_GROUPS = {
    "self_attn.q_proj": "qkvg",
    "self_attn.k_proj": "qkvg",
    "self_attn.v_proj": "qkvg",
    "self_attn.gate_proj": "qkvg",
    "mlp.gate_proj": "gate_up",
    "mlp.up_proj": "gate_up",
}
# Modules kept in BF16, as HF names; vLLM maps them to its own names.
EXCLUDE_MODULES = (
    "lm_head",
    "model.language_model.embed_tokens",
    "model.vision_tower*",
    "model.vision_adapter*",
    "model.vision_projection",
)


def is_quantized(name: str) -> bool:
    return QUANTIZED_RE.fullmatch(name) is not None


def scale_group(name: str) -> str:
    """Module base name, or ``layer.<n>.<group>`` for a fused group member."""
    m = QUANTIZED_RE.fullmatch(name)
    if m is None:
        raise ValueError(f"{name} is not a quantized weight")
    layer, module = m.groups()
    group = _GROUPS.get(module)
    if group is None:
        return name.removesuffix(".weight")
    return f"layer.{layer}.{group}"


def quantization_config() -> dict[str, Any]:
    """``quantization_config`` for ``config.json`` (nested ModelOpt form)."""
    return {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "W4A16_NVFP4",
            "group_size": GROUP_SIZE,
            "kv_cache_quant_algo": None,
            "exclude_modules": list(EXCLUDE_MODULES),
        },
    }


def global_scale(amax: float) -> float:
    """``weight_scale_2`` for a tensor (or fused group) with max |w| ``amax``."""
    return amax / GLOBAL_DIVISOR if amax > 0 else 1.0


def e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """|x| (FP32) -> E2M1 magnitude index 0..7, nearest, ties to even."""
    bounds = torch.tensor(_E2M1_BOUNDS, dtype=x.dtype, device=x.device)
    low = torch.bucketize(x, bounds, right=False)
    high = torch.bucketize(x, bounds, right=True)
    return torch.where(low % 2 == 0, low, high)


def e2m1_snap(x: torch.Tensor) -> torch.Tensor:
    """|x| (FP32) -> nearest E2M1 magnitude as a float, ties to even. The grid
    step is 0.5 below 2, 1 below 4 and 2 above; torch.round ties to even."""
    step = torch.where(x < 2.0, 0.5, torch.where(x < 4.0, 1.0, 2.0))
    return (x / step).round().mul_(step).clamp_(max=E2M1_MAX)


def quantize_blocks(
    w: torch.Tensor,
    gscale: float,
    multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[R, K] weights -> (codes [R, K] uint8, E4M3 scales [R, K/16], squared
    error [R, K/16]). Each block keeps the candidate scale
    ``amax / 6 * m`` (m in ``multipliers``, rounded to E4M3) with the lowest
    squared error of ``w - e2m1 * scale * gscale``."""
    rows, cols = w.shape
    blocks = w.float().reshape(rows, cols // GROUP_SIZE, GROUP_SIZE)
    mag = blocks.abs()
    amax = mag.amax(dim=-1, keepdim=True)
    best_err = best_val = best_scale = None
    for m in multipliers:
        want = (amax / E2M1_MAX * m / gscale).clamp(E4M3_MIN, E4M3_MAX)
        scale = want.to(torch.float8_e4m3fn).float()
        eff = scale * gscale
        val = e2m1_snap(mag / eff)
        err = (mag - val * eff).square_().sum(dim=-1)
        if best_err is None:
            best_err, best_val, best_scale = err, val, scale
            continue
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_val = torch.where(better.unsqueeze(-1), val, best_val)
        best_scale = torch.where(better.unsqueeze(-1), scale, best_scale)
    idx = e2m1_round(best_val)
    sign = ((blocks < 0) & (idx > 0)).to(torch.uint8) << 3
    codes = (idx.to(torch.uint8) | sign).reshape(rows, cols)
    return codes, best_scale.reshape(rows, -1).to(torch.float8_e4m3fn), best_err


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    """[R, K] 4-bit codes -> [R, K/2] uint8, low nibble = even column."""
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def unpack_codes(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of ``pack_codes``."""
    return torch.stack([packed & 0x0F, packed >> 4], dim=-1).flatten(-2)


def dequantize(
    packed: torch.Tensor, weight_scale: torch.Tensor, gscale: float
) -> torch.Tensor:
    """ModelOpt NVFP4 [R, K/2] -> FP32 [R, K]."""
    signed = torch.tensor(E2M1_LEVELS + tuple(-v for v in E2M1_LEVELS))
    values = signed[unpack_codes(packed).long()]
    rows = values.shape[0]
    values = values.reshape(rows, -1, GROUP_SIZE) * weight_scale.float().unsqueeze(-1)
    return values.reshape(rows, -1) * gscale


def quantize_weight(
    w: torch.Tensor,
    gscale: float,
    multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
    chunk_rows: int = CHUNK_ROWS,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """[N, K] weight -> (packed [N, K/2] uint8, E4M3 scales [N, K/16], stats).
    Works on ``chunk_rows`` rows at a time to bound memory."""
    rows, cols = w.shape
    if cols % GROUP_SIZE:
        raise ValueError(f"input size {cols} is not a multiple of {GROUP_SIZE}")
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8)
    scales = torch.empty((rows, cols // GROUP_SIZE), dtype=torch.float8_e4m3fn)
    err_sum = 0.0
    ref_sum = 0.0
    for start in range(0, rows, chunk_rows):
        chunk = w[start : start + chunk_rows]
        codes, scale, err = quantize_blocks(chunk, gscale, multipliers)
        packed[start : start + chunk_rows] = pack_codes(codes)
        scales[start : start + chunk_rows] = scale
        err_sum += float(err.double().sum())
        ref_sum += float((chunk.double() ** 2).sum())
    folded = scales.float() * gscale
    nonzero = scales.float() != 0
    stats = {
        "rel_rmse": (err_sum / ref_sum) ** 0.5 if ref_sum > 0 else 0.0,
        "weight_scale_2": gscale,
        "fp16_subnormal_folded_scales": int(
            (nonzero & (folded < torch.finfo(torch.float16).tiny)).sum()
        ),
    }
    return packed, scales, stats


class _ShardWriter:
    """Collects output tensors and writes numbered shards of bounded size."""

    def __init__(self, out_dir: str, max_shard_size: int) -> None:
        self.out_dir = out_dir
        self.max_shard_size = max_shard_size
        self.pending: dict[str, torch.Tensor] = {}
        self.size = 0
        self.files: list[tuple[str, list[str]]] = []
        self.total_size = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        nbytes = tensor.numel() * tensor.element_size()
        if self.pending and self.size + nbytes > self.max_shard_size:
            self.flush()
        self.pending[name] = tensor.contiguous()
        self.size += nbytes
        self.total_size += nbytes

    def flush(self) -> None:
        if not self.pending:
            return
        tmp = f"shard-{len(self.files):05d}.partial"
        save_file(
            self.pending, os.path.join(self.out_dir, tmp), metadata={"format": "pt"}
        )
        self.files.append((tmp, list(self.pending)))
        self.pending, self.size = {}, 0

    def finish(self) -> dict[str, str]:
        """Rename shards to ``model-i-of-n.safetensors``; returns the weight map."""
        self.flush()
        weight_map: dict[str, str] = {}
        n = len(self.files)
        for i, (tmp, names) in enumerate(self.files):
            final = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
            os.replace(
                os.path.join(self.out_dir, tmp), os.path.join(self.out_dir, final)
            )
            weight_map.update(dict.fromkeys(names, final))
        return weight_map


def _ordered_names(weight_map: dict[str, str]) -> list[tuple[str, str]]:
    """(file, name) pairs grouped by input shard, in shard order."""
    return sorted(((f, n) for n, f in weight_map.items()), key=lambda p: (p[0], p[1]))


def group_scales(src: str, names: Iterable[tuple[str, str]]) -> dict[str, float]:
    """Fused-group (or module) key -> ``weight_scale_2`` from the group's amax."""
    amax: dict[str, float] = {}
    by_file: dict[str, list[str]] = {}
    for file, name in names:
        if is_quantized(name):
            by_file.setdefault(file, []).append(name)
    for file, file_names in sorted(by_file.items()):
        with safe_open(os.path.join(src, file), framework="pt") as f:
            for name in file_names:
                value = float(f.get_tensor(name).abs().max().float())
                key = scale_group(name)
                amax[key] = max(amax.get(key, 0.0), value)
    return {key: global_scale(value) for key, value in amax.items()}


def _copy_extra_files(src: str, out_dir: str) -> list[str]:
    copied = []
    for name in sorted(os.listdir(src)):
        path = os.path.join(src, name)
        if (
            not os.path.isfile(path)
            or name.endswith(".safetensors")
            or name in (INDEX_FILE, CONFIG_FILE, REPORT_FILE)
        ):
            continue
        shutil.copyfile(path, os.path.join(out_dir, name))
        copied.append(name)
    return copied


def convert(
    src: str,
    out_dir: str,
    *,
    multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
    max_shard_size: int = DEFAULT_MAX_SHARD_SIZE,
    overwrite: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Quantize the checkpoint in ``src`` into ``out_dir``; returns the report."""
    start = time.monotonic()
    with open(os.path.join(src, INDEX_FILE)) as f:
        weight_map = json.load(f)["weight_map"]
    with open(os.path.join(src, CONFIG_FILE)) as f:
        config = json.load(f)
    if "quantization_config" in config:
        raise ValueError(f"{src} is already quantized")

    os.makedirs(out_dir, exist_ok=True)
    stale = [
        n
        for n in os.listdir(out_dir)
        if n.endswith((".safetensors", ".partial")) or n == INDEX_FILE
    ]
    if stale and not overwrite:
        raise FileExistsError(f"{out_dir} already holds {stale[0]}; pass --overwrite")
    for name in stale:
        os.remove(os.path.join(out_dir, name))

    names = _ordered_names(weight_map)
    scales = group_scales(src, names)
    if verbose:
        print(f"global scales of {len(scales)} groups", file=sys.stderr)

    writer = _ShardWriter(out_dir, max_shard_size)
    modules: dict[str, dict[str, float]] = {}
    passthrough: dict[str, dict[str, Any]] = {}
    current_file, handle = None, None
    for file, name in names:
        if file != current_file:
            if handle is not None:
                handle.__exit__(None, None, None)
            handle = safe_open(os.path.join(src, file), framework="pt").__enter__()
            current_file = file
            if verbose:
                print(f"{file} ({time.monotonic() - start:.0f}s)", file=sys.stderr)
        tensor = handle.get_tensor(name)
        if not is_quantized(name):
            amax = float(tensor.abs().max().float()) if tensor.numel() else 0.0
            passthrough[name] = {
                "dtype": str(tensor.dtype).removeprefix("torch."),
                "max_abs": amax,
                "fits_fp16": amax <= torch.finfo(torch.float16).max,
            }
            writer.add(name, tensor)
            continue
        base = name.removesuffix(".weight")
        gscale = scales[scale_group(name)]
        packed, block_scales, stats = quantize_weight(tensor, gscale, multipliers)
        del tensor
        writer.add(base + ".weight", packed)
        writer.add(base + ".weight_scale", block_scales)
        writer.add(base + ".weight_scale_2", torch.tensor(gscale, dtype=torch.float32))
        modules[base] = stats
    if handle is not None:
        handle.__exit__(None, None, None)
    out_map = writer.finish()

    with open(os.path.join(out_dir, INDEX_FILE), "w") as f:
        json.dump(
            {"metadata": {"total_size": writer.total_size}, "weight_map": out_map},
            f,
            indent=2,
        )
    config["quantization_config"] = quantization_config()
    with open(os.path.join(out_dir, CONFIG_FILE), "w") as f:
        json.dump(config, f, indent=2)
    copied = _copy_extra_files(src, out_dir)

    errors = [s["rel_rmse"] for s in modules.values()]
    report = {
        "quantized_modules": len(modules),
        "passthrough_tensors": len(passthrough),
        "multipliers": list(multipliers),
        "rel_rmse_mean": sum(errors) / len(errors) if errors else 0.0,
        "rel_rmse_max": max(errors, default=0.0),
        "passthrough_not_fp16": [
            n for n, s in passthrough.items() if not s["fits_fp16"]
        ],
        "copied_files": copied,
        "seconds": round(time.monotonic() - start, 1),
        "modules": modules,
        "passthrough": passthrough,
    }
    with open(os.path.join(out_dir, REPORT_FILE), "w") as f:
        json.dump(report, f, indent=2)
    if verbose:
        print(
            f"{len(modules)} modules quantized, rel RMSE mean "
            f"{report['rel_rmse_mean']:.4f} max {report['rel_rmse_max']:.4f}; "
            f"{len(passthrough)} tensors copied; {report['seconds']}s",
            file=sys.stderr,
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="BF16 checkpoint directory")
    parser.add_argument("out", help="output directory")
    parser.add_argument(
        "--multipliers",
        default=",".join(str(m) for m in DEFAULT_MULTIPLIERS),
        help="block-scale candidates, as fractions of amax / 6",
    )
    parser.add_argument("--max-shard-size", type=int, default=DEFAULT_MAX_SHARD_SIZE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    multipliers = tuple(float(m) for m in args.multipliers.split(","))
    convert(
        args.src,
        args.out,
        multipliers=multipliers,
        max_shard_size=args.max_shard_size,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
