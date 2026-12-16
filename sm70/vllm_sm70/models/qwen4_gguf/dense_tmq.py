# SPDX-License-Identifier: Apache-2.0
"""TMQ decode for Qwen4's dense GGUF linear layers (vllm-gguf-plugin).

After a linear layer's weights load, `convert` repacks its GGUF rows into
"planes" (quant/gguf_planes.py): the same bytes in the order the
tensor-core dense op of ops/gguf_tmq.py reads. A merged layer (such as
q/k/v) becomes one segment per run of shards with the same GGUF type. A
batch of at most MAX_ROWS rows runs that op, MAX_TOKENS rows per call. A
longer batch rebuilds the raw GGUF bytes in a scratch tensor and runs the
plugin's own linear path on them. Only layers whose every shard is a type
in PLANE_TYPES with 32-row multiples, and only when the op is built.
Embeddings and the LM head keep the plugin path.
Kill switch VLLM_SM70_QWEN4_GGUF_TMQ_DENSE=0.
"""

from __future__ import annotations

import dataclasses
import functools

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.sm70.qwen4_gguf")

__all__ = ["MAX_ROWS", "DenseTmq", "Segment", "convert", "patch", "tmq_linear"]

MAX_ROWS = 32


@dataclasses.dataclass(frozen=True)
class Segment:
    """Rows [row, row + n) of the layer's output, GGUF type gtype, input
    size k; planes at bytes [off, off + nbytes) of the layer's buffer; raw
    rows `size` bytes wide."""

    gtype: int
    row: int
    n: int
    k: int
    size: int
    off: int
    nbytes: int


@dataclasses.dataclass(frozen=True)
class DenseTmq:
    """A converted layer: its segments, output size n and the raw qweight
    shape [n, width] the plugin path reads."""

    segments: tuple[Segment, ...]
    n: int
    width: int


def _shard_runs(layer) -> list[tuple[int, int, int, int]] | None:
    """(gtype, first row, end row, row bytes) of each shard in output order,
    as the plugin's apply reads them."""
    qweight, wtype = layer.qweight, layer.qweight_type
    rows, width = qweight.shape
    shard_ids = list(getattr(qweight, "shard_id", None) or [])
    if not shard_ids:
        return [(int(wtype.weight_type), 0, rows, width)]
    if "q" in shard_ids:
        shard_ids = ["q", "k", "v"]
    fallback = wtype.weight_type
    shard_types = getattr(wtype, "shard_weight_type", {})
    types = [int(shard_types.get(idx, fallback)) for idx in shard_ids]
    offsets = getattr(qweight, "shard_offset_map", None)
    if not offsets:
        # One checkpoint tensor fills every shard: one type, full width.
        return [(types[0], 0, rows, width)] if len(set(types)) == 1 else None
    runs = []
    for idx, gtype in zip(shard_ids, types):
        if idx not in offsets:
            return None
        start, end, size = offsets[idx]
        runs.append((gtype, int(start), int(end), int(size)))
    return runs


def _plan(layer) -> DenseTmq | None:
    from vllm_sm70.quant import gguf_planes

    qweight = getattr(layer, "qweight", None)
    if qweight is None or qweight.dim() != 2 or qweight.dtype != torch.uint8:
        return None
    runs = _shard_runs(layer)
    if not runs:
        return None
    merged: list[list[int]] = []
    row = 0
    for gtype, start, end, size in runs:
        if start != row or end <= start:
            return None
        last = merged[-1] if merged else None
        if last and last[0] == gtype and last[3] == size:
            last[2] = end
        else:
            merged.append([gtype, start, end, size])
        row = end
    if row != qweight.shape[0]:
        return None
    segments, off, k0 = [], 0, None
    for gtype, start, end, size in merged:
        if gtype not in gguf_planes.PLANE_TYPES:
            return None
        bb = gguf_planes.BLOCK_BYTES[gtype]
        n, k = end - start, size // bb * 256
        if size % bb or n % 32 or size > qweight.shape[1] or k0 not in (None, k):
            return None
        k0 = k
        nbytes = gguf_planes.plane_bytes(gtype, n, k)
        segments.append(Segment(gtype, start, n, k, size, off, nbytes))
        off += nbytes
    return DenseTmq(tuple(segments), row, qweight.shape[1])


def convert(method, layer) -> bool:
    """Repack a loaded GGUF linear layer into planes and set
    `layer._sm70_tmq_dense`. Returns whether the layer holds planes.
    Idempotent."""
    if getattr(layer, "_sm70_tmq_dense", None) is not None:
        return True
    from vllm_gguf_plugin.quantization.vocal_embeds import GGUFEmbeddingMethod

    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_GGUF_TMQ_DENSE:
        return False
    if isinstance(method, GGUFEmbeddingMethod):
        return False
    from vllm_sm70.ops import gguf_tmq

    if not gguf_tmq.has_dense_op():
        return False
    meta = _plan(layer)
    if meta is None:
        return False
    from vllm_sm70.quant import gguf_planes

    # Planes go into the raw tensor's own memory, segment by segment: a
    # segment's planes end before the next segment's raw rows begin.
    raw = layer.qweight.data.contiguous()
    flat = raw.view(-1)
    for s in meta.segments:
        rows = raw[s.row : s.row + s.n, : s.size].unsqueeze(0)
        planes = gguf_planes.pack_planes(rows, s.gtype).view(-1)
        flat[s.off : s.off + s.nbytes].copy_(planes)
        del planes
    layer.qweight.data = flat[: sum(s.nbytes for s in meta.segments)]
    layer._sm70_tmq_dense = meta
    logger.info_once(
        "Qwen4 GGUF linear: batches of up to %d rows run the TMQ dense op", MAX_ROWS
    )
    return True


def tmq_linear(meta: DenseTmq, planes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """fp16 x [M, k] @ W.T on the planes, MAX_TOKENS rows per call. No host
    syncs, so CUDA graphs can capture it."""
    from vllm_sm70.ops import gguf_tmq

    m = x.shape[0]
    x = x.contiguous()
    out = torch.empty(m, meta.n, dtype=x.dtype, device=x.device)
    step = gguf_tmq.MAX_TOKENS
    for r0 in range(0, m, step):
        r1 = min(m, r0 + step)
        for s in meta.segments:
            gguf_tmq.dense_out(
                out[r0:r1, s.row : s.row + s.n],
                x[r0:r1],
                planes[s.off : s.off + s.nbytes],
                s.gtype,
            )
    return out


def raw_qweight(meta: DenseTmq, qweight: torch.Tensor) -> torch.Tensor:
    """The raw GGUF bytes [n, width] rebuilt from the planes, carrying the
    parameter's shard attributes. Padding bytes past a shard's width are
    left unset; the plugin never reads them."""
    from vllm_sm70.quant import gguf_planes

    raw = torch.empty(meta.n, meta.width, dtype=torch.uint8, device=qweight.device)
    for s in meta.segments:
        planes = qweight[s.off : s.off + s.nbytes].view(1, -1)
        rows = gguf_planes.unpack_planes(planes, s.gtype, s.n, s.k)
        raw[s.row : s.row + s.n, : s.size].copy_(rows[0])
    for name in ("shard_id", "shard_offset_map", "shard_id_map"):
        if hasattr(qweight, name):
            setattr(raw, name, getattr(qweight, name))
    return raw


class _RawLayer:
    """The layer as the plugin's linear path reads it: every attribute is
    the layer's, but qweight is raw bytes rebuilt from the planes."""

    def __init__(self, layer, meta: DenseTmq):
        self._layer = layer
        self.qweight = raw_qweight(meta, layer.qweight)

    def __getattr__(self, name):
        return getattr(self._layer, name)


def _tmq_apply(apply):
    @functools.wraps(apply)
    def apply_tmq(self, layer, x, bias=None):
        meta = getattr(layer, "_sm70_tmq_dense", None)
        if meta is None:
            return apply(self, layer, x, bias)
        if x.dim() == 2 and 0 < x.shape[0] <= MAX_ROWS and x.dtype == torch.float16:
            out = tmq_linear(meta, layer.qweight, x)
            if bias is not None:
                out.add_(bias)
            return out
        return apply(self, _RawLayer(layer, meta), x, bias)

    apply_tmq._sm70_tmq_dense = True
    return apply_tmq


def _convert_after_loading(process):
    @functools.wraps(process)
    def process_then_convert(self, layer):
        process(self, layer)
        convert(self, layer)

    process_then_convert._sm70_tmq_dense = True
    return process_then_convert


def patch(method) -> None:
    """Wrap the plugin linear method's process_weights_after_loading
    (convert) and apply (dispatch). Idempotent."""
    process = method.process_weights_after_loading
    if not getattr(process, "_sm70_tmq_dense", False):
        method.process_weights_after_loading = _convert_after_loading(process)
    if not getattr(method.apply, "_sm70_tmq_dense", False):
        method.apply = _tmq_apply(method.apply)
