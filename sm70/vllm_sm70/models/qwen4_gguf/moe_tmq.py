# SPDX-License-Identifier: Apache-2.0
"""TMQ decode for Qwen4's GGUF MoE layers (vllm-gguf-plugin).

After a MoE layer's weights load, `convert` repacks its expert bytes into
"planes" (quant/gguf_planes.py): the same bytes in the order the
tensor-core kernels of ops/gguf_tmq.py read. A batch of at most MAX_ROWS
rows runs those kernels, MAX_TOKENS rows per call. A longer batch rebuilds
the raw GGUF bytes in a scratch tensor and runs the plugin's own MoE path
on them. Only layers whose w13 and w2 types are in PLANE_TYPES, with SiLU,
and only when the ops are built. Kill switch VLLM_SM70_QWEN4_GGUF_TMQ=0.
"""

from __future__ import annotations

import dataclasses
import functools

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.sm70.qwen4_gguf")

__all__ = ["MAX_ROWS", "TmqLayer", "convert", "patch", "tmq_moe"]

MAX_ROWS = 32
# Experts repacked at once by convert (bounds its temporary).
CONVERT_EXPERTS = 16


@dataclasses.dataclass(frozen=True)
class TmqLayer:
    """Shapes of a converted layer: n intermediate rows, k = h hidden size,
    p1 / p2 plane bytes per expert of one w13 half / of w2."""

    type13: int
    type2: int
    n: int
    k: int
    h: int
    p1: int
    p2: int


def _shapes(layer) -> TmqLayer | None:
    from vllm_sm70.quant import gguf_planes

    t1 = int(layer.w13_qweight_type.weight_type)
    t2 = int(layer.w2_qweight_type.weight_type)
    if t1 not in gguf_planes.PLANE_TYPES or t2 not in gguf_planes.PLANE_TYPES:
        return None
    w13, w2 = layer.w13_qweight, layer.w2_qweight
    if w13.dim() != 3 or w2.dim() != 3 or w13.dtype != torch.uint8:
        return None
    b1, b2 = gguf_planes.BLOCK_BYTES[t1], gguf_planes.BLOCK_BYTES[t2]
    e, rows, bytes13 = w13.shape
    n, h = rows // 2, w2.shape[1]
    if rows % 2 or bytes13 % b1 or w2.shape[2] % b2 or w2.shape[0] != e:
        return None
    k = bytes13 // b1 * 256
    if w2.shape[2] // b2 * 256 != n or h != k or n % 32 or n > 512 or h % 32:
        return None
    p1, p2 = gguf_planes.plane_bytes(t1, n, k), gguf_planes.plane_bytes(t2, h, n)
    if p1 != n * bytes13 or p2 != h * w2.shape[2]:
        return None
    return TmqLayer(t1, t2, n, k, h, p1, p2)


def _repack(param: torch.nn.Parameter, gtype: int, n: int, parts: int) -> None:
    """Turn param's raw rows [E, parts*n, bytes] into planes [E, parts*P],
    CONVERT_EXPERTS experts at a time, written back into the same memory
    (planes and raw rows of an expert have the same size)."""
    from vllm_sm70.quant import gguf_planes

    raw = param.data.contiguous()
    e = raw.shape[0]
    flat = raw.view(e, -1)
    rows = raw.view(e * parts, n, raw.shape[2])
    for e0 in range(0, e, CONVERT_EXPERTS):
        e1 = min(e, e0 + CONVERT_EXPERTS)
        planes = gguf_planes.pack_planes(rows[e0 * parts : e1 * parts], gtype)
        flat[e0:e1].copy_(planes.view(e1 - e0, -1))
        del planes
    param.data = flat


def convert(layer) -> bool:
    """Repack a loaded GGUF MoE layer into planes and set `layer._sm70_tmq`.
    Returns whether the layer holds planes. Idempotent."""
    if getattr(layer, "_sm70_tmq", None) is not None:
        return True
    from vllm_sm70 import envs

    if not envs.VLLM_SM70_QWEN4_GGUF_TMQ:
        return False
    if layer.activation.value != "silu" or layer.apply_router_weight_on_input:
        return False
    from vllm_sm70.ops import gguf_tmq

    if not gguf_tmq.has_ops():
        return False
    meta = _shapes(layer)
    if meta is None:
        return False
    _repack(layer.w13_qweight, meta.type13, meta.n, 2)
    _repack(layer.w2_qweight, meta.type2, meta.h, 1)
    layer._sm70_tmq = meta
    logger.info_once(
        "Qwen4 GGUF MoE: batches of up to %d rows run the TMQ kernels", MAX_ROWS
    )
    return True


def tmq_moe(meta: TmqLayer, layer, x, topk_weights, topk_ids) -> torch.Tensor:
    """SiLU-gated MoE of x [M, k] on the planes. Padding ids (< 0) become
    expert 0 with weight 0 (qwen4_sm70/moe_glue.py's tmq_routes). No host
    syncs, so CUDA graphs can capture it."""
    from vllm_sm70 import envs
    from vllm_sm70.models.qwen4_sm70 import moe_glue
    from vllm_sm70.ops import gguf_tmq

    m, top_k = topk_ids.shape
    fused = (
        envs.VLLM_SM70_QWEN4_GGUF_ROUTES
        and topk_ids.is_cuda
        and topk_ids.stride(1) == 1
        and topk_weights.stride(1) == 1
    )
    routes = moe_glue.tmq_routes if fused else moe_glue.tmq_routes_ref
    weights, ids = routes(topk_weights, topk_ids)
    x = x.contiguous()
    out = torch.empty(m, meta.h, dtype=x.dtype, device=x.device)
    step = gguf_tmq.MAX_TOKENS
    hidden = torch.empty(min(m, step), top_k, meta.n, dtype=x.dtype, device=x.device)
    for r0 in range(0, m, step):
        r1 = min(m, r0 + step)
        h = hidden[: r1 - r0]
        gguf_tmq.moe_gate_up_out(
            h, x[r0:r1], ids[r0:r1], layer.w13_qweight, meta.type13, meta.n
        )
        gguf_tmq.moe_down_out(
            out[r0:r1], h, ids[r0:r1], weights[r0:r1], layer.w2_qweight, meta.type2
        )
    return out


class _RawLayer:
    """The layer as the plugin's MoE path reads it: every attribute is the
    layer's, but w13_qweight and w2_qweight are raw bytes rebuilt from the
    planes. A stand-in leaves the layer itself untouched, even on errors."""

    def __init__(self, layer, meta: TmqLayer):
        from vllm_sm70.quant import gguf_planes

        self._layer = layer
        e = layer.w13_qweight.shape[0]
        halves = layer.w13_qweight.view(2 * e, meta.p1)
        w13 = gguf_planes.unpack_planes(halves, meta.type13, meta.n, meta.k)
        self.w13_qweight = w13.view(e, 2 * meta.n, -1)
        self.w2_qweight = gguf_planes.unpack_planes(
            layer.w2_qweight, meta.type2, meta.h, meta.n
        )

    def __getattr__(self, name):
        return getattr(self._layer, name)


def _tmq_apply(apply):
    @functools.wraps(apply)
    def apply_tmq(self, layer, x, topk_weights, topk_ids, *args, **kw):
        meta = getattr(layer, "_sm70_tmq", None)
        if meta is None:
            return apply(self, layer, x, topk_weights, topk_ids, *args, **kw)
        if x.shape[0] <= MAX_ROWS and x.dtype == torch.float16:
            return tmq_moe(meta, layer, x, topk_weights, topk_ids)
        raw = _RawLayer(layer, meta)
        return apply(self, raw, x, topk_weights, topk_ids, *args, **kw)

    apply_tmq._sm70_tmq = True
    return apply_tmq


def _convert_after_loading(process):
    @functools.wraps(process)
    def process_then_convert(self, layer):
        process(self, layer)
        convert(layer)

    process_then_convert._sm70_tmq = True
    return process_then_convert


def patch(method) -> None:
    """Wrap the plugin MoE method's process_weights_after_loading (convert)
    and apply (dispatch). Idempotent."""
    process = method.process_weights_after_loading
    if not getattr(process, "_sm70_tmq", False):
        method.process_weights_after_loading = _convert_after_loading(process)
    if not getattr(method.apply, "_sm70_tmq", False):
        method.apply = _tmq_apply(method.apply)
