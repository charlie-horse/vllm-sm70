# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GGUF Q4_K / Q6_K small-batch ops on SM70 tensor cores: routed-expert MoE
decode and dense projections.

Wrappers and fake impls over the `_sm70_C` ops in
sm70/csrc/turbomind/ops/gguf_tmq_moe_sm70.cu and gguf_tmq_dense_sm70.cu.
The weights are the lossless planes of vllm_sm70/quant/gguf_planes.py. One
call takes at most MAX_TOKENS token rows. Every launch grid depends only on the tensor shapes,
so the calls can be captured in a CUDA graph. Wrappers raise ValueError on
bad arguments and RuntimeError when the op is missing.
"""

from __future__ import annotations

import torch

from vllm_sm70.ops.tm import has_op, register_fake
from vllm_sm70.quant.gguf_planes import PLANE_TYPES, plane_bytes

MAX_TOKENS = 8
# Distinct experts per down-projection CTA; equals kDownWarps in the .cu.
DOWN_WARPS = 4
_MAX_ROUTES = 256
_MAX_EXPERTS = 512
_GATE_UP = "gguf_tmq_moe_gate_up_sm70_out"
_DOWN = "gguf_tmq_moe_down_sm70_out"
_DENSE = "gguf_tmq_dense_sm70_out"
# Dense op: K slices per call at most, and the CTA count dense_split aims at.
DENSE_MAX_SPLIT = 8
DENSE_TARGET_CTAS = 16


def has_ops() -> bool:
    """True if both MoE ops are in the loaded `_sm70_C`."""
    return has_op(_GATE_UP) and has_op(_DOWN)


def has_dense_op() -> bool:
    """True if the dense op is in the loaded `_sm70_C`."""
    return has_op(_DENSE)


def _op(name: str):
    if not has_op(name):
        raise RuntimeError(
            f"SM70 op _sm70_C::{name} is not available. "
            "Build vllm_sm70._sm70_C with CUDA 12.x for sm_70."
        )
    return getattr(torch.ops._sm70_C, name)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"gguf_tmq: {msg}")


def _check_routes(ids: torch.Tensor, m: int, top_k: int) -> None:
    _check(1 <= m <= MAX_TOKENS, f"M must be in 1..{MAX_TOKENS}, got {m}")
    _check(
        ids.dtype == torch.int32 and tuple(ids.shape) == (m, top_k),
        f"ids must be int32 [{m}, {top_k}], got {ids.dtype} {tuple(ids.shape)}",
    )
    _check(ids.is_contiguous(), "ids must be contiguous")
    _check(m * top_k <= _MAX_ROUTES, f"M * top_k must be <= {_MAX_ROUTES}")


def _check_planes(w: torch.Tensor, gtype: int, n: int, k: int, parts: int) -> None:
    _check(gtype in PLANE_TYPES, f"GGUF type must be in {sorted(PLANE_TYPES)}")
    want = parts * plane_bytes(gtype, n, k)
    _check(
        w.dtype == torch.uint8 and w.dim() == 2 and w.shape[1] == want,
        f"planes must be uint8 [E, {want}], got {w.dtype} {tuple(w.shape)}",
    )
    _check(w.shape[0] <= _MAX_EXPERTS, f"at most {_MAX_EXPERTS} experts")
    _check(w.is_contiguous(), "planes must be contiguous")


def moe_gate_up_out(
    hidden: torch.Tensor,
    x: torch.Tensor,
    ids: torch.Tensor,
    w13: torch.Tensor,
    gtype: int,
    n: int,
) -> None:
    """hidden[m, k] = fp16(silu(fp16(gate))) * fp16(up) of expert ids[m, k]."""
    _check(x.dtype == torch.float16 and x.dim() == 2, "x must be fp16 [M, K]")
    m, k = x.shape
    _check(x.stride(1) == 1, "x rows must be contiguous")
    _check(k > 0 and k % 256 == 0, f"K must be a multiple of 256, got {k}")
    _check(0 < n <= 512 and n % 32 == 0, f"n must be 32..512 in steps of 32, got {n}")
    _check(ids.dim() == 2, "ids must be [M, top_k]")
    top_k = ids.shape[1]
    _check_routes(ids, m, top_k)
    _check(
        hidden.dtype == torch.float16 and tuple(hidden.shape) == (m, top_k, n),
        f"hidden must be fp16 [{m}, {top_k}, {n}]",
    )
    _check(hidden.is_contiguous(), "hidden must be contiguous")
    _check_planes(w13, gtype, n, k, 2)
    _op(_GATE_UP)(hidden, x, ids, w13, gtype, n)


def down_workspace(
    m: int, top_k: int, h: int, device
) -> tuple[torch.Tensor, torch.Tensor]:
    """(ws, cnt) for one down call: partial sums and zeroed tile counters."""
    chunks = -(-(m * top_k) // DOWN_WARPS)
    if chunks == 1:
        empty = torch.empty(0, dtype=torch.float32, device=device)
        return empty, torch.empty(0, dtype=torch.int32, device=device)
    ws = torch.empty(h // 32 * chunks * 256, dtype=torch.float32, device=device)
    return ws, torch.zeros(h // 32, dtype=torch.int32, device=device)


def moe_down_out(
    out: torch.Tensor,
    hidden: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w2: torch.Tensor,
    gtype: int,
) -> None:
    """out[m] = sum_k fp16(down_e(hidden[m, k])) * weights[m, k] (fp32 sum)."""
    _check(out.dtype == torch.float16 and out.dim() == 2, "out must be fp16 [M, H]")
    m, h = out.shape
    _check(out.is_contiguous(), "out must be contiguous")
    _check(h > 0 and h % 32 == 0, f"H must be a multiple of 32, got {h}")
    _check(
        hidden.dtype == torch.float16 and hidden.dim() == 3,
        "hidden must be fp16 [M, top_k, n]",
    )
    _, top_k, n = hidden.shape
    _check(hidden.shape[0] == m, "hidden and out must have the same M")
    _check(hidden.is_contiguous(), "hidden must be contiguous")
    _check(n in (256, 512), f"n must be 256 or 512, got {n}")
    _check_routes(ids, m, top_k)
    _check(
        weights.dtype == torch.float32 and tuple(weights.shape) == (m, top_k),
        f"weights must be fp32 [{m}, {top_k}]",
    )
    _check(weights.is_contiguous(), "weights must be contiguous")
    _check_planes(w2, gtype, h, n, 1)
    ws, cnt = down_workspace(m, top_k, h, out.device)
    _op(_DOWN)(out, hidden, ids, weights, w2, gtype, ws, cnt)


def dense_split(n: int, k: int) -> int:
    """K slices of a dense call: aim for DENSE_TARGET_CTAS CTAs, at least four
    128-weight groups per slice, at most DENSE_MAX_SPLIT."""
    ctas = n // 64 if n % 64 == 0 else n // 32
    want = -(-DENSE_TARGET_CTAS // max(ctas, 1))
    return max(1, min(DENSE_MAX_SPLIT, k // 512, want))


def dense_workspace(n: int, split: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """(ws, cnt) for one dense call: slice partials and zeroed tile counters."""
    if split == 1:
        empty = torch.empty(0, dtype=torch.float32, device=device)
        return empty, torch.empty(0, dtype=torch.int32, device=device)
    ws = torch.empty(n * split * 8, dtype=torch.float32, device=device)
    return ws, torch.zeros(n // 32, dtype=torch.int32, device=device)


def dense_out(
    out: torch.Tensor, x: torch.Tensor, w: torch.Tensor, gtype: int, split: int = 0
) -> None:
    """out[m, :n] = fp16(x[m] @ W.T) (fp32 sum) for the planes w of W [n, K].
    out may be a column slice of a wider tensor. split 0 picks dense_split."""
    _check(x.dtype == torch.float16 and x.dim() == 2, "x must be fp16 [M, K]")
    m, k = x.shape
    _check(1 <= m <= MAX_TOKENS, f"M must be in 1..{MAX_TOKENS}, got {m}")
    _check(x.stride(1) == 1 and x.stride(0) % 8 == 0, "x rows must be contiguous")
    _check(k > 0 and k % 256 == 0, f"K must be a multiple of 256, got {k}")
    _check(
        out.dtype == torch.float16 and out.dim() == 2 and out.shape[0] == m,
        f"out must be fp16 [{m}, n]",
    )
    _check(out.stride(1) == 1, "out columns must be contiguous")
    n = out.shape[1]
    _check(n > 0 and n % 32 == 0, f"n must be a multiple of 32, got {n}")
    _check(gtype in PLANE_TYPES, f"GGUF type must be in {sorted(PLANE_TYPES)}")
    want = plane_bytes(gtype, n, k)
    _check(
        w.dtype == torch.uint8 and w.numel() == want and w.is_contiguous(),
        f"planes must be {want} contiguous uint8, got {w.dtype} {w.numel()}",
    )
    split = split or dense_split(n, k)
    _check(1 <= split <= min(DENSE_MAX_SPLIT, k // 128), f"bad split {split}")
    ws, cnt = dense_workspace(n, split, x.device)
    _op(_DENSE)(out, x, w, gtype, split, ws, cnt)


if has_op(_GATE_UP):

    @register_fake("_sm70_C::gguf_tmq_moe_gate_up_sm70_out")
    def _gguf_tmq_moe_gate_up_sm70_out_fake(
        hidden: torch.Tensor,
        x: torch.Tensor,
        ids: torch.Tensor,
        w13: torch.Tensor,
        gtype: int,
        n: int,
    ) -> None:
        return None


if has_op(_DOWN):

    @register_fake("_sm70_C::gguf_tmq_moe_down_sm70_out")
    def _gguf_tmq_moe_down_sm70_out_fake(
        out: torch.Tensor,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        w2: torch.Tensor,
        gtype: int,
        ws: torch.Tensor,
        cnt: torch.Tensor,
    ) -> None:
        return None


if has_op(_DENSE):

    @register_fake("_sm70_C::gguf_tmq_dense_sm70_out")
    def _gguf_tmq_dense_sm70_out_fake(
        out: torch.Tensor,
        x: torch.Tensor,
        w: torch.Tensor,
        gtype: int,
        split: int,
        ws: torch.Tensor,
        cnt: torch.Tensor,
    ) -> None:
        return None
