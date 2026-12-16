# SPDX-License-Identifier: Apache-2.0
"""Two small Triton kernels around Qwen4's MoE layers.

- ``shared_gate_mul(x, w, out)``: the shared expert's gate,
  ``sigmoid(x @ w.T) * out``, in one launch instead of a GEMV, a sigmoid
  and a multiply. Same fp16 rounding points as the torch form.
  ``Qwen4Sm70SharedMLP`` runs it in the shared expert's forward. Kill
  switch VLLM_SM70_QWEN4_SHARED_GATE=0.
- ``tmq_routes(topk_weights, topk_ids)``: the int32 expert ids and fp32
  weights the GGUF TMQ MoE kernels read, with padding rows (id < 0) sent to
  expert 0 with weight 0, in one launch instead of a compare, two masked
  fills and their copies. Kill switch VLLM_SM70_QWEN4_GGUF_ROUTES=0.

Both take any number of rows, need no host sync and can be captured in a
CUDA graph.
"""

from __future__ import annotations

import torch
from vllm.model_executor.models import qwen3_moe

from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = [
    "Qwen4Sm70SharedMLP",
    "shared_gate_mul",
    "shared_gate_mul_ref",
    "tmq_routes",
    "tmq_routes_ref",
]

GATE_BLOCK_H = 256
GATE_BLOCK_K = 512


@triton.jit
def _shared_gate_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    K,
    H,
    stride_x,
    stride_o,
    stride_y,
    BLOCK_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Row r, columns [c * BLOCK_H, (c + 1) * BLOCK_H) of y."""
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        live = k < K
        xv = tl.load(x_ptr + r * stride_x + k, mask=live, other=0.0)
        wv = tl.load(w_ptr + k, mask=live, other=0.0)
        acc += xv.to(tl.float32) * wv.to(tl.float32)
    g = tl.sum(acc, axis=0).to(y_ptr.dtype.element_ty).to(tl.float32)
    s = (1.0 / (1.0 + tl.exp(-g))).to(y_ptr.dtype.element_ty).to(tl.float32)
    h = c * BLOCK_H + tl.arange(0, BLOCK_H)
    on = h < H
    o = tl.load(out_ptr + r * stride_o + h, mask=on, other=0.0).to(tl.float32)
    tl.store(y_ptr + r * stride_y + h, (s * o).to(y_ptr.dtype.element_ty), mask=on)


@triton.jit
def _routes_kernel(
    w_ptr,
    id_ptr,
    w_out_ptr,
    id_out_ptr,
    stride_w,
    stride_id,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Row r: ids < 0 become 0 with weight 0; ids int32, weights fp32."""
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    on = j < TOP_K
    ids = tl.load(id_ptr + r * stride_id + j, mask=on, other=0)
    wv = tl.load(w_ptr + r * stride_w + j, mask=on, other=0.0).to(tl.float32)
    pad = ids < 0
    tl.store(id_out_ptr + r * TOP_K + j, tl.where(pad, 0, ids).to(tl.int32), mask=on)
    tl.store(w_out_ptr + r * TOP_K + j, tl.where(pad, 0.0, wv), mask=on)


def shared_gate_mul_ref(x, w, out):
    """Torch form: sigmoid(fp16(x @ w.T)) * out, each step rounded to out's dtype."""
    g = torch.nn.functional.linear(x, w.to(x.dtype))
    return torch.sigmoid(g) * out


def shared_gate_mul(x, w, out):
    """``shared_gate_mul_ref`` in one Triton launch. x [M, K], w [1, K] or
    [K], out [M, H]; returns a new [M, H] tensor of out's dtype."""
    m, k = x.shape
    h = out.shape[1]
    assert out.shape[0] == m and w.numel() == k
    assert x.stride(1) == 1 and out.stride(1) == 1 and w.is_contiguous()
    y = torch.empty((m, h), dtype=out.dtype, device=out.device)
    if m == 0:
        return y
    grid = (m, triton.cdiv(h, GATE_BLOCK_H))
    _shared_gate_kernel[grid](
        x, w, out, y, k, h, x.stride(0), out.stride(0), y.stride(0),
        BLOCK_K=GATE_BLOCK_K, BLOCK_H=GATE_BLOCK_H,
    )  # fmt: skip
    return y


def tmq_routes_ref(topk_weights, topk_ids):
    """Torch form of ``tmq_routes``."""
    pad = topk_ids < 0
    ids = topk_ids.masked_fill(pad, 0).to(torch.int32).contiguous()
    weights = topk_weights.masked_fill(pad, 0).to(torch.float32).contiguous()
    return weights, ids


def tmq_routes(topk_weights, topk_ids):
    """(weights fp32, ids int32), both contiguous [M, top_k], in one launch."""
    m, top_k = topk_ids.shape
    assert topk_weights.shape == topk_ids.shape
    assert topk_ids.stride(1) == 1 and topk_weights.stride(1) == 1
    dev = topk_ids.device
    weights = torch.empty((m, top_k), dtype=torch.float32, device=dev)
    ids = torch.empty((m, top_k), dtype=torch.int32, device=dev)
    if m == 0:
        return weights, ids
    _routes_kernel[(m,)](
        topk_weights, topk_ids, weights, ids, topk_weights.stride(0),
        topk_ids.stride(0), TOP_K=top_k, BLOCK=triton.next_power_of_2(top_k),
    )  # fmt: skip
    return weights, ids


def _gate_weight(gate) -> torch.Tensor | None:
    """The gate's weight when the gate is a plain unbiased linear layer."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    if not isinstance(getattr(gate, "quant_method", None), UnquantizedLinearMethod):
        return None
    if getattr(gate, "bias", None) is not None:
        return None
    return getattr(gate, "weight", None)


class Qwen4Sm70SharedMLP(qwen3_moe.Qwen3MoeMLP):
    """Upstream's shared-expert MLP; a gated fp16 CUDA call of two-dimensional
    rows takes ``shared_gate_mul``, anything else upstream's forward."""

    def forward(self, x):
        w = _gate_weight(self.expert_gate) if self.expert_gate is not None else None
        if w is None or not x.is_cuda or x.dim() != 2 or x.dtype != torch.float16:
            return super().forward(x)
        gate_up, _ = self.gate_up_proj(x)
        out = qwen3_moe.maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        out, _ = self.down_proj(out)
        if out.dim() != 2 or x.stride(1) != 1 or out.stride(1) != 1:
            return torch.sigmoid(self.expert_gate(x)[0]) * out
        return shared_gate_mul(x, w.contiguous(), out)
