# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PLE kernel for sm_70: ``ngram_q51_gather`` in one launch.

It reads the picked Q5_1 rows straight from the table and writes fp16
values. The table may be a CUDA view of pinned host memory (ngram_table.py
puts it there): each program then reads its row over PCIe. Nothing reads
the device back to the host, so the call can be captured in a CUDA graph.
Reference: qwen4_gguf/ngram_q51.py ``ngram_q51_gather_ref``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = ["ngram_q51_gather", "register"]

BLOCK, BLOCK_BYTES = 32, 24  # one Q5_1 block: 32 values in 24 bytes
# Q5_1 blocks one program dequantizes.
BLOCKS_PER_PROGRAM = 16


@triton.jit
def _gather_q51_kernel(
    table_ptr,
    ids_ptr,
    out_ptr,
    row_bytes,
    n_blocks,
    BB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1) * BB + tl.arange(0, BB)
    j = tl.arange(0, 32)
    mask_b = blk < n_blocks
    src = table_ptr + tl.load(ids_ptr + row).to(tl.int64) * row_bytes + blk * 24
    d_lo = tl.load(src + 0, mask=mask_b, other=0).to(tl.uint16)
    d_hi = tl.load(src + 1, mask=mask_b, other=0).to(tl.uint16)
    m_lo = tl.load(src + 2, mask=mask_b, other=0).to(tl.uint16)
    m_hi = tl.load(src + 3, mask=mask_b, other=0).to(tl.uint16)
    d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
    mask = mask_b[:, None]
    # Value j: low nibble of byte j (j < 16) or high nibble of byte j - 16,
    # plus bit j of qh as bit 4.
    qs = tl.load(src[:, None] + 8 + (j[None, :] % 16), mask=mask, other=0)
    qh = tl.load(src[:, None] + 4 + (j[None, :] // 8), mask=mask, other=0)
    nib = (qs.to(tl.int32) >> ((j[None, :] // 16) * 4)) & 0xF
    hi = (qh.to(tl.int32) >> (j[None, :] % 8)) & 1
    val = (nib | (hi << 4)).to(tl.float32) * d[:, None] + m[:, None]
    dst = out_ptr + row * n_blocks * 32 + blk[:, None] * 32 + j[None, :]
    tl.store(dst, val.to(tl.float16), mask=mask)


def ngram_q51_gather(table: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    """Rows ``row_ids`` (any shape, int) of the uint8 Q5_1 ``table``
    [rows, row_bytes], as fp16 [..., row_bytes / 24 * 32]."""
    row_bytes = table.shape[-1]
    n_blocks = row_bytes // BLOCK_BYTES
    ids = row_ids.reshape(-1).contiguous()
    out = torch.empty(
        ids.numel(), n_blocks * BLOCK, dtype=torch.float16, device=ids.device
    )
    if ids.numel():
        grid = (ids.numel(), triton.cdiv(n_blocks, BLOCKS_PER_PROGRAM))
        _gather_q51_kernel[grid](
            table, ids, out, row_bytes, n_blocks, BB=BLOCKS_PER_PROGRAM
        )
    return out.reshape(*row_ids.shape, n_blocks * BLOCK)


def register(register_kernel: Callable[[str, Callable], None]) -> list[str]:
    """Registers the gather kernel; returns its name."""
    register_kernel("ngram_q51_gather", ngram_q51_gather)
    return ["ngram_q51_gather"]
