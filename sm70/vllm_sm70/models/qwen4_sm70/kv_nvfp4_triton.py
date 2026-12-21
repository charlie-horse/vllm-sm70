# SPDX-License-Identifier: Apache-2.0
"""``qsa_kv_gather_nvfp4``: dequantizes pages of the packed cache of
kv_nvfp4.py to fp16 for the SDPA prefill. The NVFP4 Triton helpers it uses
(and re-exports) are vllm_sm70/attention/kv_nvfp4/triton_ops.py.
"""

from __future__ import annotations

import torch

from vllm_sm70.attention.kv_nvfp4.triton_ops import (  # noqa: F401
    e2m1_decode,
    e2m1_encode,
    e4m3_decode,
    e4m3_encode,
    load_fp4,
    quant_store,
)
from vllm_sm70.models.inkling2_sm70.ops._compat import tl, triton

__all__ = ["qsa_kv_gather_nvfp4"]


@triton.jit
def _gather_kernel(
    cache_ptr,
    pages_ptr,
    k_ptr,
    v_ptr,
    stride_cp,
    stride_cs,
    page_size,
    k_scale,
    v_scale,
    HKV: tl.constexpr,
    D: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    SIDE: tl.constexpr,
):
    """Row r of the output: token r % page_size of page pages[r // page_size]."""
    r = tl.program_id(0).to(tl.int64)
    page = tl.load(pages_ptr + r // page_size).to(tl.int64)
    base = cache_ptr + page * stride_cp + (r % page_size) * stride_cs
    one = tl.full([1], 0, dtype=tl.int64)
    live = one == 0
    d = tl.arange(0, D)
    for h in tl.static_range(HKV):
        rows = base + h * HEAD_BYTES + one
        k = load_fp4(rows, live, k_scale, D)
        v = load_fp4(rows + SIDE, live, v_scale, D)
        out = (r * HKV + h) * D + d[None, :]
        tl.store(k_ptr + out, k.to(k_ptr.dtype.element_ty))
        tl.store(v_ptr + out, v.to(v_ptr.dtype.element_ty))


def qsa_kv_gather_nvfp4(cache, pages, layout):
    """Triton form of reference.qsa_kv_gather_nvfp4_ref."""
    page = cache.shape[1]
    n = pages.numel() * page
    k = torch.empty((n, layout.hkv, layout.d), dtype=torch.float16, device=cache.device)
    v = torch.empty_like(k)
    if n == 0:
        return k, v
    assert cache.stride(-1) == 1
    _gather_kernel[(n,)](
        cache, pages.contiguous(), k, v, cache.stride(0), cache.stride(1), page,
        layout.k_scale, layout.v_scale,
        HKV=layout.hkv, D=layout.d, HEAD_BYTES=layout.head_bytes, SIDE=layout.side_bytes,
    )  # fmt: skip
    return k, v
