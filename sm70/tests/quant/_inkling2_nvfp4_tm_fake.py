# SPDX-License-Identifier: Apache-2.0
"""A pure-torch stand-in for ``vllm_sm70.ops.tm`` and seeded NVFP4 banks,
shared by test_m12_inkling2_nvfp4_gemv_cpu.py and its _gpu.py sibling.

The stand-in's prepare packs the codes in the TurboMind layout that
ops/nvfp4_gemv.py reads (words [N / 32, K / 8, 32], nibble p at K row
NIBBLE_K[p]); its dense stage dequantizes that layout. Every helper works
on the device of its inputs; random values are drawn on the CPU.
"""

from __future__ import annotations

import types

import torch

from vllm_sm70.models.inkling2_sm70 import expert_weights as ew
from vllm_sm70.models.inkling2_sm70 import moe_tm
from vllm_sm70.models.inkling2_sm70.ops import nvfp4_gemv, torch_ref

E2M1 = torch.tensor(ew.E2M1_VALUES, dtype=torch.float32)
GATE_CAP, UP_CAP = 4.0, 25.0
TOL = 2e-3


def max_abs_rel(got, want):
    scale = max(float(want.float().abs().max()), 1e-6)
    return float((got.float() - want.float()).abs().max() / scale)


def tm_pack(codes):
    """int32 [K, N / 8] of uint8 codes [K, N] in the TurboMind layout."""
    k, n = codes.shape
    tiles = codes.to(torch.int32).reshape(k // 8, 8, n // 32, 32).permute(2, 0, 3, 1)
    words = torch.zeros(n // 32, k // 8, 32, dtype=torch.int32, device=codes.device)
    for nibble, row in enumerate(nvfp4_gemv.NIBBLE_K):
        words |= tiles[..., row] << (4 * nibble)
    return words.reshape(k, n // 8)


def tm_unpack(words, k, n):
    """uint8 codes [K, N] of `tm_pack` words."""
    words = words.reshape(n // 32, k // 8, 32)
    codes = torch.empty(n // 32, k // 8, 32, 8, dtype=torch.long, device=words.device)
    for nibble, row in enumerate(nvfp4_gemv.NIBBLE_K):
        codes[..., row] = (words >> (4 * nibble)) & 15
    return codes.permute(1, 3, 0, 2).reshape(k, n)


def dequant(words, scales):
    """fp32 [K, N] of one prepared expert."""
    k, n = scales.shape[0] * 16, scales.shape[1]
    values = E2M1.to(words.device)[tm_unpack(words, k, n)]
    return values * scales.float().repeat_interleave(16, dim=0)


def make_tm():
    tm = types.ModuleType("vllm_sm70.ops.tm")
    tm.stages, tm.banks = [], {}

    def nvfp4_sm70_prepare(qweight, scales, group_size=16, interleave_gated_silu=False):
        k, n = qweight.shape
        return [tm_pack(qweight), scales.clone(), torch.tensor([32 * k, n])]

    def awq_moe_build_strided_ptrs(tm_w, tm_s, k_ld, q_ld, num_experts):
        ptrs = torch.arange(num_experts, dtype=torch.int64, device=tm_w.device)
        ptrs += 1000 * len(tm.banks)
        tm.banks[int(ptrs[0])] = (tm_w, tm_s)
        return [ptrs, ptrs.clone()]

    def nvfp4_moe_dense_stage_sm70_out(out, inp, offsets, ids, pw, ps, ne, k, n, g):
        tm.stages.append((inp.shape[0], ne, k, n))
        tm_w, tm_s = tm.banks[int(pw[0])]
        for group in range(ne):
            a, b = int(offsets[group]), int(offsets[group + 1])
            if b > a:
                weight = dequant(tm_w[int(ids[group])], tm_s[int(ids[group])])
                out[a:b] = (inp[a:b].float() @ weight).to(out.dtype)

    tm.nvfp4_sm70_prepare = nvfp4_sm70_prepare
    tm.awq_moe_build_strided_ptrs = awq_moe_build_strided_ptrs
    tm.nvfp4_moe_dense_stage_sm70_out = nvfp4_moe_dense_stage_sm70_out
    return tm


def random_codes(name, e, n, k, seed, global_scale=0.02):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (e, n, k), generator=g, dtype=torch.uint8)
    block = (torch.rand(e, n, k // 16, generator=g) * 3 + 1).to(torch.float8_e4m3fn)
    return ew.Nvfp4Codes(name, codes, block, torch.full((e,), global_scale))


def experts(tm, *, real=True, monkeypatch=None, compact=True, device="cpu"):
    """Eight experts of hidden 64 and local intermediate 32."""
    if monkeypatch is not None:
        monkeypatch.setattr(moe_tm, "_real_extension", lambda: real)
    return moe_tm.Nvfp4TmExperts(
        tm, random_codes("w13", 8, 64, 64, 1), random_codes("w2", 8, 64, 32, 2),
        device=torch.device(device), gate_cap=GATE_CAP, up_cap=UP_CAP,
        compact=compact,
    )  # fmt: skip


def bank(e, k, n, seed):
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (e, k, n), generator=g, dtype=torch.uint8)
    scales = (torch.rand(e, k // 16, n, generator=g) * 0.01 + 1e-3).half()
    words = torch.stack([tm_pack(codes[i]) for i in range(e)])
    return words, scales


def gemv_reference(rows, words, scales, ids, swiglu):
    e = scales.shape[0]
    out = torch.stack(
        [
            rows[s].float() @ dequant(words[min(max(int(i), 0), e - 1)],
                                      scales[min(max(int(i), 0), e - 1)])
            for s, i in enumerate(ids)
        ]
    )  # fmt: skip
    if not swiglu:
        return out
    gate, up = out.half().chunk(2, dim=-1)
    return torch_ref.softcapped_swiglu(gate, up, GATE_CAP, UP_CAP)
