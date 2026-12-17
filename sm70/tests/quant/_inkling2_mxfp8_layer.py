# SPDX-License-Identifier: Apache-2.0
"""Seeded random MXFP8 expert layers and modules that hold them, shared by
test_m12_inkling2_mxfp8_experts_cpu.py and its _gpu.py sibling.

Random values are drawn on the CPU; ``device`` places the module and the
batch.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

SWITCH = "VLLM_SM70_INKLING_MXFP8_EXPERTS"
EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 64, 32, 2
GATE_CAP, UP_CAP = 4.0, 25.0
# Real layers hold exponent bytes 113..118.
SCALES = (113, 119)
FINITE = [c for c in range(256) if c & 0x7F != 0x7F]


def moe():
    from vllm_sm70.models.inkling2_sm70 import moe

    return moe


def gg():
    from vllm_sm70.models.inkling2_sm70.ops import grouped_gemm

    return grouped_gemm


def ew():
    from vllm_sm70.models.inkling2_sm70 import expert_weights

    return expert_weights


def config():
    return SimpleNamespace(
        n_routed_experts=EXPERTS,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_experts_per_tok=TOP_K,
        route_scale=2.0,
        mlp_gate_softcap=GATE_CAP,
        mlp_up_softcap=UP_CAP,
    )


def codes(shape, g, scales=SCALES):
    pick = torch.tensor(FINITE, dtype=torch.uint8)
    out = pick[torch.randint(len(pick), shape, generator=g)]
    blocks = (*shape[:-1], -(-shape[-1] // 32))
    scale = torch.randint(*scales, blocks, generator=g, dtype=torch.uint8)
    return out.view(torch.float8_e4m3fn), scale


def layer(seed=0, *, tp_size=1, tp_rank=0, scales=SCALES):
    """A random MXFP8 ExpertLayer of this rank, sliced as the loader does."""
    w = ew()
    g = torch.Generator().manual_seed(seed)
    w13, s13 = codes((EXPERTS, 2 * INTERMEDIATE, HIDDEN), g, scales)
    w2, s2 = codes((EXPERTS, HIDDEN, INTERMEDIATE), g, scales)
    local = INTERMEDIATE // tp_size
    first = local * tp_rank
    rows = slice(2 * first, 2 * (first + local))
    return w.ExpertLayer(
        23,
        w.MXFP8,
        w.PackedExpertWeight(
            "w13", w.MXFP8, w13[:, rows], s13[:, rows], (0, HIDDEN),
            interleaved=True,
        ),
        w.PackedExpertWeight(
            "w2", w.MXFP8, w2[:, :, first : first + local], s2,
            (first, first + local),
        ),
    )  # fmt: skip


def module(layer_, *, tp_size=1, dtype=torch.float16, seed=0, held=True, device="cpu"):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("VLLM_SM70_INKLING_NVFP4_TM", "0")
        patch.setenv(SWITCH, "1" if held else "0")
        m = moe().Inkling2Sm70Experts(config(), tp_size=tp_size, dtype=dtype)
        m = m.to(device)
        g = torch.Generator().manual_seed(seed)
        m.gate.weight.data.copy_(torch.randn(EXPERTS, HIDDEN, generator=g))
        m.load_expert_layer(layer_)
    assert (m.mx13 is not None) is held
    return m


def pair(seed=0, *, device="cpu", **kwargs):
    """(held, dequantized) modules of one layer."""
    lay = layer(seed, **kwargs)
    tp = kwargs.get("tp_size", 1)
    return (
        module(lay, tp_size=tp, device=device),
        module(lay, tp_size=tp, held=False, device=device),
    )


def batch(m, rows, seed, pad=()):
    device = m.gate.weight.device
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g).half().to(device)
    is_padding = torch.zeros(rows, dtype=torch.bool, device=device)
    is_padding[list(pad)] = True
    _, weights, indices = m.route(x, is_padding)
    return x, indices, weights


def grouped(m, x, indices, weights, kernels):
    out = torch.full_like(x, float("nan"))
    gg().grouped_expert_sum(
        x, indices, weights, *m.expert_weights(), GATE_CAP, UP_CAP, out,
        kernels=kernels,
    )  # fmt: skip
    return out
