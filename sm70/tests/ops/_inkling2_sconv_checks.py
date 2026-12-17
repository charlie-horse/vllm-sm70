# SPDX-License-Identifier: Apache-2.0
"""Checks shared by the Inkling 2 paged short-conv tests
(test_m12_inkling2_triton_sconv_cpu.py and _gpu.py).

``check`` compares the outputs and caches of two routes. ``counted_kernels``
counts the launches of the two kernels of paged_conv.py. ``one_step`` runs
one batch through the prologue and both short convs and records the aten
ops of each call.
"""

from __future__ import annotations

import torch

# Ops that wait for the device or whose result shape depends on data.
SYNC_OPS = {
    "nonzero",
    "_local_scalar_dense",
    "is_nonzero",
    "masked_select",
    "unique",
    "_unique2",
    "bincount",
}


def check(cases, got, want, tol):
    """Every output and the two caches of `got` within `tol` of `want`."""
    names = ["q_out", "rel_out", "attn_out", "mlp_out"]
    for i, (a, b) in enumerate(zip(got, want)):
        name = names[i % 4] if i < len(got) - 2 else ("conv cache", "kv cache")[i % 2]
        err = cases.rel_err(a, b)
        assert err <= tol, (i // 4, name, err)


class Ops:
    """Records the aten ops that run, without views."""

    VIEWS = frozenset(
        {
            "view",
            "_unsafe_view",
            "reshape",
            "slice",
            "select",
            "as_strided",
            "t",
            "transpose",
            "unsqueeze",
            "squeeze",
            "expand",
            "detach",
            "alias",
            "split",
            "split_with_sizes",
            "unflatten",
            "permute",
        }
    )

    def __init__(self):
        from torch.utils._python_dispatch import TorchDispatchMode

        names = self.names = []

        class Mode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = func.overloadpacket.__name__
                if name not in Ops.VIEWS:
                    names.append(name)
                return func(*args, **(kwargs or {}))

        self.mode = Mode()


def counted_kernels(monkeypatch, stub: bool):
    """Count the launches of the two kernels; `stub` skips running them."""
    from vllm_sm70.models.inkling2_sm70.ops import paged_conv

    launches: dict[str, int] = {}

    class Counted:
        def __init__(self, name, kernel):
            self.name, self.kernel = name, kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches[self.name] = launches.get(self.name, 0) + 1
                if not stub:
                    self.kernel[grid](*args, **kwargs)

            return launch

    for name in ("_short_conv_kernel", "_key_value_conv_kernel"):
        kernel = getattr(paged_conv, name)
        monkeypatch.setattr(paged_conv, name, Counted(name, kernel))
    return launches


def one_step(cases, device, dynamic: bool, step, pad: int = 0):
    """Ops of each call of one batch: (prologue, static conv, dynamic conv)."""
    from vllm_sm70.models.inkling2_sm70 import prologue, sconv

    weights = cases.Weights(device, torch.float32, dynamic)
    paged = cases.Paged(device, torch.float32)
    metadata, n = paged.batch(step, pad)
    total = n + pad
    t = weights.randn
    q, r = (
        t(total, cases.Q_HEADS * cases.HEAD_DIM),
        t(total, cases.Q_HEADS * cases.D_REL),
    )
    k, v = (
        t(total, cases.KV_HEADS * cases.HEAD_DIM),
        t(total, cases.KV_HEADS * cases.HEAD_DIM),
    )
    taps = (
        t(total, cases.KV_HEADS * cases.TAPS),
        t(total, cases.KV_HEADS * cases.TAPS),
    )
    if not dynamic:
        taps = (None, None)
    q_out = t(total, cases.Q_HEADS, cases.HEAD_DIM)
    rel_out = t(total, cases.Q_HEADS, cases.EXTENT)
    x, out = t(total, cases.HIDDEN), t(total, cases.HIDDEN)
    dyn = t(total, cases.KV_HEADS, cases.TAPS)
    calls = []
    with paged.forward(metadata):
        for call in (
            lambda: prologue.attention_prologue(
                q, r, k, v, weights.q_scale, weights.rel_scale, weights.rel_proj,
                weights.k_conv, weights.v_conv, *taps, paged.attn, paged.conv,
                q_out, rel_out, qk_clip=cases.QK_CLIP, rel_clip=cases.REL_CLIP,
                eps=cases.EPS, log_scaling=(0.1, 16.0) if dynamic else None,
            ),
            lambda: sconv.short_conv(x, weights.out_conv[False], paged.conv, 2, out),
            lambda: sconv.short_conv(
                x, weights.out_conv[True], paged.conv, 3, out, dynamic_taps=dyn
            ),
        ):  # fmt: skip
            ops = Ops()
            with ops.mode:
                call()
            calls.append(ops.names)
    return calls
