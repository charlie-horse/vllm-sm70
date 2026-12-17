# SPDX-License-Identifier: Apache-2.0
"""Kernel-call counting for the Inkling 2 Triton norm tests
(test_m12_inkling2_triton_norms_cpu.py and _gpu.py): each wrapper of the
kernels that the route of inkling2_sm70/norms.py calls, counted or
forbidden.
"""

from __future__ import annotations

FUSED = ("gate_down", "gate_up", "residual_add")


def _wrappers():
    from vllm_sm70.models.inkling2_sm70 import norms

    return (
        (norms.norm_ops, "rms_norm"),
        (norms.attn_res_ops, "attn_res"),
        (norms.loop_ops, "pair_rms_norm"),
        (norms.loop_ops, "blend_rms_norm"),
        *((norms.fused_ops, name) for name in FUSED),
    )


def forbid_kernels(monkeypatch) -> None:
    """Make every kernel wrapper fail when called."""

    def forbidden(*args, **kwargs):
        raise AssertionError("a Triton kernel wrapper was called")

    for module, name in _wrappers():
        monkeypatch.setattr(module, name, forbidden)


def count_kernels(monkeypatch) -> dict[str, int]:
    """Calls per kernel wrapper name, filled as the wrappers run."""
    calls: dict[str, int] = {}

    def counted(name, real):
        def wrapper(*args, **kwargs):
            calls[name] = calls.get(name, 0) + 1
            return real(*args, **kwargs)

        return wrapper

    for module, name in _wrappers():
        monkeypatch.setattr(module, name, counted(name, getattr(module, name)))
    return calls
