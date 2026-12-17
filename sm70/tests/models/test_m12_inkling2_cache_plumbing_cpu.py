# SPDX-License-Identifier: Apache-2.0
"""CPU check of the cache-plumbing stub (inkling2_stub.py): its host-side
reference predicts the token a hand computation gives. The stub's engine
runs are GPU tests: test_m12_inkling2_cache_plumbing_gpu.py."""

from __future__ import annotations

import pathlib
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")

HERE = pathlib.Path(__file__).resolve().parent


def test_reference_matches_a_hand_computation():
    sys.path.insert(0, str(HERE))
    try:
        import inkling2_stub as stub
    finally:
        sys.path.remove(str(HERE))
    import numpy as np

    ref = stub.Reference.__new__(stub.Reference)
    ref.plan = [(stub.SLIDING, 4), (stub.FULL, 0), (stub.CONV, 3)]
    ref.span = 100
    tokens = [7, 9, 11]
    mixed = [
        int(stub.Reference.mix(np.array([t]), np.array([i]))[0])
        for i, t in enumerate(tokens)
    ]
    h = [sum(mixed[: i + 1]) & stub.MASK for i in range(3)]
    # Reads of position 2: sliding p-1, p-3 (none), p-1-((14+0)%3) = -1 (none);
    # full p-1, 0, (62+1)%2 = 1; conv p-1, p-2.
    digest = (
        h[2] + 3 * h[1] + (19 * h[1] + 21 * h[0] + 23 * h[1]) + (35 * h[1] + 37 * h[0])
    )
    assert (
        int(ref.next_tokens(tokens)[2]) == stub.TOKEN_BASE + (digest & stub.MASK) % 100
    )


def _mini_groups():
    """The KV groups the stub's engine reports for the Inkling 2 Mini config
    at block size 32 (mode "plan" on two SM70 GPUs)."""
    sliding = {"window": 1024, "block_size": 32}
    conv = {"window": 4, "block_size": 4}
    return [sliding] * 5 + [conv] * 6 + [{"window": None, "block_size": 32}]


def test_preempt_pool_keeps_the_gpu_run_short():
    """At 64 tokens per batch the GPU preempt case decodes at most 2,048
    tokens per request; at 512 it would decode over 7,000."""
    sys.path.insert(0, str(HERE))
    try:
        import inkling2_stub as stub
    finally:
        sys.path.remove(str(HERE))
    import test_m12_inkling2_cache_plumbing_gpu as gpu

    _, short = stub._pool_for_preemption(_mini_groups(), gpu.PREEMPT_BATCHED // 2, gpu.PREEMPT_BATCHED)
    _, long = stub._pool_for_preemption(_mini_groups(), 256, 512)
    assert short <= 2048 < 7000 < long
