# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 greedy top-1 kernels (inkling2_sm70/greedy.py, ops/top1.py) on
an SM70 GPU.

The model's ``get_top_tokens`` on one and on two vocabulary shards (a
stand-in pair all-gather) against upstream's greedy token, the argmax of
the gathered soft-capped fp32 logits: random logits, exact ties inside a
block, across blocks, splits and shards, ties made by the cap's saturation,
no cap, and batches of 1 to 8 rows. Pure Triton: _sm70_C is not needed.

    python -m pytest -q -p no:cacheprovider \
        sm70/tests/sampler/test_m12_inkling2_greedy_top1_gpu.py -m gpu
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

pytestmark = pytest.mark.gpu

from _inkling2_greedy_top1 import (
    CAP,
    VOCAB_OF,
    heads,
    hidden,
    install_env,
    processor,
    reference,
    tokens,
)


@pytest.fixture
def env(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (7, 0):
        pytest.skip("requires an SM70 GPU")
    torch.cuda.set_device(0)
    return install_env(monkeypatch)


def _tokens(env, values, tp, soft_cap=CAP):
    return [t.cpu() for t in tokens(env, values, tp, soft_cap, device="cuda")]


def _cases():
    torch.manual_seed(1)
    vocab = 2 * 9000  # 3 splits per shard at TP2, 5 at TP1
    random = (torch.randn(8, vocab) * 10).half()
    ties = torch.full((6, vocab), -5.0, dtype=torch.float16)
    ties[0, [7, 900, 1023]] = 12.0  # inside one block
    ties[1, [1500, 3000]] = 12.0  # across blocks of one split
    ties[2, [4095, 4096, 8000]] = 12.0  # across splits
    ties[3, [8999, 9000, 17999]] = 12.0  # across shards at TP2
    ties[4, 9001] = 310.0  # the cap saturates: these are equal after it
    ties[4, 17000] = 330.0
    ties[5, -1] = 1.0  # the last column
    return {"random": random, "ties": ties}


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("case", ["random", "ties"])
@pytest.mark.parametrize("soft_cap", [CAP, None], ids=["cap", "no_cap"])
def test_tokens(env, tp, case, soft_cap):
    from vllm_sm70.models.inkling2_sm70 import greedy

    values = _cases()[case]
    VOCAB_OF[soft_cap] = values.shape[1]
    (head, *_) = heads(values, tp, device="cuda")
    x = hidden(values.shape[0], device="cuda")
    assert greedy.on_kernels(processor(soft_cap), head, x)
    want = reference(values, soft_cap)
    for got in _tokens(env, values, tp, soft_cap):
        assert got.dtype == torch.int64
        assert torch.equal(got, want), (got, want)
    if tp > 1:
        # One (value, id) pair per split and rank, not the logits.
        splits = -(-values.shape[1] // tp // 4096)
        assert [p.shape for p in env.pairs] == [(values.shape[0], 2 * splits)] * 2


def test_saturation_tie_takes_the_lower_id(env):
    values = _cases()["ties"]
    assert int(reference(values, CAP)[4]) == 9001
    assert int(reference(values, None)[4]) == 17000
    for got in _tokens(env, values, 2):
        assert int(got[4]) == 9001


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_batch_rows(env, rows):
    torch.manual_seed(rows)
    values = (torch.randn(rows, 4 * 1031) * 6).half()
    for got in _tokens(env, values, 2):
        assert torch.equal(got, reference(values, CAP))


def test_pick_order(env):
    from vllm_sm70.models.inkling2_sm70.ops import top1

    pairs = torch.tensor(
        [[[1.0, 5.0], [3.0, 9.0], [3.0, 2.0], [-1.0, 0.0]]],
        dtype=torch.float32,
        device="cuda",
    )
    assert top1.pick(pairs).tolist() == [9]
