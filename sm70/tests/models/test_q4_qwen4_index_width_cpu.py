# SPDX-License-Identifier: Apache-2.0
"""qsa_layer.index_width: how many pooled blocks the Qwen4 indexer scores."""

from __future__ import annotations

import pytest
import torch

qsa_layer = pytest.importorskip("vllm_sm70.models.qwen4_sm70.qsa_layer")


@pytest.mark.parametrize(
    ("max_seq_len", "want"),
    [
        (1, 528),  # one page
        (2112, 528),
        (2113, 1056),  # a second page starts
        (20_000, 10 * 528),
        (1_048_576, 497 * 528),  # the whole table
        (10**9, 497 * 528),  # never wider than the table
    ],
)
def test_width_covers_live_pages_only(max_seq_len, want):
    q = torch.zeros(1)
    assert qsa_layer.index_width(497, 2112, 4, max_seq_len, q) == want


def test_width_covers_every_visible_block():
    q = torch.zeros(1)
    for seq_len in range(1, 200):
        width = qsa_layer.index_width(64, 16, 4, seq_len, q)
        assert width >= seq_len // 4
        assert width % 4 == 0


def test_kill_switch_keeps_the_whole_table(monkeypatch):
    monkeypatch.setenv("VLLM_SM70_QWEN4_QSA_LIVE_WIDTH", "0")
    assert qsa_layer.index_width(497, 2112, 4, 100, torch.zeros(1)) == 497 * 528
