# SPDX-License-Identifier: Apache-2.0
"""CPU checks: Flash-V100 metadata reuse between cache groups of one step.

Needs upstream vLLM's Python importable (skipped otherwise). A later group
with the same builder class and spec copies the first group's metadata and
swaps in its own block table, slot mapping and expanded block table; the
seq-length buffers are shared by every builder, so their addresses do not
depend on which builder built. Covers new steps, other specs and classes,
the kill switch and the capture hook.
"""

from __future__ import annotations

import dataclasses
import importlib
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from test_fv100_spec_cpu import (
    SPEC_TOKENS,
    L,
    _builder,
    _cm,
    requires_vllm,
)

SWITCH = "VLLM_SM70_FLASH_V100_GROUP_REUSE"
WIDTH = 4096 // 16


@pytest.fixture(autouse=True)
def _stub_stable_libtorch(monkeypatch):
    try:
        importlib.import_module("vllm._C_stable_libtorch")
    except ImportError:
        monkeypatch.setitem(
            sys.modules,
            "vllm._C_stable_libtorch",
            types.ModuleType("vllm._C_stable_libtorch"),
        )


@pytest.fixture
def base_builds(monkeypatch):
    """Counts upstream TritonAttentionMetadataBuilder.build calls."""
    from vllm.v1.attention.backends import triton_attn

    calls = []
    real = triton_attn.TritonAttentionMetadataBuilder.build

    def counting(self, *a, **kw):
        calls.append(self)
        return real(self, *a, **kw)

    monkeypatch.setattr(triton_attn.TritonAttentionMetadataBuilder, "build", counting)
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv("VLLM_SM70_FLASH_V100_SPEC", raising=False)
    return calls


def _group(cm, seed):
    """`cm` as another cache group of the same step: own block table and
    slot mapping, the same step tensors."""
    g = torch.Generator().manual_seed(seed)
    table = torch.randint(0, 1000, cm.block_table_tensor.shape, generator=g)
    slots = torch.randint(0, 1000, cm.slot_mapping.shape, generator=g)
    return dataclasses.replace(
        cm, block_table_tensor=table.to(torch.int32), slot_mapping=slots
    )


def _step(query_lens, seq_lens, causal=True):
    cm = _cm(query_lens, seq_lens, causal=causal, width=WIDTH)
    return cm, _group(cm, 1)


CASES = [
    pytest.param(SPEC_TOKENS, [L, L, 1, 20], [300, 9, 40, 500], True, id="verify"),
    pytest.param(SPEC_TOKENS, [L] * 4, [900, 30, 41, 12], False, id="dflash"),
    pytest.param(0, [1, 1, 5, 9], [70, 8, 40, 500], True, id="decode"),
]


def _same(a, b):
    assert (a.num_decodes, a.num_decode_tokens, a.num_prefills) == (
        b.num_decodes,
        b.num_decode_tokens,
        b.num_prefills,
    )
    assert (a.decode_rows, a.spec_verify, a.verify_query_len) == (
        b.decode_rows,
        b.spec_verify,
        b.verify_query_len,
    )
    assert torch.equal(a.decode_seq_lens, b.decode_seq_lens)
    assert torch.equal(a.decode_block_table, b.decode_block_table)
    assert torch.equal(a.fv_seq_lens, b.fv_seq_lens)
    assert torch.equal(a.block_table, b.block_table)
    assert torch.equal(a.slot_mapping, b.slot_mapping)
    assert len(a.prefill_groups) == len(b.prefill_groups)
    for ga, gb in zip(a.prefill_groups, b.prefill_groups):
        assert ga.query_len == gb.query_len and ga.num_rows == gb.num_rows
        assert torch.equal(ga.rows, gb.rows)
        assert torch.equal(ga.token_index, gb.token_index)


@requires_vllm
@pytest.mark.parametrize("spec_tokens,query_lens,seq_lens,causal", CASES)
def test_later_group_reuses_and_swaps_its_tables(
    monkeypatch, base_builds, spec_tokens, query_lens, seq_lens, causal
):
    b1 = _builder(monkeypatch, spec_tokens=spec_tokens)
    b2 = _builder(monkeypatch, spec_tokens=spec_tokens)
    cm1, cm2 = _step(query_lens, seq_lens, causal)
    md1 = b1.build(0, cm1)
    md2 = b2.build(0, cm2)
    assert base_builds == [b1]
    assert md2 is not md1
    assert md2.block_table is cm2.block_table_tensor
    assert md2.slot_mapping is cm2.slot_mapping
    # Shared step buffers: the same address whichever builder built.
    assert md2.fv_seq_lens.data_ptr() == md1.fv_seq_lens.data_ptr()
    assert md2.decode_seq_lens.data_ptr() == md1.decode_seq_lens.data_ptr()
    if md1.spec_verify:
        assert md2.decode_block_table.data_ptr() == b2.verify.block_table.data_ptr()
        assert md1.decode_block_table.data_ptr() == b1.verify.block_table.data_ptr()

    # Equal to every group building its own (a new step, switch off).
    monkeypatch.setenv(SWITCH, "0")
    ref1, ref2 = _step(query_lens, seq_lens, causal)
    own1 = b1.build(0, ref1)
    own2 = b2.build(0, ref2)
    assert base_builds == [b1, b1, b2]
    _same(md1, own1)
    _same(md2, own2)
    # The off switch keeps the shared buffers too.
    assert own2.fv_seq_lens.data_ptr() == own1.fv_seq_lens.data_ptr()
    assert own2.decode_seq_lens.data_ptr() == own1.decode_seq_lens.data_ptr()


@requires_vllm
def test_new_step_builds_again(monkeypatch, base_builds):
    b1 = _builder(monkeypatch)
    b2 = _builder(monkeypatch)
    cm1, cm2 = _step([L, L], [300, 9])
    b1.build(0, cm1)
    b2.build(0, cm2)
    # Fresh step tensors, even with equal values and shapes.
    cm3, cm4 = _step([L, L], [300, 9])
    md = b2.build(0, cm4)
    assert base_builds == [b1, b2]
    assert md.block_table is cm4.block_table_tensor
    b1.build(0, cm3)
    assert base_builds == [b1, b2]  # cm3 is the same step as cm4


@requires_vllm
def test_other_spec_class_or_causal_does_not_reuse(monkeypatch, base_builds):
    from vllm_sm70.attention.flash_v100.metadata import FlashAttnV100MetadataBuilder

    class Other(FlashAttnV100MetadataBuilder):
        pass

    b1 = _builder(monkeypatch)
    b2 = _builder(monkeypatch, heads=(12, 4))  # another kv_cache_spec
    b3 = _builder(monkeypatch)
    b3.__class__ = Other
    cm1, cm2 = _step([L, L], [300, 9])
    b1.build(0, cm1)
    b2.build(0, cm2)
    b3.build(0, _group(cm1, 2))
    assert base_builds == [b1, b2, b3]
    # Another slot-mapping length (another token count) does not reuse.
    b4 = _builder(monkeypatch)
    short = dataclasses.replace(cm2, slot_mapping=cm2.slot_mapping[:-1])
    b4.build(0, short)
    assert base_builds == [b1, b2, b3, b4]


@requires_vllm
def test_kill_switch_builds_every_group(monkeypatch, base_builds):
    monkeypatch.setenv(SWITCH, "0")
    b1 = _builder(monkeypatch)
    b2 = _builder(monkeypatch)
    cm1, cm2 = _step([L, L], [300, 9])
    b1.build(0, cm1)
    b2.build(0, cm2)
    assert base_builds == [b1, b2]


@requires_vllm
def test_capture_flag_stays_on_its_own_object(monkeypatch, base_builds):
    b1 = _builder(monkeypatch)
    b2 = _builder(monkeypatch)
    cm1, cm2 = _step([L] * 3, [L] * 3)
    cap1 = b1.build_for_cudagraph_capture(cm1)
    cap2 = b2.build_for_cudagraph_capture(cm2)
    assert base_builds == [b1]
    assert cap1.cudagraph_capture and cap2.cudagraph_capture
    assert cap2.decode_seq_lens.tolist() == list(range(1, L + 1)) * 3
    assert cap2.decode_seq_lens.data_ptr() == cap1.decode_seq_lens.data_ptr()
    # The metadata later groups of the step copy is not marked.
    md = b2.build(0, _group(cm1, 3))
    assert not md.cudagraph_capture and base_builds == [b1]
