# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the SM70 GDN backend (vllm_sm70/gdn/backend.py).

What: the lean `update_block_table` returns the same metadata as upstream's,
  field by field, for spec decode with and without padding rows, non-spec
  decode, prefill batches and prefix caching, with and without FULL CUDA
  graph buffers; staged state indices are views of the builder's own
  persistent buffers; padding rows hold NULL_BLOCK_ID even when the fill is
  skipped; VLLM_SM70_GDN_LEAN_BLOCK_TABLE=0 calls upstream's method; the
  Qwen GDN layer subclass returns the SM70 backend and builder.
Needs vLLM's Python source; no GPU, no built _sm70_C.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
gdn = pytest.importorskip("vllm.v1.attention.backends.gdn_attn")

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

BLOCK = 16
NUM_SPEC = 2
SWITCH = "VLLM_SM70_GDN_LEAN_BLOCK_TABLE"
FIELDS = [f.name for f in dataclasses.fields(gdn.GDNAttentionMetadata)]
INDEX_FIELDS = (
    "spec_state_indices_tensor",
    "non_spec_state_indices_tensor",
    "prefill_state_indices",
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as q
    import vllm.utils.torch_utils as tu
    import vllm.v1.attention.backends.utils as bu

    for mod in (tu, bu):  # no pinned memory without an accelerator
        monkeypatch.setattr(mod, "PIN_MEMORY", False)
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setattr(q, "_resolve_gdn_prefill_backend", lambda c: ("", "triton"))


def _config(num_spec: int, full_graph: bool, prefix_caching: bool):
    from vllm.config import CacheConfig
    from vllm.config.compilation import CUDAGraphMode

    mode = CUDAGraphMode.FULL_AND_PIECEWISE if full_graph else CUDAGraphMode.NONE
    spec = (
        SimpleNamespace(
            num_speculative_tokens=num_spec,
            enable_adaptive_verification=False,
            max_num_new_slots_for_drafting=0,
        )
        if num_spec
        else None
    )
    return SimpleNamespace(
        cache_config=CacheConfig(
            block_size=BLOCK, enable_prefix_caching=prefix_caching
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=64),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1, tensor_parallel_size=1
        ),
        model_config=SimpleNamespace(max_model_len=4096, enforce_eager=False),
        compilation_config=SimpleNamespace(
            cudagraph_mode=mode,
            max_cudagraph_capture_size=32,
            static_forward_context={},
        ),
        speculative_config=spec,
        num_speculative_tokens=num_spec,
        additional_config={},
        kv_transfer_config=None,
    )


def _builder(cls, num_spec, full_graph, prefix_caching=False):
    from vllm.v1.kv_cache_interface import MambaSpec

    spec = MambaSpec(block_size=BLOCK, shapes=((16, 64),), dtypes=(torch.float16,))
    cfg = _config(num_spec, full_graph, prefix_caching)
    return cls(spec, ["layer.0"], cfg, torch.device("cpu"))


def _common(seq_lens, query_lens, width, base=1):
    from vllm.v1.attention.backend import CommonAttentionMetadata

    qsl = torch.tensor([0, *torch.tensor(query_lens).cumsum(0).tolist()])
    qsl = qsl.to(torch.int32)
    seq = torch.tensor(seq_lens, dtype=torch.int32)
    n = len(seq_lens)
    table = base + torch.arange(n * width, dtype=torch.int32).view(n, width)
    return CommonAttentionMetadata(
        query_start_loc=qsl.clone(),
        query_start_loc_cpu=qsl,
        seq_lens=seq,
        num_reqs=n,
        num_actual_tokens=int(qsl[-1]),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=table,
        slot_mapping=torch.zeros(int(qsl[-1]), dtype=torch.int64),
        seq_lens_cpu_upper_bound=seq.clone(),
        is_prefilling=torch.tensor([s == q for s, q in zip(seq_lens, query_lens)]),
    )


# (seq_lens, query_lens, draft tokens or None)
CASES = {
    "spec_decode": ([50, 30], [3, 3], [2, 2]),
    "spec_decode_padded": ([50, 30, 16, 16], [3, 3, 0, 0], [2, 2, -1, -1]),
    "non_spec_decode": ([40, 30, 20], [1, 1, 1], None),
    "non_spec_decode_padded": ([40, 30, 0], [1, 1, 0], None),
    "prefill_and_decode": ([40, 100], [1, 50], None),
    "prefill_and_spec": ([100, 65, 20], [50, 1, 3], [-1, -1, 2]),
}


def _build(builder, case, table=None):
    seq_lens, query_lens, drafts = case
    width = 12
    common = _common(seq_lens, query_lens, width)
    if table is not None:
        common = common.replace(block_table_tensor=table)
    kwargs = {}
    if drafts is not None:
        kwargs["num_decode_draft_tokens_cpu"] = torch.tensor(drafts, dtype=torch.int32)
        kwargs["num_accepted_tokens"] = torch.ones(len(drafts), dtype=torch.int32)
    return builder.build(0, common, **kwargs), common


def _assert_same(actual, expected):
    for name in FIELDS:
        a, e = getattr(actual, name), getattr(expected, name)
        if isinstance(e, torch.Tensor):
            assert isinstance(a, torch.Tensor), name
            torch.testing.assert_close(a, e, msg=name)
            assert a.data_ptr() == e.data_ptr() or name in INDEX_FIELDS, name
        else:
            assert a is e or a == e, name


def _aligned(builder, common):
    from vllm.v1.attention.backends.utils import mamba_get_block_table_tensor

    return mamba_get_block_table_tensor(
        common.block_table_tensor,
        common.seq_lens,
        builder.kv_cache_spec,
        True,
        builder.num_speculative_blocks,
    )


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("full_graph", [False, True])
@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_lean_matches_upstream(case, full_graph, prefix_caching):
    from vllm_sm70.gdn.backend import Sm70GDNAttentionMetadataBuilder as Lean

    num_spec = NUM_SPEC if case[2] is not None else 0
    src = _builder(gdn.GDNAttentionMetadataBuilder, num_spec, full_graph)
    ref = _builder(gdn.GDNAttentionMetadataBuilder, num_spec, full_graph)
    lean = _builder(Lean, num_spec, full_graph)
    for b in (src, ref, lean):
        b.vllm_config.cache_config.enable_prefix_caching = prefix_caching
    source, common = _build(src, case)
    # Another group: a different block table.
    other = common.block_table_tensor + 100
    if prefix_caching:
        aligned = _aligned(ref, common.replace(block_table_tensor=other))
        ref.mamba_aligned_state_indices = lean.mamba_aligned_state_indices = aligned
    table = aligned if prefix_caching else other
    # Garbage in the persistent buffers, so a skipped fill would show.
    for b in (ref, lean):
        b.spec_state_indices_tensor.fill_(77)
        b.non_spec_state_indices_tensor.fill_(77)
    before = {f: getattr(source, f) for f in FIELDS}
    for _ in range(3):  # later calls may skip the padding fill
        expected = ref.update_block_table(source, other, common.slot_mapping)
        actual = lean.update_block_table(source, other, common.slot_mapping)
        assert type(actual) is gdn.GDNAttentionMetadata and actual is not source
        _assert_same(actual, expected)
        for f in ("spec_state_indices_tensor", "non_spec_state_indices_tensor"):
            a, e = getattr(actual, f), getattr(expected, f)
            if e is None:
                continue
            # Views of the same persistent buffer, at the same offset and size.
            if e.untyped_storage().data_ptr() == getattr(ref, f).data_ptr():
                assert a.untyped_storage().data_ptr() == getattr(lean, f).data_ptr()
                assert a.data_ptr() == getattr(lean, f).data_ptr()
                assert a.shape == e.shape and a.stride() == e.stride()
            elif e.untyped_storage().data_ptr() == table.data_ptr():
                assert a.data_ptr() == e.data_ptr()  # same view of the table
    # The source group's metadata is untouched.
    for f in FIELDS:
        assert getattr(source, f) is before[f]


def test_padding_refilled_when_batch_shrinks():
    from vllm_sm70.gdn.backend import Sm70GDNAttentionMetadataBuilder as Lean

    src = _builder(gdn.GDNAttentionMetadataBuilder, NUM_SPEC, True)
    lean = _builder(Lean, NUM_SPEC, True)
    full, common = _build(src, ([50, 30, 20, 10], [3, 3, 3, 3], [2, 2, 2, 2]))
    other = common.block_table_tensor + 100
    meta = lean.update_block_table(full, other, common.slot_mapping)
    assert (meta.spec_state_indices_tensor != NULL_BLOCK_ID).all()
    src2 = _builder(gdn.GDNAttentionMetadataBuilder, NUM_SPEC, True)
    padded, common2 = _build(src2, ([50, 30, 16, 16], [3, 3, 0, 0], [2, 2, -1, -1]))
    meta = lean.update_block_table(padded, other, common2.slot_mapping)
    assert (meta.spec_state_indices_tensor[2:] == NULL_BLOCK_ID).all()
    torch.testing.assert_close(meta.spec_state_indices_tensor[:2], other[:2, :3])
    # build() writes the buffers, so it forgets the known NULL rows.
    lean.update_block_table(padded, other, common2.slot_mapping)
    assert lean._spec_null == (2, 4)
    _build(lean, ([50, 30, 20, 10], [3, 3, 3, 3], [2, 2, 2, 2]))
    assert lean._spec_null == (0, 0)


def test_kill_switch_calls_upstream(monkeypatch):
    from vllm_sm70.gdn.backend import Sm70GDNAttentionMetadataBuilder as Lean

    src = _builder(gdn.GDNAttentionMetadataBuilder, NUM_SPEC, True)
    lean = _builder(Lean, NUM_SPEC, True)
    source, common = _build(src, CASES["spec_decode_padded"])
    calls = []
    up = gdn.GDNAttentionMetadataBuilder.update_block_table

    def spy(self, *args):
        calls.append(args)
        return up(self, *args)

    monkeypatch.setattr(gdn.GDNAttentionMetadataBuilder, "update_block_table", spy)
    lean.update_block_table(source, common.block_table_tensor, common.slot_mapping)
    assert not calls
    monkeypatch.setenv(SWITCH, "0")
    lean.update_block_table(source, common.block_table_tensor, common.slot_mapping)
    assert len(calls) == 1
    assert lean._spec_null == (0, 0)


def test_metadata_shallow_copy_is_replace():
    """The shallow copy relies on a plain dataclass with no __post_init__."""
    cls = gdn.GDNAttentionMetadata
    assert not hasattr(cls, "__post_init__")
    assert "__slots__" not in cls.__dict__
    assert all(f.init for f in dataclasses.fields(cls))


def test_builder_supports_group_reuse_like_upstream():
    from vllm_sm70.gdn.backend import Sm70GDNAttentionMetadataBuilder as Lean

    lean = _builder(Lean, NUM_SPEC, True)
    # CPU: like upstream, no group reuse.
    assert lean.supports_update_block_table is False
    assert lean.__class__.__mro__[1] is gdn.GDNAttentionMetadataBuilder


def test_layer_returns_sm70_backend(monkeypatch, gdn_stub):
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as up

    from vllm_sm70.gdn import layer
    from vllm_sm70.gdn.backend import (
        Sm70GDNAttentionBackend,
        Sm70GDNAttentionMetadataBuilder,
    )

    monkeypatch.setattr(layer, "_layer_class", None)
    monkeypatch.setattr(layer, "kernels", gdn_stub)
    monkeypatch.delitem(op_registry_oot, "QwenGatedDeltaNetAttention", raising=False)
    try:
        cls = layer.register_qwen_gdn_layer()
        obj = up.QwenGatedDeltaNetAttention.__new__(up.QwenGatedDeltaNetAttention)
        assert type(obj) is cls
        backend = obj.get_attn_backend()
        assert backend is Sm70GDNAttentionBackend
        assert issubclass(backend, gdn.GDNAttentionBackend)
        assert backend.get_name() == gdn.GDNAttentionBackend.get_name()
        assert backend.is_ssm()
        assert backend.get_builder_cls() is Sm70GDNAttentionMetadataBuilder
        # Another backend (e.g. a registry override) is kept.
        monkeypatch.setattr(
            up.QwenGatedDeltaNetAttention, "get_attn_backend", lambda self: int
        )
        assert obj.get_attn_backend() is int
    finally:
        op_registry_oot.pop("QwenGatedDeltaNetAttention", None)
