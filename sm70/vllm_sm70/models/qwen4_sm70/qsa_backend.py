# SPDX-License-Identifier: Apache-2.0
"""Attention backend of the Qwen4 QSA layers: vLLM's Triton backend whose
metadata also carries each request's rows and context length, read on the
host once per step (``spans``). The QSA layer uses them to send each request
to SDPA or to the sparse-attention kernel without a GPU->host copy.
VLLM_SM70_QWEN4_QSA_ROUTE_ROWS=0 keeps the plain Triton backend.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import pairwise
from typing import NamedTuple

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionMetadata,
    TritonAttentionMetadataBuilder,
)

__all__ = [
    "Qwen4QSABackend",
    "Qwen4QSAMetadata",
    "Qwen4QSAMetadataBuilder",
    "Span",
    "request_spans",
    "with_spans",
]


class Span(NamedTuple):
    """One request's query rows [start, start + rows) of the batch, and its
    context length ``keys`` (-1 when the host does not know it)."""

    req: int
    start: int
    rows: int
    keys: int


@dataclass
class Qwen4QSAMetadata(TritonAttentionMetadata):
    # One Span per request with rows, in row order; None: not known.
    spans: tuple[Span, ...] | None = None


def request_spans(cm: CommonAttentionMetadata) -> tuple[Span, ...]:
    """Spans of ``cm`` from its host copies. ``keys`` comes from
    seq_lens_cpu_upper_bound: exact for prefill rows, an upper bound for
    async speculative-decode rows."""
    starts = cm.query_start_loc_cpu[: cm.num_reqs + 1].tolist()
    upper = cm.seq_lens_cpu_upper_bound
    keys = upper[: cm.num_reqs].tolist() if upper is not None else None
    return tuple(
        Span(r, a, b - a, -1 if keys is None else int(keys[r]))
        for r, (a, b) in enumerate(pairwise(starts))
        if b > a
    )


def with_spans(
    base: TritonAttentionMetadata, cm: CommonAttentionMetadata
) -> Qwen4QSAMetadata:
    """``base`` with the spans of ``cm``."""
    return Qwen4QSAMetadata(
        **{f.name: getattr(base, f.name) for f in fields(TritonAttentionMetadata)},
        spans=request_spans(cm),
    )


class Qwen4QSAMetadataBuilder(TritonAttentionMetadataBuilder):
    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4QSAMetadata:
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)
        return with_spans(base, common_attn_metadata)


class Qwen4QSABackend(TritonAttentionBackend):
    @staticmethod
    def get_builder_cls() -> type[Qwen4QSAMetadataBuilder]:
        return Qwen4QSAMetadataBuilder
