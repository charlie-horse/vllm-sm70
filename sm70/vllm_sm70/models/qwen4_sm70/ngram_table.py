# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram (PLE) table of a GGUF checkpoint, read in place.

``Qwen4Sm70NGramTable`` stands in for upstream's PLE embedding module
(UP models/qwen4_exp/common/ngram_embedding.py:61) when the model loads from
GGUF. It allocates no table: ``attach_ngram_tables`` hands it the Q5_1 rows
memory-mapped from the GGUF file, and a lookup is
``reference.ngram_q51_gather``. Tensor parallelism 1 only.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterable

import torch
from torch import nn

from . import reference as ops

__all__ = ["Qwen4Sm70NGramTable", "attach_ngram_tables", "gguf_files"]


class Qwen4Sm70NGramTable(nn.Module):
    supports_prefetch = False

    def __init__(self, num_embeddings: int, embedding_dim: int, **kwargs) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        # Read by upstream's Qwen4ExpNGramEmbedding.load_weights.
        self.org_vocab_size = self.num_embeddings
        self.embedding_dim = int(embedding_dim)
        self.table: torch.Tensor | None = None
        # Read by upstream's start-up log line only.
        self.register_buffer(
            "weight", torch.empty(0, dtype=kwargs.get("params_dtype")), persistent=False
        )

    def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        if self.table is None:
            raise RuntimeError("Qwen4 n-gram table was not attached")
        rows = ops.ngram_q51_gather(self.table, ngram_ids)
        return rows.to(ngram_ids.device, non_blocking=True)

    def dequantize(
        self, embeddings: torch.Tensor, output_dtype: torch.dtype
    ) -> torch.Tensor:
        return embeddings.to(output_dtype)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Table rows from a checkpoint are dropped: the table is attached."""
        return {name for name, _ in weights}


def gguf_files(model_path: str) -> list[str]:
    """Every ``.gguf`` file of the checkpoint (a file or its directory)."""
    path = pathlib.Path(model_path)
    folder = path if path.is_dir() else path.parent
    return sorted(str(p) for p in folder.glob("*.gguf"))


def attach_ngram_tables(model: nn.Module, model_path: str) -> int:
    """Give every Qwen4Sm70NGramTable in ``model`` the GGUF table; returns
    how many. Raises when the model has one and the files have no table."""
    tables = [m for m in model.modules() if isinstance(m, Qwen4Sm70NGramTable)]
    if not tables:
        return 0
    from vllm_sm70.models.qwen4_gguf.ngram_q51 import NGramTable

    found = NGramTable.from_gguf(gguf_files(model_path))
    if found is None:
        raise ValueError(f"no Q5_1 n-gram table in the GGUF files of {model_path}")
    for module in tables:
        if found.row_dim != module.embedding_dim:
            raise ValueError(
                f"GGUF n-gram rows hold {found.row_dim} values, "
                f"the model needs {module.embedding_dim}"
            )
        module.table = found.data
    return len(tables)
