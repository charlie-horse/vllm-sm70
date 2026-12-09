# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram (PLE) table of a GGUF checkpoint, read in place.

``Qwen4Sm70NGramTable`` stands in for upstream's PLE embedding module
(UP models/qwen4_exp/common/ngram_embedding.py:61) when the model loads from
GGUF. It allocates no table: ``attach_ngram_tables`` hands it the Q5_1 rows
of the GGUF file, and a lookup is ``reference.ngram_q51_gather``. With a GPU
the rows are copied once into pinned shared host memory, one copy that the
tensor-parallel ranks of a node share, and the module holds a CUDA view of
it: the gather kernel reads rows over PCIe, with no host sync, so a CUDA
graph can capture it. Otherwise, or with VLLM_SM70_QWEN4_NGRAM_PIN=0, the
module holds the memory map and rows are gathered on the CPU.
"""

from __future__ import annotations

import logging
import pathlib
from collections.abc import Iterable

import torch
from torch import nn

from . import reference as ops

__all__ = ["Qwen4Sm70NGramTable", "attach_ngram_tables", "gguf_files", "pin_shared"]

logger = logging.getLogger("vllm.sm70")


class Qwen4Sm70NGramTable(nn.Module):
    supports_prefetch = False

    def __init__(self, num_embeddings: int, embedding_dim: int, **kwargs) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        # Read by upstream's Qwen4ExpNGramEmbedding.load_weights.
        self.org_vocab_size = self.num_embeddings
        self.embedding_dim = int(embedding_dim)
        self.table: torch.Tensor | None = None
        self.host_table: torch.Tensor | None = None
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
    table = host = found.data
    if _want_pinned():
        table, host = pin_shared(host)
    for module in tables:
        module.table = table
        module.host_table = host  # keeps the memory behind `table` alive
    return len(tables)


def _want_pinned() -> bool:
    from vllm_sm70 import envs

    return torch.cuda.is_available() and envs.VLLM_SM70_QWEN4_NGRAM_PIN


def pin_shared(data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``data`` copied into pinned /dev/shm memory that every rank of the
    tensor-parallel group maps (rank 0 fills it), as (CUDA view, host
    tensor) of ``data``'s shape. Collective."""
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.common.engram import DPSharedEngramStorage

    group = get_tp_group()
    host, gpu = DPSharedEngramStorage.share_shm_table(data.numel(), group)
    if group.rank_in_group == 0:
        host.copy_(data.reshape(-1))
    torch.distributed.barrier(group=group.cpu_group)
    logger.info(
        "vllm_sm70: Qwen4 n-gram table pinned in shared host memory (%.1f GiB)",
        data.numel() / 2**30,
    )
    return gpu.view(data.shape), host.view(data.shape)
