# SPDX-License-Identifier: Apache-2.0
"""The Qwen4 n-gram table kept as raw GGUF Q5_1 blocks.

The table (`per_layer_token_embd`) is far larger than the model. It stays in
its GGUF bytes, memory-mapped from the file, and only the rows a batch needs
are dequantized. The op `ngram_q51_gather` of qwen4_sm70/reference.py takes
the n-gram row ids that vLLM's `Qwen4ExpNGramEmbedding.compute_ngram_ids`
makes and returns fp16 rows; this module holds its torch reference. The
table can live on the GPU or on the host.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

BLOCK, BLOCK_BYTES = 32, 24  # one Q5_1 block: 32 values in 24 bytes
TABLE_NAME = "per_layer_token_embd.weight"


@dataclass
class NGramTable:
    """Raw Q5_1 rows: uint8 [rows, row_bytes], usually a file memory map."""

    data: torch.Tensor
    row_dim: int

    @classmethod
    def from_gguf(cls, paths: list[str]) -> NGramTable | None:
        """The table from whichever GGUF file holds it, memory-mapped."""
        import gguf

        q51 = gguf.GGMLQuantizationType.Q5_1
        for path in paths:
            reader = gguf.GGUFReader(path, "c")
            for t in reader.tensors:
                if t.name != TABLE_NAME:
                    continue
                if t.tensor_type != q51:
                    raise ValueError(
                        f"{path}: {TABLE_NAME} is {t.tensor_type.name}; "
                        "only Q5_1 is supported"
                    )
                arr = np.asarray(t.data)  # a view of the memory map
                return cls(torch.from_numpy(arr), int(t.shape[0]))
        return None


def dequant_q51_rows(rows: torch.Tensor) -> torch.Tensor:
    """fp16 values of Q5_1 rows: uint8 [..., n_blocks * 24] -> [..., n_blocks * 32].

    Each block: fp16 scale d, fp16 min m, 32 high bits qh, 16 bytes of
    nibbles; value j = d * (nibble_j | high_bit_j << 4) + m. Values 0-15 use
    the low nibbles, 16-31 the high nibbles.
    """
    lead = rows.shape[:-1]
    b = rows.reshape(*lead, -1, BLOCK_BYTES)
    d = b[..., 0:2].contiguous().view(torch.float16).float()
    m = b[..., 2:4].contiguous().view(torch.float16).float()
    qh = b[..., 4:8].to(torch.int64)
    qh = qh[..., 0] | qh[..., 1] << 8 | qh[..., 2] << 16 | qh[..., 3] << 24
    qs = b[..., 8:24].to(torch.int64)
    nib = torch.cat([qs & 0xF, qs >> 4], dim=-1)  # [..., blocks, 32]
    bit = (qh.unsqueeze(-1) >> torch.arange(BLOCK, device=rows.device)) & 1
    q = (nib | bit << 4).float()
    out = q * d + m
    return out.reshape(*lead, -1).to(torch.float16)


def ngram_q51_gather_ref(table: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    """Rows `row_ids` (any shape, int) of the Q5_1 table, as fp16 [..., row_dim].

    The gather runs where `table` lives; the result moves to `row_ids`'s
    device, so only the picked rows cross to the GPU.
    """
    picked = table.index_select(0, row_ids.reshape(-1).to(table.device, torch.long))
    picked = picked.to(row_ids.device, non_blocking=True)
    return dequant_q51_rows(picked).reshape(*row_ids.shape, -1)
