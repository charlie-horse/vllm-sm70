# SPDX-License-Identifier: Apache-2.0
"""Tests for the GGUF n-gram table stand-in
(vllm_sm70/models/qwen4_sm70/ngram_table.py), CPU only: a Q5_1 table written
to a GGUF file is attached memory-mapped and looked up row by row.
"""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
gguf = pytest.importorskip("gguf")

from vllm_sm70.models.qwen4_gguf import ngram_q51
from vllm_sm70.models.qwen4_sm70.ngram_table import (
    Qwen4Sm70NGramTable,
    attach_ngram_tables,
)

Q51 = gguf.GGMLQuantizationType.Q5_1
ROWS, DIM = 40, 64


def _write(path, table: np.ndarray | None) -> None:
    w = gguf.GGUFWriter(str(path), "qwen4exp")
    w.add_tensor("token_embd.weight", np.ones((4, DIM), dtype=np.float32))
    if table is not None:
        w.add_tensor(
            ngram_q51.TABLE_NAME, gguf.quants.quantize(table, Q51), raw_dtype=Q51
        )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _model():
    model = torch.nn.Module()
    model.ple = Qwen4Sm70NGramTable(ROWS, DIM, params_dtype=torch.float16)
    return model


def test_attached_table_gives_dequantized_rows(tmp_path):
    table = np.random.default_rng(0).standard_normal((ROWS, DIM)).astype(np.float32)
    _write(tmp_path / "m-00001-of-00002.gguf", None)
    _write(tmp_path / "m-00002-of-00002.gguf", table)
    model = _model()
    assert model.ple.weight.numel() == 0  # no table is allocated
    assert attach_ngram_tables(model, str(tmp_path / "m-00001-of-00002.gguf")) == 1
    ids = torch.tensor([[0, 39, 7], [7, 3, 12]])
    got = model.ple(ids)
    raw = gguf.quants.quantize(table, Q51)
    want = gguf.quants.dequantize(raw, Q51)[ids.reshape(-1).numpy()].reshape(2, 3, DIM)
    assert got.dtype == torch.float16 and got.shape == (2, 3, DIM)
    torch.testing.assert_close(got.float(), torch.from_numpy(want).half().float())
    assert model.ple.dequantize(got, torch.float32).dtype == torch.float32
    assert model.ple.load_weights([("weight", torch.zeros(1))]) == {"weight"}


def test_missing_table_raises(tmp_path):
    _write(tmp_path / "m.gguf", None)
    model = _model()
    with pytest.raises(ValueError, match="no Q5_1"):
        attach_ngram_tables(model, str(tmp_path))
    with pytest.raises(RuntimeError, match="not attached"):
        model.ple(torch.zeros(1, dtype=torch.long))


def test_no_stand_in_needs_no_files():
    assert attach_ngram_tables(torch.nn.Module(), "/nonexistent") == 0
