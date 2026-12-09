# SPDX-License-Identifier: Apache-2.0
"""Tests for the SM70 Qwen4 model (vllm_sm70/models/qwen4_sm70/model.py,
qsa_layer.py) on a tiny config, CPU only.

Each check runs qwen4_tiny.py in its own process: the registered class
builds at fp16 with no bf16 weights, and the QSA layer's paged prefill and
decode steps match a dense oracle (torch reference ops).
"""

import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
# vLLM requires both, so where vLLM imports these must too: fail, not skip.
import torchvision  # noqa: F401  (vLLM's Qwen4Exp module imports it)
import transformers

assert hasattr(transformers, "Qwen4ExpConfig"), "transformers has no Qwen4ExpConfig"

SCRIPT = pathlib.Path(__file__).resolve().parent / "qwen4_tiny.py"


def _run(*args: str) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0 and proc.stdout.strip().endswith("OK"), (
        proc.stdout[-2000:] + proc.stderr[-4000:]
    )


def test_tiny_model_builds_in_fp16_without_bf16_weights():
    _run("params")


def test_gguf_model_builds_the_ngram_table_stand_in():
    _run("gguf_table")


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("budget", ["8", "64"])  # 2 blocks; every block
def test_qsa_layer_prefill_and_decode_match_dense_oracle(dtype, budget):
    _run("layer_forward", dtype, budget)


@pytest.mark.parametrize(
    ("ops", "switch", "want"),
    [
        (["none"], None, ["all"]),
        (["none", "+rotary_embedding"], None, ["all", "+rotary_embedding"]),
        (["all"], None, ["all"]),
        (["none"], "0", ["none"]),
    ],
)
def test_custom_ops_are_switched_on(monkeypatch, ops, switch, want):
    from types import SimpleNamespace

    from vllm_sm70.models.qwen4_sm70.model import use_custom_ops

    if switch is None:
        monkeypatch.delenv("VLLM_SM70_QWEN4_CUSTOM_OPS", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_QWEN4_CUSTOM_OPS", switch)
    cc = SimpleNamespace(custom_ops=list(ops))
    assert use_custom_ops(cc) is (want != ops)
    assert cc.custom_ops == want
