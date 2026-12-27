# SPDX-License-Identifier: Apache-2.0
"""Tests for the SM70 Qwen4 model (vllm_sm70/models/qwen4_sm70/model.py,
qsa_layer.py, mtp.py) on a tiny config, CPU only.

Each check runs qwen4_tiny.py in its own process: the registered class
builds at fp16 with no bf16 weights, the QSA layer's paged prefill and
decode steps match a dense oracle (torch reference ops), and the MTP draft
builds, loads and runs a step, and the DFlash taps return the
attention input of the chosen layers. Mixed steps (prompt chunks next to
decoding requests) route each request's rows and match the oracle too.
"""

import os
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


def _run(*args: str, env: dict[str, str] | None = None) -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=None if env is None else {**os.environ, **env},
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
@pytest.mark.parametrize("kind", ["text", "image"])  # 1D or MRoPE positions
def test_qsa_layer_prefill_and_decode_match_dense_oracle(dtype, budget, kind):
    _run("layer_forward", dtype, budget, kind)


@pytest.mark.parametrize("cache", ["auto", "nvfp4"])
def test_qsa_layer_attention_is_one_eager_break_under_graph_capture(cache):
    _run("layer_forward", "float32", "8", "text", cache, "break")


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("cache", ["nvfp4", "nvfp4-index"])
def test_qsa_layer_with_nvfp4_cache_matches_oracle_on_rounded_kv(dtype, cache):
    """The packed cache gives the dense oracle's output on K and V (and,
    with nvfp4-index, raw indexer keys) rounded through NVFP4."""
    _run("layer_forward", dtype, "8", "text", cache)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("cache", ["auto", "nvfp4"])
def test_qsa_layer_mixed_steps_route_rows_and_match_oracle(dtype, cache):
    """Prompt chunks take SDPA without host reads, decode-sized requests
    the sparse op, and every request matches the dense oracle."""
    _run("layer_mixed", dtype, cache, "on")


@pytest.mark.parametrize("cache", ["auto", "nvfp4"])
def test_qsa_layer_mixed_steps_whole_batch_when_route_switched_off(cache):
    _run("layer_mixed", "float32", cache, "off")


@pytest.mark.parametrize("switch", ["1", "0"])
def test_nvfp4_cache_spec_counts_packed_rows_unless_switched_off(switch):
    _run("kv_spec", env={"VLLM_SM70_QWEN4_KV_NVFP4": switch})


def test_mtp_draft_config_and_pickled_override():
    _run("mtp_config")


def test_mtp_draft_of_a_gguf_target_reads_its_config_folder_and_file():
    _run("mtp_gguf_paths")


def test_mtp_draft_of_a_gguf_target_reads_a_separate_mtp_file():
    _run("mtp_gguf_separate_file")


def test_mtp_draft_loads_its_layer_and_runs_a_step():
    _run("mtp_load_and_step")


def test_mtp_switch_off_refuses_speculative_decoding():
    _run("mtp_switch_off", env={"VLLM_SM70_QWEN4_MTP": "0"})


def test_dflash_target_returns_the_attention_input_of_each_aux_layer():
    _run("dflash_taps")


def test_dflash_draft_of_a_gguf_target_keeps_its_own_config():
    pytest.importorskip("vllm_gguf_plugin")
    _run("dflash_gguf_target", env={"VLLM_PLUGINS": "sm70,gguf"})


def test_dflash_switch_off_refuses_dflash():
    _run("dflash_switch_off", env={"VLLM_SM70_QWEN4_DFLASH": "0"})


def test_dflash_draft_of_qwen4_reads_layers_after_its_target_ids():
    """The Qwen4 DFlash2 draft's target_layer_ids reach the target as the
    next layer's ids (vLLM's convention; dflash.py taps that layer's input)."""
    import json
    from types import SimpleNamespace

    from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
        get_eagle3_aux_layers_from_config,
    )

    data = SCRIPT.parent / "data" / "qwen4_35b_a3b" / "dflash2_config.json"
    hf = SimpleNamespace(**json.loads(data.read_text()))
    spec = SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf))
    assert get_eagle3_aux_layers_from_config(spec) == (20, 24, 28, 32, 36)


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
