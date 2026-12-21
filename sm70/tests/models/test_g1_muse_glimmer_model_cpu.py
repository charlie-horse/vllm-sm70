# SPDX-License-Identifier: Apache-2.0
"""Tests for the SM70 Muse Glimmer model (vllm_sm70/models/muse_glimmer_sm70/)
on a tiny config, CPU only, against transformers' MuseGlimmer.

Each check runs glimmer_tiny.py in its own process: the class builds at
fp16 with a capped RoPE cache, text logits and image features match
transformers, FP16 overflows and residual-stream overflows are refused,
interior shifts leave the logits as they are, Meta's quantized embedding
and vision weights load as dense FP16, and the 1.5 vision position layout
and video limits hold.
"""

import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
import transformers  # noqa: E402

assert hasattr(transformers, "MuseGlimmerConfig"), "transformers has no MuseGlimmerConfig"

SCRIPT = pathlib.Path(__file__).resolve().parent / "glimmer_tiny.py"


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


def test_tiny_model_builds_in_fp16_with_capped_rope():
    _run("params")


@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize(
    "arch", ["MuseGlimmerSm70ForConditionalGeneration", "MuseGlimmerForConditionalGeneration"]
)
def test_text_logits_match_transformers(dtype, arch):
    _run("hf_parity", dtype, arch)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_image_features_match_transformers(dtype):
    _run("vision_parity", dtype)


def test_fp16_overflow_is_refused():
    _run("bf16_overflow")


def test_residual_stream_past_fp16_is_refused():
    _run("residual_bound")


def test_interior_shift_keeps_logits():
    _run("interior_shift", "float16")


def test_stock_quantized_embedding_and_vision_load_dense():
    _run("stock_package")


def test_ij_position_layout():
    _run("ij_positions")


def test_video_compression_is_refused():
    _run("video_ratio")
