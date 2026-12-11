# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 image input on CPU: the processor registration
(vllm_sm70/models/qwen4_sm70/processing.py) and the vision tower loaded from
an mmproj GGUF through the Qwen4 GGUF adapter.

The model checks run qwen4_vision_tiny.py in their own process: a tiny
random vision tower loads in full, matches transformers' Qwen3-VL vision
model at fp32 and fp16, and vLLM's processor expands an image prompt.
"""

import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
gguf = pytest.importorskip("gguf")
# vLLM requires both, so where vLLM imports these must too: fail, not skip.
import torchvision  # noqa: F401  (vLLM's Qwen4Exp module imports it)
import transformers

assert hasattr(transformers, "Qwen4ExpConfig"), "transformers has no Qwen4ExpConfig"

from vllm_sm70.models.qwen4_sm70 import configs, processing

SCRIPT = pathlib.Path(__file__).resolve().parent / "qwen4_vision_tiny.py"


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


@pytest.mark.parametrize("storage", ["f16", "bf16"])
def test_vision_weights_load_from_mmproj_unquantized_in_fp16(storage):
    _run("load", storage)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_vision_forward_matches_transformers(dtype):
    _run("forward", dtype)


@pytest.mark.parametrize("switch", ["on", "off"])
def test_processor_loads_without_video_preprocessor_config(switch):
    _run("processor", switch)


@pytest.fixture
def auto_maps():
    """transformers' AutoConfig and AutoVideoProcessor extras, restored after."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    from transformers.models.auto.video_processing_auto import (
        VIDEO_PROCESSOR_MAPPING,
    )

    saved = (
        dict(CONFIG_MAPPING._extra_content),
        dict(VIDEO_PROCESSOR_MAPPING._extra_content),
    )
    CONFIG_MAPPING._extra_content.pop("qwen4_moe", None)
    VIDEO_PROCESSOR_MAPPING._extra_content.pop(configs.Qwen4MoeSm70Config, None)
    yield CONFIG_MAPPING, VIDEO_PROCESSOR_MAPPING
    CONFIG_MAPPING._extra_content.clear()
    CONFIG_MAPPING._extra_content.update(saved[0])
    VIDEO_PROCESSOR_MAPPING._extra_content.clear()
    VIDEO_PROCESSOR_MAPPING._extra_content.update(saved[1])


def test_register_processors_is_idempotent(auto_maps):
    config_map, video_map = auto_maps
    if "qwen4_moe" in config_map:
        pytest.skip("this transformers has qwen4_moe")
    assert processing.register_processors() is True
    assert processing.register_processors() is True
    assert config_map["qwen4_moe"] is configs.Qwen4MoeSm70Config
    entry = video_map[configs.Qwen4MoeSm70Config]
    assert entry["torchvision"].__name__ == "Qwen3VLVideoProcessor"


def test_register_processors_keeps_transformers_own_qwen4(auto_maps):
    config_map, video_map = auto_maps

    class Other(transformers.PretrainedConfig):
        model_type = "qwen4_moe"

    config_map._extra_content.setdefault("qwen4_moe", Other)
    assert processing.register_processors() is False
    assert configs.Qwen4MoeSm70Config not in video_map._extra_content
