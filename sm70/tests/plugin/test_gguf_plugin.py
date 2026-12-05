# SPDX-License-Identifier: Apache-2.0
"""vllm-gguf-plugin next to vllm_sm70: CPU only, no GPU, no services.

The plugin and gguf-py are installed as `vllmGguf` has them (nix/gguf-build.nix).
Both general plugins load through vLLM's own loader in a fresh interpreter,
so their registrations don't leak into other tests.
"""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest
from conftest import requires_vllm

pytestmark = requires_vllm

gguf = pytest.importorskip("gguf")
pytest.importorskip("vllm_gguf_plugin")


def test_gguf_py_knows_qwen4():
    assert gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.QWEN4EXP] == "qwen4exp"


def test_entry_point():
    eps = importlib.metadata.entry_points(group="vllm.general_plugins")
    assert {(e.name, e.value) for e in eps} >= {
        ("gguf", "vllm_gguf_plugin:register"),
        ("sm70", "vllm_sm70:register"),
    }


_PROBE = """
import json
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS, get_quantization_config)
import vllm_gguf_plugin
import vllm_sm70
from vllm_sm70.quant import configs
configs.register()  # raises if an SM70 config no longer resolves to ours
print(json.dumps({
    "gguf": get_quantization_config("gguf") is vllm_gguf_plugin.GGUFConfig,
    "listed": "gguf" in QUANTIZATION_METHODS,
    "sm70": {n: get_quantization_config(n) is c
             for n, c in configs.SM70_QUANT_CONFIGS.items()},
    "areas": vllm_sm70._area_status,
}))
"""


def test_both_plugins_register():
    env = dict(os.environ, VLLM_PLUGINS="sm70,gguf")
    env.pop("VLLM_SM70_QUANT", None)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    ).stdout
    got = json.loads(out.strip().splitlines()[-1])
    assert got["gguf"] and got["listed"]
    assert got["sm70"] == {"fp8": True, "modelopt_fp4": True}
    assert got["areas"]["quant"] == "ok"
