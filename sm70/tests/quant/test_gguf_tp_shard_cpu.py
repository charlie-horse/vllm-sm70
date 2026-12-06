# SPDX-License-Identifier: Apache-2.0
"""vllm-gguf-plugin under vllm_sm70 (vllm_sm70/quant/gguf.py). CPU only.

A tiny Qwen3 built with quantization="gguf" gets the plugin's GGUF methods
on every linear layer and the embedding. The plugin's fused-column loaders
take the rows of this process's tensor-parallel rank once vllm_sm70 has
wrapped them, and rank 0's rows with VLLM_SM70_GGUF_TP_SHARD=0.
"""

import json
import os
import subprocess
import sys

import pytest
import torch

pytest.importorskip("vllm")
pytest.importorskip("vllm_gguf_plugin")

from vllm_gguf_plugin.quantization import params as gguf_params  # noqa: E402

from vllm_sm70.quant import gguf as sm70_gguf  # noqa: E402

_QWEN3 = {
    "architectures": ["Qwen3ForCausalLM"],
    "model_type": "qwen3",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 256,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": True,
    "torch_dtype": "float16",
}

_BUILD = """
import json, sys, torch
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform
vllm.platforms._current_platform = CpuPlatform()
# Only the layers are built here: skip the CPU runner's Triton check.
CpuPlatform.check_and_update_config = classmethod(lambda cls, vc: None)
from vllm.plugins import load_general_plugins
load_general_plugins()
from vllm.config import (DeviceConfig, LoadConfig, ModelConfig, VllmConfig,
                         set_current_vllm_config)
from vllm.distributed import (init_distributed_environment,
                              initialize_model_parallel)
from vllm.model_executor.model_loader.utils import initialize_model
from vllm.utils.torch_utils import set_default_torch_dtype
mc = ModelConfig(model=sys.argv[1], quantization="gguf", dtype="float16",
                 skip_tokenizer_init=True)
vc = VllmConfig(model_config=mc, device_config=DeviceConfig(device="cpu"),
                load_config=LoadConfig(load_format="gguf"))
with set_current_vllm_config(vc):
    init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                 distributed_init_method="file://" + sys.argv[2],
                                 backend="gloo")
    initialize_model_parallel(1, 1)
    with set_default_torch_dtype(torch.float16):
        model = initialize_model(vllm_config=vc)
print(json.dumps({n: type(m.quant_method).__name__
                  for n, m in model.named_modules() if hasattr(m, "quant_method")}))
"""


def test_tiny_qwen3_gets_gguf_methods(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(_QWEN3))
    env = dict(os.environ, VLLM_PLUGINS="sm70,gguf")
    out = subprocess.run(
        [sys.executable, "-c", _BUILD, str(tmp_path), str(tmp_path / "dist")],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-3000:]
    methods = json.loads(out.stdout.strip().splitlines()[-1])
    assert methods["model.embed_tokens"] == "GGUFEmbeddingMethod"
    for i in range(2):
        for name in ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"):
            assert methods[f"model.layers.{i}.{name}"] == "GGUFLinearMethod", name


class _Stored(gguf_params._GGUFParamLoadMixin):
    """Records what the plugin's loader stores instead of a parameter."""

    def __init__(self):
        self.stored = []

    def _store(self, loaded_weight, shard_id=None):
        self.stored.append((shard_id, loaded_weight))


@pytest.fixture
def restore_loaders(monkeypatch):
    # Start from the plugin's own loaders, even if a plugin load wrapped them.
    mixin = gguf_params._GGUFParamLoadMixin
    for name in sm70_gguf._METHODS:
        fn = getattr(mixin, name)
        if getattr(fn, sm70_gguf._MARK, False):
            fn = fn.__wrapped__
        monkeypatch.setattr(mixin, name, fn)


@pytest.mark.parametrize("switch, want_rank", [(None, 1), ("0", 0)])
def test_fused_column_loaders_take_this_rank(restore_loaders, monkeypatch, switch, want_rank):
    if switch is None:
        monkeypatch.delenv("VLLM_SM70_GGUF_TP_SHARD", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_GGUF_TP_SHARD", switch)
    monkeypatch.setattr(sm70_gguf, "get_tensor_model_parallel_rank", lambda: 1)
    assert sm70_gguf.install() is (switch is None)
    assert sm70_gguf.install() is (switch is None)  # wrapping twice is a no-op

    rows = torch.arange(8, dtype=torch.uint8).reshape(8, 1)
    p = _Stored()
    p.load_qkv_weight(rows, shard_id="q", shard_size=4, num_heads=1)
    p.load_merged_column_weight(rows, shard_id=0, shard_size=4)
    for _, got in p.stored:
        assert got.flatten().tolist() == list(range(4 * want_rank, 4 * want_rank + 4))
    # An explicit rank from the caller wins.
    p.stored.clear()
    p.load_qkv_weight(rows, shard_id="q", shard_size=4, num_heads=1, tp_rank=0)
    assert p.stored[0][1].flatten().tolist() == [0, 1, 2, 3]
