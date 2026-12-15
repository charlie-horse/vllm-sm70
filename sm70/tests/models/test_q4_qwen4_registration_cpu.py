# SPDX-License-Identifier: Apache-2.0
"""Tests for Qwen4 (qwen4_moe) registration (vllm_sm70/models/qwen4_sm70/).

CPU only: the config classes in vLLM's _CONFIG_REGISTRY, the architecture
alias and its config hook, the kill switches, the CUDA graph defaults
(graphs.py), and the Qwen4-35B-A3B config.json (data/qwen4_35b_a3b/) parsed
through vLLM's get_config.
"""

import pathlib

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Qwen4ExpConfig"):
    pytest.skip("transformers has no Qwen4ExpConfig", allow_module_level=True)

from vllm_sm70.models import qwen4_sm70
from vllm_sm70.models.qwen4_sm70 import configs, graphs, mtp_config

DATA = pathlib.Path(__file__).resolve().parent / "data" / "qwen4_35b_a3b"


@pytest.fixture
def registry(monkeypatch):
    """Both registries without the Qwen4 entries; restored afterwards."""
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    saved_model = ModelRegistry.models.pop(qwen4_sm70.ARCH, None)
    saved_map = MODELS_CONFIG_MAP.pop(qwen4_sm70.ARCH, None)
    saved_cfg = {
        k: dict.pop(_CONFIG_REGISTRY, k)
        for k in configs.CONFIG_CLASSES
        if k in _CONFIG_REGISTRY
    }
    from vllm.config import vllm as vllm_config_module

    saved_breakable = vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    # Another test in this process may have registered the plugin already.
    vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = saved_breakable - {
        qwen4_sm70.ARCH,
        mtp_config.MTP_ARCH,
    }
    vllm_config_module.default_breakable_cudagraph_architectures.cache_clear()
    monkeypatch.setattr(qwen4_sm70, "_registered", False)
    yield ModelRegistry, MODELS_CONFIG_MAP, _CONFIG_REGISTRY
    vllm_config_module.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = saved_breakable
    vllm_config_module.default_breakable_cudagraph_architectures.cache_clear()
    ModelRegistry.models.pop(qwen4_sm70.ARCH, None)
    MODELS_CONFIG_MAP.pop(qwen4_sm70.ARCH, None)
    for k in configs.CONFIG_CLASSES:
        dict.pop(_CONFIG_REGISTRY, k, None)
    if saved_model is not None:
        ModelRegistry.models[qwen4_sm70.ARCH] = saved_model
    if saved_map is not None:
        MODELS_CONFIG_MAP[qwen4_sm70.ARCH] = saved_map
    for k, v in saved_cfg.items():
        _CONFIG_REGISTRY[k] = v


def test_register_adds_alias_configs_and_hook(registry):
    models, config_map, cfg_registry = registry
    assert qwen4_sm70.register() is True
    entry = models.models[qwen4_sm70.ARCH]
    module, _, cls = qwen4_sm70.LAZY_TARGET.partition(":")
    assert (entry.module_name, entry.class_name) == (module, cls)
    assert issubclass(config_map[qwen4_sm70.ARCH], config_map[qwen4_sm70.TARGET_ARCH])
    for model_type, cls in configs.CONFIG_CLASSES.items():
        assert dict.get(cfg_registry, model_type) is cls
    # Idempotent.
    assert qwen4_sm70.register() is True


def test_kill_switch_registers_nothing(registry, monkeypatch):
    models, config_map, cfg_registry = registry
    monkeypatch.setenv("VLLM_SM70_QWEN4_ALIAS", "0")
    assert qwen4_sm70.register() is False
    assert qwen4_sm70.ARCH not in models.models
    assert qwen4_sm70.ARCH not in config_map
    assert not any(k in cfg_registry for k in configs.CONFIG_CLASSES)


def test_existing_arch_entry_is_replaced(registry):
    models, _, _ = registry
    models.register_model(qwen4_sm70.ARCH, "some.module:SomeClass")
    qwen4_sm70.register()
    assert (
        models.models[qwen4_sm70.ARCH].module_name
        == "vllm_sm70.models.qwen4_sm70.model"
    )


def test_existing_config_type_is_kept(registry):
    _, _, cfg_registry = registry
    other = type("Other", (), {})
    cfg_registry["qwen4_moe"] = other
    qwen4_sm70.register()
    assert dict.get(cfg_registry, "qwen4_moe") is other
    assert dict.get(cfg_registry, "qwen4_moe_text") is configs.Qwen4MoeSm70TextConfig


def test_checkpoint_config_parses_as_qwen4exp(registry):
    from vllm.transformers_utils.config import get_config

    qwen4_sm70.register()
    config = get_config(str(DATA), trust_remote_code=False)
    assert isinstance(config, transformers.Qwen4ExpConfig)
    assert config.architectures == [qwen4_sm70.ARCH]
    text = config.get_text_config()
    assert isinstance(text, transformers.Qwen4ExpTextConfig)
    # "full_attention" in the checkpoint means an indexed (QSA) layer.
    assert text.layer_types.count("indexed_attention") == 10
    assert set(text.layer_types) == {"linear_attention", "indexed_attention"}
    assert (text.indexer_n_heads, text.indexer_head_dim) == (4, 128)
    assert (text.indexer_budget, text.indexer_compress_ratio) == (2048, 4)
    assert (text.hc_count, text.hc_lowrank) == (4, 256)
    assert text.ple_layer_ids == [2]
    assert text.mtp_num_hidden_layers == 1
    assert config.vision_config.out_hidden_size == text.hidden_size


def _breakable_archs() -> frozenset:
    from vllm.config.vllm import default_breakable_cudagraph_architectures

    return default_breakable_cudagraph_architectures()


@pytest.mark.parametrize("switch", [None, "1", "0"])
def test_qwen4_takes_breakable_graphs_unless_switched_off(
    registry, monkeypatch, switch
):
    if switch is None:
        monkeypatch.delenv("VLLM_SM70_QWEN4_MIXED_GRAPH", raising=False)
    else:
        monkeypatch.setenv("VLLM_SM70_QWEN4_MIXED_GRAPH", switch)
    _breakable_archs()  # a cached result from before register() is dropped
    qwen4_sm70.register()
    archs = {qwen4_sm70.ARCH, mtp_config.MTP_ARCH}
    assert (archs <= _breakable_archs()) == (switch != "0")
    assert qwen4_sm70.TARGET_ARCH in _breakable_archs()


def _vllm_config(**compilation):
    from types import SimpleNamespace

    from vllm.config import CompilationConfig

    return SimpleNamespace(
        compilation_config=CompilationConfig(**compilation),
        model_config=SimpleNamespace(enforce_eager=False),
    )


@pytest.mark.parametrize(
    "env, compilation, want",
    [
        ({}, {}, graphs.MIXED_GRAPH_MAX_TOKENS),
        ({"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}, {}, graphs.MIXED_GRAPH_MAX_TOKENS),
        ({"VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}, {}, None),
        ({"VLLM_SM70_QWEN4_MIXED_GRAPH": "0"}, {}, None),
        ({}, {"cudagraph_mode": "FULL_DECODE_ONLY"}, None),
        ({}, {"cudagraph_mode": "FULL_AND_PIECEWISE"}, graphs.MIXED_GRAPH_MAX_TOKENS),
        ({}, {"max_prefill_cudagraph_capture_tokens": 64}, 64),
        ({}, {"prefill_cudagraph_capture_token_sizes": [8, 16]}, None),
        ({}, {"max_cudagraph_capture_size": 16}, None),
    ],
)
def test_mixed_graph_sizes_are_set_only_when_unset(monkeypatch, env, compilation, want):
    for name in ("VLLM_USE_BREAKABLE_CUDAGRAPH", "VLLM_SM70_QWEN4_MIXED_GRAPH"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    cfg = _vllm_config(**compilation)
    graphs.set_mixed_sizes(cfg)
    assert cfg.compilation_config.max_prefill_cudagraph_capture_tokens == want


def test_mixed_graph_sizes_are_not_set_under_enforce_eager(monkeypatch):
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    cfg = _vllm_config()
    cfg.model_config.enforce_eager = True
    assert graphs.set_mixed_sizes(cfg) is False
    assert cfg.compilation_config.max_prefill_cudagraph_capture_tokens is None


def test_config_hook_runs_upstream_then_sets_sizes(monkeypatch):
    monkeypatch.delenv("VLLM_USE_BREAKABLE_CUDAGRAPH", raising=False)
    monkeypatch.delenv("VLLM_SM70_QWEN4_MIXED_GRAPH", raising=False)
    seen = []

    class Upstream:
        @staticmethod
        def verify_and_update_config(vllm_config):
            seen.append(
                vllm_config.compilation_config.max_prefill_cudagraph_capture_tokens
            )

    cfg = _vllm_config()
    qwen4_sm70.config_hook(Upstream).verify_and_update_config(cfg)
    assert seen == [None]
    assert cfg.compilation_config.max_prefill_cudagraph_capture_tokens == (
        graphs.MIXED_GRAPH_MAX_TOKENS
    )
