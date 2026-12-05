# SPDX-License-Identifier: Apache-2.0
"""The Inkling 2 DSpark draft names its SM70 speculator through vLLM's
speculator config, with no patch: ``Inkling2DSparkSm70Model`` declares
``speculator_config_class`` (UP model_executor/models/interfaces.py
``SpeculativeDraftModel``), which the registry reads and
``get_speculator_config_class`` picks for method dspark.
"""

from types import SimpleNamespace

import pytest
from conftest import requires_vllm

pytestmark = requires_vllm

SPECULATOR = "vllm_sm70.models.inkling2_sm70.speculator.Inkling2DSparkSm70Speculator"


@pytest.fixture
def draft_cls(stub_stable_libtorch):
    from vllm_sm70.models.inkling2_sm70.dspark import Inkling2DSparkSm70Model

    return Inkling2DSparkSm70Model


def _qualname(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


def _spec(draft_cls, method="dspark"):
    """A set-up SpeculativeConfig as get_speculator_config_class reads it."""
    draft = SimpleNamespace(
        speculator_config_class=_qualname(draft_cls.speculator_config_class),
        hf_config=SimpleNamespace(model_type="inkling2_dspark"),
        architectures=["Inkling2DSparkSm70Model"],
    )
    return SimpleNamespace(
        custom_method=None,
        method=method,
        draft_model_config=draft,
        target_model_config=None,
        kv_cache_dtype=None,
    )


def test_draft_declares_the_sm70_config(draft_cls):
    from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    config_cls = draft_cls.speculator_config_class
    assert issubclass(config_cls, Inkling2DSparkSpeculatorConfig)
    assert issubclass(config_cls, DSparkSpeculatorConfig)
    assert config_cls.base_method == "dspark"
    assert config_cls.speculator_class == SPECULATOR


def test_registry_reads_the_declared_config(draft_cls):
    from vllm.model_executor.models.registry import _ModelInfo

    info = _ModelInfo.from_model_cls(draft_cls)
    assert info.speculator_config_class == _qualname(draft_cls.speculator_config_class)


def test_method_dspark_selects_the_sm70_speculator(draft_cls):
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        get_speculator_config_class,
    )

    config_cls = get_speculator_config_class(_spec(draft_cls))
    assert config_cls is draft_cls.speculator_config_class
    speculator = resolve_obj_by_qualname(config_cls.speculator_class)
    assert issubclass(speculator, BaseSpeculator)
    assert _qualname(speculator) == SPECULATOR


def test_dspark_does_not_rewrite_a_declared_draft(draft_cls):
    """DSpark's DeepSeek fallback rewrites only drafts that declare no config."""
    from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig

    spec = _spec(draft_cls)
    spec.target_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="inkling2_loop")
    )
    DSparkSpeculatorConfig.adapt_draft_model_config(spec)
    assert spec.draft_model_config.hf_config.model_type == "inkling2_dspark"
    assert spec.draft_model_config.architectures == ["Inkling2DSparkSm70Model"]
