# SPDX-License-Identifier: Apache-2.0
"""Speculator config of the Inkling 2 DSpark draft on SM70.

``Inkling2DSparkSm70Model`` (dspark.py) declares it as its
``speculator_config_class``, so a draft of that architecture runs
``Inkling2DSparkSm70Speculator`` (speculator.py). Imports no speculator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

SPECULATOR_TARGET = (
    "vllm_sm70.models.inkling2_sm70.speculator.Inkling2DSparkSm70Speculator"
)

__all__ = ["SPECULATOR_TARGET", "Inkling2DSparkSm70SpeculatorConfig"]


class Inkling2DSparkSm70SpeculatorConfig(Inkling2DSparkSpeculatorConfig):
    speculator_class = SPECULATOR_TARGET

    @classmethod
    def apply_options(cls, spec: SpeculativeConfig) -> None:
        super().apply_options(spec)
        hf_config = spec.draft_model_config.hf_config
        if getattr(hf_config, "sample_from_anchor", False) or (
            getattr(hf_config, "dspark_draft_topk", None) is not None
        ):
            raise ValueError(
                "vllm_sm70: the Inkling 2 draft needs sample_from_anchor=False "
                "and no dspark_draft_topk."
            )
        if spec.enable_adaptive_verification:
            raise ValueError(
                "vllm_sm70: the Inkling 2 draft has no confidence head for "
                "adaptive verification."
            )
