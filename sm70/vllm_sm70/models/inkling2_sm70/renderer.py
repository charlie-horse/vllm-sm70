# SPDX-License-Identifier: Apache-2.0
"""Renderer mode ``inkling2_sm70`` (``--tokenizer-mode inkling2_sm70``).

Upstream's ``InklingRenderer`` (vllm/renderers/inkling.py), which renders
Inkling 2 chat messages straight to token ids, for Inkling 2 checkpoints
only. The request's ``parallel_tool_calls`` and
``chat_template_kwargs.parallel_tool_calls`` are both read: either one
false renders the one-call instruction. The tokenizer is the plain cached
HF one.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from vllm.renderers.inkling import InklingRenderer

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.renderers.chat_utils import ChatCompletionMessageParam
    from vllm.renderers.params import ChatParams
    from vllm.tokenizers.hf import HfTokenizer

__all__ = ["Inkling2Sm70Renderer"]


class Inkling2Sm70Renderer(InklingRenderer):
    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)
        if not self._is_inkling2:
            raise ValueError(
                "vllm_sm70: --tokenizer-mode inkling2_sm70 renders Inkling 2 "
                "checkpoints (model_type inkling2 or inkling2_loop) only."
            )

    def _render(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> list[int]:
        kwargs = params.chat_template_kwargs or {}
        value = kwargs.get("parallel_tool_calls")
        if value is not None:
            if not isinstance(value, bool):
                raise ValueError(
                    f"parallel_tool_calls must be a boolean, got {value!r}"
                )
            params = dataclasses.replace(
                params, parallel_tool_calls=params.parallel_tool_calls and value
            )
        return super()._render(messages, params)
