# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``inkling2_sm70``: reasoning and tool parsers for Inkling 2 output.

Upstream's ``InklingParser`` (vllm/parser/inkling.py) under the name
``inkling2_sm70``, with one check added: the reasoning parser is served
only together with this tool parser; any other pairing fails at server
start.

Use: ``--reasoning-parser-plugin
vllm_sm70.models.inkling2_sm70.parsers --reasoning-parser inkling2_sm70
--tool-parser-plugin vllm_sm70.models.inkling2_sm70.parsers
--tool-call-parser inkling2_sm70 --enable-auto-tool-choice``. The plugin
also registers both names lazily (``inkling2_sm70.register_parsers``).
"""

from __future__ import annotations

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.inkling import InklingParser
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager

PARSER_NAME = "inkling2_sm70"


class Inkling2Sm70Parser(InklingParser):
    """A subclass, so the adapters below don't rebind upstream's class."""


_ReasoningAdapter, Inkling2Sm70ParserToolAdapter = make_adapters(Inkling2Sm70Parser)


class Inkling2Sm70EngineToolParser(Inkling2Sm70ParserToolAdapter):  # type: ignore[valid-type, misc]
    # No tool-call structural tag: named and required tool choice parse as auto.
    structural_tag_model = None
    supports_required_and_named = False


class _NeedsToolParser(type):
    """Rejects a composed parser that pairs the reasoning parser with no or
    another tool parser.

    vLLM's DelegatingParser stops reasoning parsing at the first text
    block; only this tool parser parses the later blocks of a stream.
    ``ParserManager`` composes the parser class at server start, which calls
    this hook.
    """

    def __set_name__(cls, owner: type, name: str) -> None:
        if name != "reasoning_parser_cls":
            return
        tool_parser_cls = getattr(owner, "tool_parser_cls", None)
        if tool_parser_cls is None or not issubclass(
            tool_parser_cls, Inkling2Sm70EngineToolParser
        ):
            raise TypeError(
                f"--reasoning-parser {PARSER_NAME} requires "
                f"--tool-call-parser {PARSER_NAME} --enable-auto-tool-choice "
                f"(got tool parser {getattr(tool_parser_cls, '__name__', None)}): "
                "without it, streamed content carries the framing tokens."
            )


class Inkling2Sm70ParserReasoningAdapter(_ReasoningAdapter, metaclass=_NeedsToolParser):  # type: ignore[valid-type, misc]
    pass


Inkling2Sm70Parser.reasoning_parser_cls = Inkling2Sm70ParserReasoningAdapter  # type: ignore[attr-defined]

ReasoningParserManager.register_module(
    PARSER_NAME, module=Inkling2Sm70ParserReasoningAdapter
)
ToolParserManager.register_module(PARSER_NAME, module=Inkling2Sm70EngineToolParser)
