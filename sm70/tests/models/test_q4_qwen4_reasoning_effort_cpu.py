# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen4 reasoning-effort mapping
(vllm_sm70/models/qwen4_sm70/reasoning_effort.py).

CPU only: the mapping itself, the wrapper around vLLM's
safe_apply_chat_template, the kill switch, and requests built by vLLM's
ChatCompletionRequest rendered with a template that checks efforts the way
the Qwen4 chat template does.
"""

from types import SimpleNamespace

import pytest

pytest.importorskip("vllm")
jinja2 = pytest.importorskip("jinja2")

from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402

from vllm_sm70.models import qwen4_sm70  # noqa: E402
from vllm_sm70.models.qwen4_sm70 import reasoning_effort as re_mod  # noqa: E402

# The effort checks of the Qwen4 chat template, then the effort it settles on.
TEMPLATE = """
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- effort -}}
"""


class StubTokenizer:
    """Just enough of an HF tokenizer for safe_apply_chat_template."""

    name_or_path = "stub"

    def get_chat_template(self, chat_template, tools=None):
        return chat_template

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        chat_template=None,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=False,
        return_dict=False,
        reasoning_effort=None,
        enable_thinking=None,
    ):
        def raise_exception(message):
            raise jinja2.TemplateError(message)

        env = ImmutableSandboxedEnvironment()
        env.globals["raise_exception"] = raise_exception
        kwargs = {}
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return env.from_string(chat_template).render(messages=conversation, **kwargs)


def model_config(model_type: str) -> SimpleNamespace:
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


@pytest.fixture
def hf(monkeypatch):
    """vllm.renderers.hf with the wrapper installed; restored afterwards."""
    from vllm.renderers import hf

    monkeypatch.setattr(hf, "safe_apply_chat_template", hf.safe_apply_chat_template)
    assert re_mod.patch() is True
    return hf


def render(hf, model_type: str, **request):
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

    req = ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "hi"}], **request
    )
    kwargs = req.build_chat_params(TEMPLATE, "auto").get_apply_chat_template_kwargs()
    return hf.safe_apply_chat_template(
        model_config(model_type),
        StubTokenizer(),
        [{"role": "user", "content": "hi"}],
        **kwargs,
    )


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("none", "off"),
        ("minimal", "off"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
    ],
)
def test_every_api_effort_renders_for_qwen4(hf, effort, expected):
    assert render(hf, "qwen4_moe", reasoning_effort=effort) == expected


def test_no_effort_keeps_template_default(hf):
    assert render(hf, "qwen4_moe") == "high"


def test_template_kwargs_effort_is_mapped(hf):
    out = render(hf, "qwen4_moe", chat_template_kwargs={"reasoning_effort": "none"})
    assert out == "off"


def test_template_kwargs_off_still_works(hf):
    out = render(hf, "qwen4_moe", chat_template_kwargs={"reasoning_effort": "off"})
    assert out == "off"


def test_enable_thinking_false_alone_still_works(hf):
    out = render(hf, "qwen4_moe", chat_template_kwargs={"enable_thinking": False})
    assert out == "off"


def test_other_models_are_left_alone(hf):
    from vllm.exceptions import VLLMValidationError

    with pytest.raises(VLLMValidationError, match="Unexpected reasoning effort none"):
        render(hf, "qwen3_moe", reasoning_effort="none")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, {}),
        ({"reasoning_effort": None}, {"reasoning_effort": None}),
        ({"reasoning_effort": "high"}, {"reasoning_effort": "high"}),
        ({"reasoning_effort": "max"}, {"reasoning_effort": "xhigh"}),
        (
            {"reasoning_effort": "none", "enable_thinking": False},
            {"reasoning_effort": "off", "enable_thinking": False},
        ),
        (
            {"reasoning_effort": "minimal", "enable_thinking": True},
            {"reasoning_effort": "off", "enable_thinking": False},
        ),
        (
            {"reasoning_effort": "off", "tools": None},
            {"reasoning_effort": "off", "enable_thinking": False, "tools": None},
        ),
    ],
)
def test_map_kwargs(kwargs, expected):
    before = dict(kwargs)
    assert re_mod.map_kwargs(kwargs) == expected
    assert kwargs == before


def test_patch_is_idempotent(hf):
    first = hf.safe_apply_chat_template
    assert re_mod.patch() is True
    assert hf.safe_apply_chat_template is first


def test_kill_switch_leaves_vllm_alone(monkeypatch):
    from vllm.renderers import hf

    original = hf.safe_apply_chat_template
    monkeypatch.setattr(hf, "safe_apply_chat_template", original)
    monkeypatch.setenv("VLLM_SM70_QWEN4_REASONING_EFFORT", "0")
    assert re_mod.patch() is False
    assert hf.safe_apply_chat_template is original


def test_register_installs_the_wrapper(monkeypatch):
    from vllm.renderers import hf

    calls = []
    monkeypatch.setattr(re_mod, "patch", lambda: calls.append(1) or True)
    monkeypatch.setattr(qwen4_sm70, "_registered", False)
    monkeypatch.setattr(qwen4_sm70, "register_configs", lambda: None)
    monkeypatch.setattr(qwen4_sm70, "_register_arch", lambda: None)
    monkeypatch.setenv("VLLM_SM70_QWEN4_MTP", "0")
    monkeypatch.setenv("VLLM_SM70_QWEN4_PROCESSOR", "0")
    monkeypatch.setattr(hf, "safe_apply_chat_template", hf.safe_apply_chat_template)
    assert qwen4_sm70.register() is True
    assert calls == [1]
