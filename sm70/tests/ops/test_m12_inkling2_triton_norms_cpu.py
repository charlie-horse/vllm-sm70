# SPDX-License-Identifier: Apache-2.0
"""Inkling 2 Triton norm kernels (vendored ops/norm.py, attn_res.py, loop.py,
and the gate and residual kernels of ops/fused.py) and their route
(inkling2_sm70/norms.py), on the CPU.

- provenance: each vendored file, with its stored patch reverse-applied, is
  the upstream file of the recorded sha256;
- the sources hold nothing sm_70 rejects or runs slowly: PDL only behind
  USE_GDC, no tanh.approx, no tl.dot, no bfloat16, no SM100/SM120 import;
- the switch VLLM_SM70_INKLING_TRITON_NORMS and the route choice;
- on CPU tensors the route runs the torch reference ops and calls no kernel.

The kernels themselves: test_m12_inkling2_triton_norms_gpu.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import re

import pytest

torch = pytest.importorskip("torch")


def _have_vllm() -> bool:
    try:
        return importlib.util.find_spec("vllm.envs") is not None
    except (ImportError, ValueError):
        return False


pytestmark = pytest.mark.skipif(not _have_vllm(), reason="vLLM not importable")

HERE = pathlib.Path(__file__).resolve().parent
PKG = HERE.parents[1] / "vllm_sm70" / "models" / "inkling2_sm70"
OPS = PKG / "ops"
VENDORED = ("norm.py", "attn_res.py", "loop.py")
COMMIT = "c32251b5d192f0f72f9ca8c5595d1d43f1dd37b8"
SWITCH = "VLLM_SM70_INKLING_TRITON_NORMS"


# --- provenance ---------------------------------------------------------------


def _reverse_apply(vendored: str, patch: str) -> str:
    """The upstream text: `patch` (unified diff upstream -> vendored) taken
    back out of `vendored`. Raises when a hunk does not match."""
    new = vendored.splitlines(keepends=True)
    old: list[str] = []
    pos = 0
    lines = patch.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("@@"))
    for line in lines[start:]:
        if line.startswith("@@"):
            head = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
            # An empty new side names the line before it.
            first = int(head[1]) - (head[2] != "0")
            assert first >= pos, line
            old += new[pos:first]
            pos = first
        elif line[0] == "-":
            old.append(line[1:])
        else:
            assert line[0] in " +", line
            assert pos < len(new) and new[pos] == line[1:], (pos, line)
            if line[0] == " ":
                old.append(line[1:])
            pos += 1
    return "".join(old + new[pos:])


def _patch(name: str) -> tuple[dict[str, str], str]:
    text = (OPS / "patches" / f"{name}.patch").read_text(encoding="utf-8")
    head = text[: text.index("--- ")]
    return dict(re.findall(r"^(\w+): (\S+)$", head, re.MULTILINE)), text


@pytest.mark.parametrize("name", VENDORED)
def test_vendored_file_is_upstream_plus_its_patch(name):
    fields, patch = _patch(name)
    assert fields["Path"] == f"vllm/models/inkling2/nvidia/ops/{name}"
    assert fields["Commit"] == COMMIT
    vendored = (OPS / name).read_text(encoding="utf-8")
    upstream = _reverse_apply(vendored, patch)
    assert hashlib.sha256(upstream.encode()).hexdigest() == fields["sha256"]
    provenance = (PKG / "PROVENANCE.md").read_text(encoding="utf-8")
    assert f"`ops/{name}`" in provenance and fields["Path"] in provenance


@pytest.mark.parametrize("name", VENDORED)
def test_an_unrecorded_edit_fails_the_provenance_check(name):
    fields, patch = _patch(name)
    vendored = (OPS / name).read_text(encoding="utf-8")
    lines = vendored.splitlines(keepends=True)
    for edited in (
        vendored + "\n# edit\n",
        "".join(lines[:-1]),
        vendored.replace("tl.float32", "tl.float16", 1),
    ):
        assert edited != vendored
        try:
            upstream = _reverse_apply(edited, patch)
        except AssertionError:
            continue
        assert hashlib.sha256(upstream.encode()).hexdigest() != fields["sha256"]


# --- sources ------------------------------------------------------------------


def _code(name: str) -> list[str]:
    """Source lines without comments and docstrings."""
    text = (OPS / name).read_text(encoding="utf-8")
    text = re.sub(r'"""(?:.|\n)*?"""', "", text)
    return [line.split("#")[0].rstrip() for line in text.splitlines()]


@pytest.mark.parametrize("name", (*VENDORED, "fused.py", "_compat.py"))
def test_sources_hold_nothing_sm70_rejects(name):
    lines = _code(name)
    code = "\n".join(lines)
    for banned in ("tanh.approx", "tl.dot", "bfloat16", "launch_pdl=True"):
        assert banned not in code, banned
    assert not re.search(r"sm100|sm120|sm90|vllm\.models\b", code, re.IGNORECASE)
    for i, line in enumerate(lines):
        if "gdc_" in line:
            assert lines[i - 1].strip() == "if USE_GDC:", (name, i + 1)
    if name != "_compat.py":
        assert "tldevice" not in code and "vllm.triton_utils" not in code
        assert "inline_asm" not in code or name == "norm.py"


def test_pdl_follows_the_compute_capability(monkeypatch):
    from vllm_sm70.models.inkling2_sm70.ops import _compat

    source = (OPS / "attn_res.py").read_text(encoding="utf-8")
    assert source.count("USE_GDC=use_gdc()") == 1
    assert source.count("launch_pdl=use_gdc()") == 1
    assert source.count("gdc_wait()") == 2 == source.count("    if USE_GDC:\n")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    for capability, expected in (((7, 0), False), ((8, 9), False), ((9, 0), True)):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *a, c=capability: c
        )
        _compat.use_gdc.cache_clear()
        assert _compat.use_gdc() is expected
    _compat.use_gdc.cache_clear()
    assert _compat.MODEL_DTYPE is torch.float16


# --- switch and route ------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "mode"),
    [(None, None), ("", None), ("true", None), (" 1", None), ("0", False), ("1", True)],
)
def test_switch_sets_the_route(monkeypatch, value, mode):
    from vllm_sm70 import envs
    from vllm_sm70.models.inkling2_sm70 import norms
    from vllm_sm70.models.inkling2_sm70.ops import _compat

    assert norms.SWITCH == SWITCH and SWITCH in envs._SECTIONS["models"]
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    assert getattr(envs, SWITCH) is mode
    x = torch.zeros(2, 8)
    gpu = type("Gpu", (), {"is_cuda": True})()
    for decode_only in (False, True):
        want = decode_only if mode is None else mode
        assert norms.on_triton(x, decode_only) is False
        bank = norms.Bank(x, 1, decode_only=decode_only)
        assert bank.triton is False
        # A GPU tensor follows the route when Triton is there.
        monkeypatch.setattr(_compat, "AVAILABLE", True)
        assert norms.on_triton(gpu, decode_only) is want
        monkeypatch.setattr(_compat, "AVAILABLE", False)
        assert norms.on_triton(gpu, decode_only) is False
    assert norms.on_triton(x) is False


def test_torch_route_matches_the_reference_ops_and_calls_no_kernel(monkeypatch):
    """The route on CPU tensors, with the switch at 0."""
    import _inkling2_norms as cases
    import _inkling2_norms_calls

    from vllm_sm70.models.inkling2_sm70.ops import torch_ref

    monkeypatch.setenv(SWITCH, "0")
    _inkling2_norms_calls.forbid_kernels(monkeypatch)
    for case in cases.ROUTE_CASES:
        out = cases.route_outputs(cases.Inputs("cpu", torch.float32), case, 5, 48, 2)
        assert len(out) - 2 == (case[3] or max(case[1], case[2])), case[0]
        assert out[-1].shape == (5, 2, 48) and out[-1].dtype == torch.float32
    inputs = cases.Inputs("cpu", torch.float32, seed=3)
    state, bank_state = inputs.randn(5, 48), inputs.randn(5, 48)
    query, weight = inputs.randn(1, 48), inputs.weight(1, 48)
    from vllm_sm70.models.inkling2_sm70 import norms

    bank = norms.Bank(state, 1)
    bank.append(bank_state)
    (got,) = norms.sublayer_inputs(bank, state, query, weight, cases.EPS, state.dtype)
    mixed = torch_ref.attn_res(bank_state[None, :, None], state[None], query)[0, :, 0]
    assert torch.equal(got, torch_ref.rms_norm(mixed, weight[0], cases.EPS))
    for start in (False, True):
        for gated in (False, True):
            cases.residual_outputs(inputs, 5, 48, 1, start=start, gated=gated)


def test_default_route_off_the_gpu_calls_no_kernel(monkeypatch):
    """Switch unset: on CPU tensors no forward calls a kernel, decode-only
    or not."""
    import _inkling2_norms as cases
    import _inkling2_norms_calls

    from vllm_sm70.models.inkling2_sm70 import norms

    monkeypatch.delenv(SWITCH, raising=False)
    calls = _inkling2_norms_calls.count_kernels(monkeypatch)
    inputs = cases.Inputs("cpu", torch.float32, seed=4)
    state, query, weight = (
        inputs.randn(3, 48),
        inputs.randn(1, 48),
        inputs.weight(1, 48),
    )
    for decode_only in (False, True):
        calls.clear()
        bank = norms.Bank(state, 1, decode_only=decode_only)
        bank.append(inputs.randn(3, 48))
        residual = norms.Residual(state, inputs.randn(3, 48), bank.triton)
        norms.sublayer_inputs(bank, residual, query, weight, cases.EPS, state.dtype)
        residual.add(inputs.randn(3, 48), state.dtype)
        assert calls == {}
