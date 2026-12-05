# SPDX-License-Identifier: Apache-2.0
"""Sm70Config defaults, parsing, kill switches, hash.

CPU only. Pure pydantic: vllm is never imported, except by the VLLM_SM70_QUANT
path check (quant registration is skipped), which is skipped when vLLM's Python
source is not importable.

The kill switches use ``vllm_sm70.envs.kill_switch``: only "0" acts,
and the environment can never turn a feature on.
"""

import os
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vllm_sm70 import envs
from vllm_sm70.config import (
    GRAPH_FIELDS,
    KILL_SWITCHES,
    Sm70Config,
    clear_cache,
    compute_hash,
    dflash2_verifier_enabled,
    fp8_qpn8_enabled,
    fp8_turbomind_enabled,
    require_fp8_turbomind,
    sm70_config,
)

PKG = pathlib.Path(__file__).resolve().parents[2] / "vllm_sm70"

EFFECTIVE_DEFAULTS = {
    "quant_backend": "auto",
    "nvfp4_gemv": True,
    "flint_moe_qpn_decode": True,
    "flint_moe_compact": True,
    "fp8_moe_decode": True,
    "fp8_moe_compact_decode": True,
    "flint_qk_rope_kv": True,
    "fp8_qpn8": None,
    "fp8_block_qpn8": True,
    "fp8_block_qpn8_turbomind_copy": None,
    "dflash2_verifier": "auto",
    "shared_moe_overlap": False,
    "greedy_token_fastpath": True,
    "inkling2": {
        "visit_dump_dir": None,
        "max_image_encoder_tokens": 10817,
        "expert_act_fake_quant": False,
        "dspark_spec_max_reqs": 1,
        "dspark_spec_tokens": 7,
    },
}

# Our sections of the envs registry.
REGISTERED = {**envs._SECTIONS["quant"], **envs._SECTIONS["models"]}
# Route switches (envs.route_switch): "0" and "1" force a route, any other
# value keeps the default one.
ROUTE = {"VLLM_SM70_INKLING_TRITON_NORMS"}
# Opt-in switches (envs.opt_in): only "1" acts, and it turns a feature on.
OPT_IN = {"VLLM_SM70_INKLING_MERGED_PROJ"}
# The kill switches: only "0" acts.
OURS = {
    name: get for name, get in REGISTERED.items() if name not in ROUTE | OPT_IN
}

# Sm70Config fields whose kill switch is registered in the "sampler"
# section (greedy top-1 on the V1 sampler hook). Not graph fields: sampling runs
# eagerly, outside the compiled graph. The path check is
# tests/sampler/test_f12_greedy_fastpath_cpu.py.
SAMPLER_FIELD_SWITCHES = {"VLLM_SM70_GREEDY_TOKEN_FASTPATH": "greedy_token_fastpath"}
# "inkling2" is the Inkling 2 debug section: no kill switch, read eagerly.
NON_GRAPH_FIELDS = set(SAMPLER_FIELD_SWITCHES.values()) | {"inkling2"}

# Registered switches that no plugin code reads. Each must name the patch
# that wires it; the no-dead-switch test fails once the name is read.
PENDING: dict[str, str] = {}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (*REGISTERED, *SAMPLER_FIELD_SWITCHES):
        monkeypatch.delenv(name, raising=False)
    clear_cache()
    yield
    clear_cache()


def _vc(sm70=None):
    additional = None if sm70 is None else {"sm70": sm70}
    return SimpleNamespace(additional_config=additional, kernel_config=None)


# --- defaults and parsing ------------------------------------------------


def test_defaults_are_frozen_effective_values():
    assert Sm70Config().model_dump() == EFFECTIVE_DEFAULTS
    assert sm70_config(None).model_dump() == EFFECTIVE_DEFAULTS


def test_none_additional_config_returns_defaults():
    assert sm70_config(SimpleNamespace(additional_config=None)) == Sm70Config()
    vc2 = SimpleNamespace(additional_config={"other": 1})
    assert sm70_config(vc2) == Sm70Config()


def test_additional_config_parse_and_cache():
    vc = _vc(
        {"quant_backend": "turbomind", "flint_qk_rope_kv": False, "fp8_qpn8": True}
    )
    cfg = sm70_config(vc)
    assert cfg.quant_backend == "turbomind"
    assert cfg.flint_qk_rope_kv is False
    assert cfg.fp8_qpn8 is True
    assert sm70_config(vc) is cfg  # cached per vllm_config


def test_kernel_config_fallback():
    vc = SimpleNamespace(
        additional_config=None,
        kernel_config=SimpleNamespace(sm70={"nvfp4_gemv": False}),
    )
    assert sm70_config(vc).nvfp4_gemv is False


def test_unknown_key_rejected():
    with pytest.raises(Exception, match="extra|Extra"):
        sm70_config(_vc({"skinny_moe": False}))
    for bad in ("cutlass", "marlin"):  # not accepted backends
        with pytest.raises(Exception):
            sm70_config(_vc({"quant_backend": bad}))
    with pytest.raises(Exception, match="extra|Extra"):
        sm70_config(_vc({"flint_fusions": False}))  # not a field


def test_frozen():
    with pytest.raises(Exception):
        Sm70Config().nvfp4_gemv = False  # type: ignore[misc]


def test_config_imports_no_vllm():
    code = (
        "import sys, vllm_sm70.config; "
        "bad = [m for m in sys.modules if m == 'vllm' or m.startswith('vllm.')]; "
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=600)


# --- kill switches -------------------------------------------------------


def test_registered_names_are_exactly_ours():
    assert set(envs._SECTIONS["quant"]) == {
        "VLLM_SM70_QUANT",
        "VLLM_SM70_FP8_TURBOMIND",
        "VLLM_SM70_MODELOPT_NVFP4_GEMV",
        "VLLM_SM70_FP8_MOE_DECODE",
        "VLLM_SM70_FP8_MOE_COMPACT_DECODE",
        "VLLM_SM70_FP8_QPN8",
        "VLLM_SM70_FP8_BLOCK_QPN8",
        "VLLM_SM70_GGUF_TP_SHARD",
    }
    assert set(envs._SECTIONS["models"]) == {
        "VLLM_SM70_FLINT_MOE_QPN_DECODE",
        "VLLM_SM70_FLINT_MOE_COMPACT",
        "VLLM_SM70_INKLING_NVFP4_TM",
        "VLLM_SM70_FLINT_QK_ROPE_KV",
        "VLLM_SM70_DFLASH2_VERIFIER",
        "VLLM_SM70_DFLASH2_EMULATION",
        "VLLM_SM70_SHARED_MOE_OVERLAP",
        "VLLM_SM70_INKLING_TRITON_NORMS",
        "VLLM_SM70_INKLING_TRITON_SCONV",
        "VLLM_SM70_INKLING_TRITON_DECODE_ATTN",
        "VLLM_SM70_INKLING_SPLIT_KV_ATTN",
        "VLLM_SM70_INKLING_SHORT_QUERY_ATTN",
        "VLLM_SM70_INKLING_DECODE_GRAPH",
        "VLLM_SM70_INKLING_MIXED_GRAPH",
        "VLLM_SM70_INKLING_GROUPED_MOE",
        "VLLM_SM70_INKLING_FUSED_ROUTING",
        "VLLM_SM70_INKLING_TM_TUNE",
        "VLLM_SM70_INKLING_TM_PREFILL_FUSED",
        "VLLM_SM70_INKLING_TM_PREFILL_TILE",
        "VLLM_SM70_INKLING_DSPARK",
        "VLLM_SM70_INKLING_DSPARK_AUTO",
        "VLLM_SM70_INKLING_DSPARK_KERNELS",
        "VLLM_SM70_INKLING_ASYNC_SCHED",
        "VLLM_SM70_INKLING_SHARDED_HEAD",
        "VLLM_SM70_INKLING_SHARDED_EMBED",
        "VLLM_SM70_INKLING_MXFP8_EXPERTS",
        "VLLM_SM70_INKLING_FUSED_SMALL_OPS",
        "VLLM_SM70_INKLING_MIXED_SMALL_OPS",
        "VLLM_SM70_INKLING_VISIT_FUSION",
        "VLLM_SM70_INKLING_SMALL_M_GEMV",
        "VLLM_SM70_INKLING_NVFP4_GEMV",
        "VLLM_SM70_INKLING_MERGED_PROJ",
        "VLLM_SM70_INKLING_GREEDY_TOP1",
        "VLLM_SM70_INKLING_IMAGE_RESIZE",
        "VLLM_SM70_INKLING_IMAGE_EXIF",
    }
    # one kill per field, except quant_backend (env-only refusal) and the
    # TurboMind copy policy (a policy, not a feature)
    assert {f for f, _ in KILL_SWITCHES.values()} == set(Sm70Config.model_fields) - {
        "quant_backend",
        "fp8_block_qpn8_turbomind_copy",
        "inkling2",
    }
    assert set(KILL_SWITCHES) <= set(OURS) | set(SAMPLER_FIELD_SWITCHES)
    assert set(SAMPLER_FIELD_SWITCHES) <= set(envs._SECTIONS["sampler"])
    for name, field in SAMPLER_FIELD_SWITCHES.items():
        assert KILL_SWITCHES[name] == (field, False)
    for name in (  # other sections own these; they must not be ours
        "VLLM_SM70_FLINT_FUSED_ROUTER",
        "VLLM_SM70_FLINT_SAMPLER",
        "VLLM_SM70_FLINT_ATTN_FUSED_DECODE",
        "VLLM_SM70_FLINT_AR_RMSNORM",
    ):
        assert name not in REGISTERED


def _field_off(name):
    field, killed = KILL_SWITCHES[name]
    cfg = sm70_config(_vc({}))
    assert getattr(cfg, field) == killed
    assert {k: v for k, v in cfg.model_dump().items() if k != field} == {
        k: v for k, v in EFFECTIVE_DEFAULTS.items() if k != field
    }


def _nvfp4_gemv_not_selected():
    """With the switch at "0", the SM70 W4A16 linear method reads
    nvfp4_gemv=False and does not admit a Flint-shape layer to the GEMV, even
    though the shape, layout and op all qualify (vllm_sm70/quant/nvfp4_linear.py)."""
    pytest.importorskip("vllm")  # the GEMV path check builds a real vllm layer
    import torch

    from vllm_sm70.quant import nvfp4_linear as nvl

    def flint_state():  # Flint TP2 shared-expert down, K=512, N=2048
        k, n = 512, 2048
        return nvl.SM70TurboMindLinearState(
            weight=torch.zeros((k, n // 8), dtype=torch.int32),
            scales=torch.ones((k // 16, n), dtype=torch.float16),
            group_size=16,
            k_ld=32 * k,
            q_ld=n,
            output_size=n,
            padded_output_size=n,
        )

    method = nvl.ModelOptNvFp4Sm70LinearMethod(SimpleNamespace(group_size=16), "x")
    assert method.gemv_enabled is False
    mp = pytest.MonkeyPatch()
    with mp.context() as m:
        m.setattr(nvl, "has_tm_op", lambda op: True)
        killed = flint_state()
        assert not nvl.admit_modelopt_nvfp4_gemv(killed, enabled=method.gemv_enabled)
        assert killed.provider == nvl.GEMM_OP
        live = flint_state()  # the same layer is admitted when the switch is unset
        assert nvl.admit_modelopt_nvfp4_gemv(live, enabled=True)
        assert live.provider == nvl.GEMV_OP


def _fp8_refuses(name):
    assert not fp8_turbomind_enabled()
    with pytest.raises(RuntimeError, match="VLLM_SM70_FP8_TURBOMIND=0"):
        require_fp8_turbomind()
    assert sm70_config(_vc({})).quant_backend == "auto"  # no Marlin fallback
    _fp8_not_routed()


def _fp8_not_routed():
    """Even on a ready SM70 host, no SM70 FP8 method is routed."""
    pytest.importorskip("vllm")
    from unittest import mock

    import vllm_sm70.platform as sm70_platform
    from vllm_sm70.quant import configs

    with mock.patch.object(sm70_platform, "is_sm70_ready", lambda: True):
        assert not configs.fp8_route_enabled()
        assert configs.Sm70Fp8Config.get_min_capability() == 75


def _quant_registration_skipped(name):
    pytest.importorskip("vllm.envs")
    import importlib

    import vllm.model_executor.layers.quantization as me_quant
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptNvFp4Config,
    )

    saved = dict(me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG)
    try:
        for slot in ("fp8", "modelopt_fp4"):
            me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG.pop(slot, None)
        import vllm_sm70.quant.configs as configs

        configs = importlib.reload(configs)
        assert not configs.REGISTERED
        assert me_quant.get_quantization_config("fp8") is Fp8Config
        assert me_quant.get_quantization_config("modelopt_fp4") is ModelOptNvFp4Config
    finally:
        me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG.clear()
        me_quant._CUSTOMIZED_METHOD_TO_QUANT_CONFIG.update(saved)


def _dflash2_emulation_off(name):
    pytest.importorskip("vllm.envs")
    from unittest import mock

    import torch
    from vllm.model_executor.models import ModelRegistry

    import vllm_sm70.platform as sm70_platform
    from vllm_sm70.models.qwen import dflash_sm70

    bf16_draft = SimpleNamespace(dtype=torch.bfloat16)
    assert not dflash_sm70.emulation_enabled(bf16_draft, torch.float16, capability=70)
    before = ModelRegistry.models[dflash_sm70.DRAFT_ARCH]
    from vllm_sm70 import _ext

    with (
        mock.patch.object(sm70_platform, "all_visible_gpus_are_sm70", lambda: True),
        mock.patch.object(_ext, "is_loaded", lambda: True),
    ):
        assert dflash_sm70.register() is False
    assert ModelRegistry.models[dflash_sm70.DRAFT_ARCH] is before


def _fp8_moe_compact_off():
    """FP8 MoE: M==1 takes the decomposed single-token plan, not the compact op."""
    pytest.importorskip("vllm.envs")
    from vllm_sm70.quant import fp8_moe

    assert fp8_moe.decode_policy_enabled(_vc({}))  # single-token route stays
    assert not fp8_moe.compact_policy_enabled(_vc({}))
    assert not fp8_moe.compact_policy_enabled(_vc({"fp8_moe_compact_decode": True}))


def _fp8_moe_decode_off():
    """The Qwen FP8 single-token MoE route is off (batched only)."""
    pytest.importorskip("vllm.envs")
    from vllm_sm70.quant import fp8_moe

    assert not fp8_moe.decode_policy_enabled(_vc({}))
    assert not fp8_moe.decode_policy_enabled(_vc({"fp8_moe_decode": True}))


def _flint_moe_decode_off():
    """NVFP4 MoE: the M<=2 decode fast path is not admitted (dense stage only)."""
    pytest.importorskip("vllm.envs")
    from vllm_sm70.quant import nvfp4_moe

    assert not nvfp4_moe.decode_policy_enabled(_vc({}))
    assert not nvfp4_moe.decode_policy_enabled(_vc({"flint_moe_qpn_decode": True}))


def _flint_moe_compact_off():
    """NVFP4 MoE: compact slot groups are off (per-expert offsets for every M); the
    route-level check is in sm70/tests/quant/test_m4_nvfp4_moe.py."""
    pytest.importorskip("vllm.envs")
    from vllm_sm70.quant import nvfp4_moe

    assert not nvfp4_moe.compact_policy_enabled(_vc({}))
    assert not nvfp4_moe.compact_policy_enabled(_vc({"flint_moe_compact": True}))
    assert nvfp4_moe.decode_policy_enabled(_vc({}))  # the decode kernel is untouched


def _getter_only(name):
    # For PENDING switches: checks the getter only.
    assert getattr(envs, name) is False


def _flint_qk_rope_kv_off():
    """With the switch at "0", FlintSm70Attention's fused-route
    admission (vllm_sm70/flint/qk_norm_rope_kv.py) refuses an
    otherwise eligible layer, so the layer runs the unfused q/k norm + RoPE
    and upstream's Attention.forward."""
    import torch

    from vllm_sm70.flint.qk_norm_rope_kv import fused_route_rejection

    def reason(enabled):
        return fused_route_rejection(
            enabled=enabled,
            is_sm70=True,
            dtype=torch.float16,
            head_dim=128,
            q_eps=1e-6,
            k_eps=1e-6,
            rotary_emb=None,  # a Flint full-attention (no-RoPE) layer
            kv_cache_dtype="auto",
            attn_type="decoder",
            calculate_kv_scales=False,
            kv_sharing=False,
            backend_writes_kv_in_forward=False,
        )

    enabled = sm70_config(_vc({})).flint_qk_rope_kv
    assert enabled is False
    assert "VLLM_SM70_FLINT_QK_ROPE_KV=0" in reason(enabled)
    assert reason(True) is None  # the same layer fuses when the switch is unset


def _inkling_nvfp4_tm_off(name):
    """With "0", no Inkling 2 shape is admitted to the TurboMind dense stage;
    the route-level check is in sm70/tests/quant/test_m12_inkling2_nvfp4_tm_cpu.py."""
    pytest.importorskip("vllm.envs")
    import torch

    from vllm_sm70.models.inkling2_sm70 import moe_tm

    assert moe_tm.SWITCH == name and not moe_tm.enabled()
    for contract in moe_tm.INKLING_CONTRACTS:
        for tp in moe_tm.INKLING_TP_SIZES:
            assert moe_tm.rejection(contract, tp, torch.float16) == moe_tm.SWITCHED_OFF


def _inkling_triton_norms_route(name, mode):
    """A GPU tensor of inkling2_sm70/norms.py takes the kernels on a
    decode-only batch by default, on none with "0" and on every batch with
    "1"; the kernels' own checks are
    tests/ops/test_m12_inkling2_triton_norms_cpu.py."""
    from unittest import mock

    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import norms

    assert norms.SWITCH == name
    gpu = SimpleNamespace(is_cuda=True)
    with mock.patch.object(norms._compat, "AVAILABLE", True):
        for decode_only in (False, True):
            want = decode_only if mode is None else mode
            assert norms.on_triton(gpu, decode_only) is want


def _inkling_triton_sconv_off(name):
    """A GPU tensor takes the torch convs of inkling2_sm70/sconv.py; the
    kernels' own checks are tests/ops/test_m12_inkling2_triton_sconv_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import sconv

    assert sconv.SWITCH == name
    with mock.patch.object(sconv._compat, "AVAILABLE", True):
        assert sconv.on_triton(SimpleNamespace(is_cuda=True)) is False


def _inkling_triton_decode_attn_off(name):
    """A GPU tensor takes the torch attention of one-query rows in
    inkling2_sm70/attention_torch.py; the kernel's own checks are
    tests/ops/test_m12_inkling2_triton_decode_attn_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import attention_torch

    assert attention_torch.SWITCH == name
    with mock.patch.object(attention_torch._compat, "AVAILABLE", True):
        assert attention_torch.on_triton(SimpleNamespace(is_cuda=True)) is False


def _inkling_split_kv_attn_off(name):
    """The decode-attention kernel launches unsplit; the split launches' own
    checks are tests/ops/test_m12_inkling2_triton_decode_attn_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import attention_torch

    assert attention_torch.SPLIT_SWITCH == name
    assert attention_torch.on_split_kv() is False


def _inkling_short_query_attn_off(name):
    """Requests with several query tokens take the shared-key torch route;
    the route's own checks are
    tests/ops/test_m12_inkling2_triton_decode_attn_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import attention_torch

    assert attention_torch.SHORT_SWITCH == name
    assert attention_torch.on_short_query() is False


def _inkling_grouped_moe_off(name):
    """A GPU tensor takes the torch expert sum of inkling2_sm70/moe.py; the
    route's own checks are tests/quant/test_m12_inkling2_grouped_moe_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import moe

    assert moe.SWITCH == name
    with mock.patch.object(moe._compat, "AVAILABLE", True):
        assert moe.on_grouped(SimpleNamespace(is_cuda=True)) is False


def _inkling_fused_routing_off(name):
    """A one-token GPU batch keeps the torch router of inkling2_sm70/moe.py;
    the kernels' own checks are tests/ops/test_m12_inkling2_routing_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import moe

    assert moe.FUSED_SWITCH == name
    x = SimpleNamespace(is_cuda=True, shape=(1, 64))
    with mock.patch.object(moe._compat, "AVAILABLE", True):
        assert moe.on_fused_routing(x, 8) is False


def _inkling_fused_small_ops_off(name):
    """A decode-only GPU batch keeps the torch ops of the small chains
    (inkling2_sm70/fused_small.py); the kernels' own checks are
    tests/ops/test_m12_inkling2_fused_small_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import fused_small

    assert fused_small.SWITCH == name
    with mock.patch.object(fused_small._compat, "AVAILABLE", True):
        assert fused_small.on_fused(SimpleNamespace(is_cuda=True), True) is False


def _inkling_mixed_small_ops_off(name):
    """A GPU batch that is not decode-only keeps the torch q/r clips, gate and
    router (inkling2_sm70/fused_small.py); the kernels' own checks are
    tests/ops/test_m12_inkling2_fused_small_cpu.py and
    tests/ops/test_m12_inkling2_routing_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import fused_small

    assert fused_small.MIXED_SWITCH == name
    gpu = SimpleNamespace(is_cuda=True)
    with mock.patch.object(fused_small._compat, "AVAILABLE", True):
        assert fused_small.on_mixed(gpu) is False
        assert fused_small.on_small(gpu, False) is False


def _inkling_greedy_top1_off(name):
    """The Inkling 2 model does not opt in to the V1 sampler hook; the
    kernels are checked in tests/sampler/test_m12_inkling2_greedy_top1_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import greedy

    assert greedy.SWITCH == name and not greedy.enabled()


def _inkling_image_resize_off(name):
    """An image over the cap is refused, not scaled down; the resize itself
    is checked in tests/models/test_m12_inkling2_multimodal_cpu.py."""
    pytest.importorskip("vllm")
    from PIL import Image

    from vllm_sm70.models.inkling2_sm70 import processing

    assert processing.RESIZE_SWITCH == name
    proc = processing.Inkling2ImageProcessor(patch_size=4, max_tokens=1)
    with pytest.raises(ValueError, match="not resized"):
        proc.preprocess([Image.new("RGB", (8, 4))])


def _inkling_image_exif_off(name):
    """A photo tagged to be turned keeps its stored pixel layout; the
    turned layout is checked in tests/models/test_m12_inkling2_multimodal_cpu.py."""
    pytest.importorskip("vllm")
    import io

    from PIL import Image

    from vllm_sm70.models.inkling2_sm70 import processing

    assert processing.EXIF_SWITCH == name
    image = Image.new("RGB", (8, 4))
    exif = image.getexif()
    exif[0x0112] = 6  # Orientation: turn 90 degrees clockwise to view
    buf = io.BytesIO()
    image.save(buf, "JPEG", exif=exif)
    assert processing.decode_image(buf.getvalue()).shape == (4, 8, 3)


def _inkling_visit_fusion_off(name):
    """A decode-only GPU batch keeps the kernels of each op of a layer
    visit (inkling2_sm70/visit_fusion.py); the fused kernels' own checks are
    tests/ops/test_m12_inkling2_visit_fusion_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import visit_fusion

    assert visit_fusion.SWITCH == name
    x = SimpleNamespace(is_cuda=True)
    with mock.patch.object(visit_fusion._compat, "AVAILABLE", True):
        assert visit_fusion.on_decode(x, True) is False
        assert visit_fusion.on_visit(x, True, True) is False


def _inkling_small_m_gemv_off(name):
    """A 4-token fp16 GPU projection keeps cuBLAS (inkling2_sm70/gemv.py);
    the kernel's own checks are tests/ops/test_m12_inkling2_small_m_gemv_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    import torch

    from vllm_sm70.models.inkling2_sm70 import gemv

    assert gemv.SMALL_M_SWITCH == name
    x = SimpleNamespace(
        ndim=2, shape=(4, 64), dtype=torch.float16, is_cuda=True, stride=lambda d: 1
    )
    with mock.patch.object(gemv._compat, "AVAILABLE", True):
        assert gemv.on_small_m(x, x) is False


def _inkling_nvfp4_gemv_off(name):
    """One-row expert slots on the GPU keep the TurboMind stages
    (inkling2_sm70/gemv.py, moe_tm.py); the kernel's own checks are
    tests/quant/test_m12_inkling2_nvfp4_gemv_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import gemv

    assert gemv.NVFP4_SWITCH == name
    with mock.patch.object(gemv._compat, "AVAILABLE", True):
        assert gemv.on_nvfp4(SimpleNamespace(is_cuda=True)) is False


def _inkling_tm_tune_off(name):
    """The Inkling 2 hook writes no TurboMind tuning knob; the knob values are
    checked in tests/models/test_m12_inkling2_tm_tune_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import config as icfg

    assert icfg.tm_tuning_env(SimpleNamespace(), SimpleNamespace()) == {}


def _inkling_tm_prefill_fused_off(name):
    """A dense batch on the GPU keeps the torch SwiGLU and index_add; the
    kernels' path is in tests/quant/test_m12_inkling2_nvfp4_tm_cpu.py."""
    pytest.importorskip("vllm")
    from unittest import mock

    from vllm_sm70.models.inkling2_sm70 import moe_tm

    assert moe_tm.PREFILL_FUSED == name
    with mock.patch.object(moe_tm._compat, "AVAILABLE", True):
        assert moe_tm.prefill_fused(SimpleNamespace(is_cuda=True)) is False


def _inkling_tm_prefill_tile_off(name):
    """The Inkling 2 hook names no prefill tile and the stages keep their
    slot rows; the on case is in
    tests/quant/test_m12_inkling2_grouped_prefill_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import config as icfg
    from vllm_sm70.models.inkling2_sm70 import moe_tm

    assert moe_tm.PREFILL_TILE == name
    assert moe_tm.prefill_tile() is False
    assert icfg.prefill_gemm_targets() == {}


def _inkling_dspark_off(name):
    """The Inkling 2 hook refuses a staged DSpark draft and the speculator
    hook has none; the accepted case is in
    tests/models/test_m12_inkling2_draft_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import draft

    hf_config = SimpleNamespace(model_type=draft.DRAFT_MODEL_TYPE)
    spec = SimpleNamespace(
        method="dspark", draft_model_config=SimpleNamespace(hf_config=hf_config)
    )
    assert name in draft.speculative_rejection(spec, None)
    assert draft.speculator_cls(SimpleNamespace(speculative_config=spec)) is None


def _inkling_dspark_auto_off(name):
    """The Inkling 2 hook sets no speculative-decoding schedule; the schedules
    it sets are checked in tests/models/test_m12_inkling2_spec_policy_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import spec_policy

    assert spec_policy.SWITCH == name
    spec = SimpleNamespace(num_speculative_tokens=7)
    config = SimpleNamespace(
        speculative_config=spec, scheduler_config=SimpleNamespace(max_num_seqs=8)
    )
    assert spec_policy.apply(config, sm70_config(_vc({})).inkling2) is None
    assert not hasattr(spec, "num_speculative_tokens_per_batch_size")


def _inkling_dspark_kernels_off(name):
    """The Inkling 2 draft ops take their torch forms, even on tensors the
    kernels could run; the forms are compared in
    tests/ops/test_m12_inkling2_dspark_ops_cpu.py."""
    pytest.importorskip("vllm")
    import torch

    from vllm_sm70.models.inkling2_sm70 import dspark
    from vllm_sm70.models.inkling2_sm70.ops import _compat

    assert dspark.SWITCH == name
    interpret, _compat.INTERPRET = _compat.INTERPRET, True
    try:
        assert not dspark.kernels_on(torch.zeros(1))
    finally:
        _compat.INTERPRET = interpret


def _inkling_async_sched_off(name):
    """The Inkling 2 hook turns an unset async scheduling off and refuses
    --async-scheduling; the default is in
    tests/models/test_m12_inkling2_config_cpu.py."""
    from unittest import mock

    pytest.importorskip("vllm")
    import torch
    import vllm.platforms
    from vllm.config.compilation import CUDAGraphMode

    from vllm_sm70.models.inkling2_sm70 import config as icfg

    def engine(async_scheduling):
        return SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, hf_config=None),
            attention_config=SimpleNamespace(backend=None),
            cache_config=SimpleNamespace(
                cache_dtype="auto", block_size=16, user_specified_block_size=False
            ),
            parallel_config=SimpleNamespace(pipeline_parallel_size=1),
            scheduler_config=SimpleNamespace(
                async_scheduling=async_scheduling, max_num_seqs=4
            ),
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode.NONE,
                cudagraph_capture_sizes=None,
                max_cudagraph_capture_size=None,
            ),
            speculative_config=None,
            additional_config=None,
            kernel_config=None,
        )

    v100 = SimpleNamespace(
        is_cuda=lambda: True,
        get_device_capability=lambda: SimpleNamespace(major=7, minor=0),
    )
    with mock.patch.object(vllm.platforms, "_current_platform", v100):
        cfg = engine(None)
        icfg.Inkling2Sm70ModelConfig.verify_and_update_config(cfg)
        assert cfg.scheduler_config.async_scheduling is False
        with pytest.raises(ValueError, match=name):
            icfg.Inkling2Sm70ModelConfig.verify_and_update_config(engine(True))


def _inkling_sharded_head_off(name):
    """At TP2 every rank's weight map keeps the whole LM head; the sharded
    head is in tests/models/test_m12_inkling2_weight_map_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import weights

    assert weights.HEAD_SWITCH == name and not weights.sharded_head_enabled()


def _inkling_sharded_embed_off(name):
    """At TP2 every rank's weight map keeps the whole token embedding; the
    sharded embedding is in tests/models/test_m12_inkling2_sharded_embed_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import weights

    assert weights.EMBED_SWITCH == name and not weights.sharded_embed_enabled()


def _inkling_mxfp8_experts_off(name):
    """An fp16 MXFP8 layer is dequantized at load; the held layer is in
    tests/quant/test_m12_inkling2_mxfp8_experts_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import moe

    assert moe.MXFP8_SWITCH == name and not moe.mxfp8_enabled()


def _inkling_decode_graph_off(name):
    """Inkling 2 cache builders declare no CUDA-graph support and mark no
    batch decode-only; the hook's modes are in
    tests/models/test_m12_inkling2_config_cpu.py."""
    pytest.importorskip("vllm")
    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_sm70.models.inkling2_sm70 import backend

    assert backend.SWITCH == name and not backend.decode_graph_enabled()
    for builder in (
        backend.Inkling2AttentionMetadataBuilder,
        backend.Inkling2SconvMetadataBuilder,
    ):
        assert builder.get_cudagraph_support(None, None) is AttentionCGSupport.NEVER


def _inkling_mixed_graph_off(name):
    """Under breakable graphs the Inkling 2 hook leaves mixed batches eager
    (FULL_DECODE_ONLY, decode sizes only); the default is in
    tests/models/test_m12_inkling2_config_cpu.py."""
    from unittest import mock

    pytest.importorskip("vllm")
    import torch
    import vllm.platforms
    from vllm.config.compilation import CUDAGraphMode

    from vllm_sm70.models.inkling2_sm70 import config as icfg

    cfg = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float16, hf_config=None),
        attention_config=SimpleNamespace(backend=None),
        cache_config=SimpleNamespace(
            cache_dtype="auto", block_size=16, user_specified_block_size=False
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(
            async_scheduling=None, max_num_seqs=4, max_num_batched_tokens=512
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=None,
            cudagraph_capture_sizes=None,
            max_cudagraph_capture_size=None,
        ),
        speculative_config=None,
        additional_config=None,
        kernel_config=None,
    )
    v100 = SimpleNamespace(
        is_cuda=lambda: True,
        get_device_capability=lambda: SimpleNamespace(major=7, minor=0),
    )
    with (
        mock.patch.object(vllm.platforms, "_current_platform", v100),
        mock.patch.dict(os.environ, {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}),
    ):
        icfg.Inkling2Sm70ModelConfig.verify_and_update_config(cfg)
    comp = cfg.compilation_config
    assert comp.cudagraph_mode is CUDAGraphMode.FULL_DECODE_ONLY
    assert comp.cudagraph_capture_sizes is None
    assert comp.max_cudagraph_capture_size == 4


def _inkling_merged_proj(name, on):
    """Models pack their projections only when on; the packed and
    unpacked models are compared in test_m12_inkling2_merged_proj_cpu.py."""
    pytest.importorskip("vllm")
    from vllm_sm70.models.inkling2_sm70 import weights

    assert weights.MERGED_SWITCH == name and weights.merged_enabled() is on


ROUTE_CHECKS = {
    "VLLM_SM70_INKLING_TRITON_NORMS": _inkling_triton_norms_route,
}
OPT_IN_CHECKS = {
    "VLLM_SM70_INKLING_MERGED_PROJ": _inkling_merged_proj,
}


@pytest.mark.parametrize(
    "value", [None, "", "0", "1", "true", "on", "yes", " 1", "1 "]
)
@pytest.mark.parametrize("name", sorted(OPT_IN))
def test_opt_in_switch_acts_only_on_one(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    on = value == "1"
    assert getattr(envs, name) is on
    OPT_IN_CHECKS[name](name, on)
    assert sm70_config(_vc({})).model_dump() == EFFECTIVE_DEFAULTS


def test_opt_in_names_are_registered():
    assert set(OPT_IN) == set(OPT_IN_CHECKS)
    assert set(OPT_IN) <= set(envs._SECTIONS["models"])


@pytest.mark.parametrize(
    "value", [None, "", "0", "1", "true", "on", "yes", "off", " 1", " 0"]
)
@pytest.mark.parametrize("name", sorted(ROUTE))
def test_route_switch_acts_only_on_zero_and_one(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    mode = {"0": False, "1": True}.get(value)
    assert getattr(envs, name) is mode
    ROUTE_CHECKS[name](name, mode)
    assert sm70_config(_vc({})).model_dump() == EFFECTIVE_DEFAULTS


def test_route_names_are_registered():
    assert set(ROUTE) == set(ROUTE_CHECKS)
    assert set(ROUTE) <= set(envs._SECTIONS["models"])


def _path_off(name):
    if name in KILL_SWITCHES:
        _field_off(name)
        if name == "VLLM_SM70_MODELOPT_NVFP4_GEMV":
            _nvfp4_gemv_not_selected()
        if name == "VLLM_SM70_FLINT_MOE_QPN_DECODE":
            _flint_moe_decode_off()
        if name == "VLLM_SM70_FLINT_MOE_COMPACT":
            _flint_moe_compact_off()
        if name == "VLLM_SM70_FLINT_QK_ROPE_KV":
            _flint_qk_rope_kv_off()
        if name == "VLLM_SM70_FP8_MOE_DECODE":
            _fp8_moe_decode_off()
        if name == "VLLM_SM70_FP8_MOE_COMPACT_DECODE":
            _fp8_moe_compact_off()
    elif name == "VLLM_SM70_FP8_TURBOMIND":
        _fp8_refuses(name)
    elif name == "VLLM_SM70_QUANT":
        _quant_registration_skipped(name)
    elif name == "VLLM_SM70_GGUF_TP_SHARD":
        from vllm_sm70.quant import gguf

        assert gguf.install() is False
    elif name == "VLLM_SM70_DFLASH2_EMULATION":
        _dflash2_emulation_off(name)
    elif name == "VLLM_SM70_INKLING_NVFP4_TM":
        _inkling_nvfp4_tm_off(name)
    elif name == "VLLM_SM70_INKLING_TRITON_SCONV":
        _inkling_triton_sconv_off(name)
    elif name == "VLLM_SM70_INKLING_TRITON_DECODE_ATTN":
        _inkling_triton_decode_attn_off(name)
    elif name == "VLLM_SM70_INKLING_SPLIT_KV_ATTN":
        _inkling_split_kv_attn_off(name)
    elif name == "VLLM_SM70_INKLING_SHORT_QUERY_ATTN":
        _inkling_short_query_attn_off(name)
    elif name == "VLLM_SM70_INKLING_DECODE_GRAPH":
        _inkling_decode_graph_off(name)
    elif name == "VLLM_SM70_INKLING_MIXED_GRAPH":
        _inkling_mixed_graph_off(name)
    elif name == "VLLM_SM70_INKLING_GROUPED_MOE":
        _inkling_grouped_moe_off(name)
    elif name == "VLLM_SM70_INKLING_FUSED_ROUTING":
        _inkling_fused_routing_off(name)
    elif name == "VLLM_SM70_INKLING_TM_TUNE":
        _inkling_tm_tune_off(name)
    elif name == "VLLM_SM70_INKLING_TM_PREFILL_FUSED":
        _inkling_tm_prefill_fused_off(name)
    elif name == "VLLM_SM70_INKLING_TM_PREFILL_TILE":
        _inkling_tm_prefill_tile_off(name)
    elif name == "VLLM_SM70_INKLING_DSPARK":
        _inkling_dspark_off(name)
    elif name == "VLLM_SM70_INKLING_DSPARK_AUTO":
        _inkling_dspark_auto_off(name)
    elif name == "VLLM_SM70_INKLING_DSPARK_KERNELS":
        _inkling_dspark_kernels_off(name)
    elif name == "VLLM_SM70_INKLING_ASYNC_SCHED":
        _inkling_async_sched_off(name)
    elif name == "VLLM_SM70_INKLING_SHARDED_HEAD":
        _inkling_sharded_head_off(name)
    elif name == "VLLM_SM70_INKLING_SHARDED_EMBED":
        _inkling_sharded_embed_off(name)
    elif name == "VLLM_SM70_INKLING_MXFP8_EXPERTS":
        _inkling_mxfp8_experts_off(name)
    elif name == "VLLM_SM70_INKLING_FUSED_SMALL_OPS":
        _inkling_fused_small_ops_off(name)
    elif name == "VLLM_SM70_INKLING_MIXED_SMALL_OPS":
        _inkling_mixed_small_ops_off(name)
    elif name == "VLLM_SM70_INKLING_GREEDY_TOP1":
        _inkling_greedy_top1_off(name)
    elif name == "VLLM_SM70_INKLING_VISIT_FUSION":
        _inkling_visit_fusion_off(name)
    elif name == "VLLM_SM70_INKLING_IMAGE_RESIZE":
        _inkling_image_resize_off(name)
    elif name == "VLLM_SM70_INKLING_IMAGE_EXIF":
        _inkling_image_exif_off(name)
    elif name == "VLLM_SM70_INKLING_SMALL_M_GEMV":
        _inkling_small_m_gemv_off(name)
    elif name == "VLLM_SM70_INKLING_NVFP4_GEMV":
        _inkling_nvfp4_gemv_off(name)
    elif name in PENDING:
        _getter_only(name)
    else:
        raise AssertionError(f"{name}: no path check; add one")


@pytest.mark.parametrize("name", sorted(OURS))
def test_every_kill_switch_turns_its_path_off(monkeypatch, name):
    assert getattr(envs, name) is True
    monkeypatch.setenv(name, "0")
    assert getattr(envs, name) is False
    _path_off(name)


@pytest.mark.parametrize("value", [None, "", "1", "true", "on", "yes", "off", " 0"])
@pytest.mark.parametrize("name", sorted(OURS))
def test_non_zero_values_keep_enabled(monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert getattr(envs, name) is True
    assert sm70_config(_vc({})).model_dump() == EFFECTIVE_DEFAULTS
    if name == "VLLM_SM70_FP8_TURBOMIND":
        require_fp8_turbomind()


@pytest.mark.parametrize("value", ["1", "true", "on"])
def test_env_cannot_enable(monkeypatch, value):
    for name in (*OURS, *SAMPLER_FIELD_SWITCHES):
        monkeypatch.setenv(name, value)
    off = {
        "greedy_token_fastpath": False,
        "nvfp4_gemv": False,
        "flint_moe_qpn_decode": False,
        "flint_moe_compact": False,
        "fp8_moe_decode": False,
        "fp8_moe_compact_decode": False,
        "flint_qk_rope_kv": False,
        "fp8_qpn8": False,
        "fp8_block_qpn8": False,
        "fp8_block_qpn8_turbomind_copy": False,
        "dflash2_verifier": "off",
        "shared_moe_overlap": False,
        "quant_backend": "turbomind",
        "inkling2": {
            "visit_dump_dir": "/dump",
            "max_image_encoder_tokens": 1601,
            "expert_act_fake_quant": False,
            "dspark_spec_max_reqs": 4,
            "dspark_spec_tokens": 5,
        },
    }
    assert sm70_config(_vc(off)).model_dump() == off


@pytest.mark.parametrize("name", sorted(KILL_SWITCHES))
def test_kill_switch_overrides_explicit_enable(monkeypatch, name):
    field, killed = KILL_SWITCHES[name]
    enabled = {"dflash2_verifier": "on", "fp8_qpn8": True}.get(field, True)
    monkeypatch.setenv(name, "0")
    assert getattr(sm70_config(_vc({field: enabled})), field) == killed


def test_no_dead_switch():
    """Every name in our sections is read by plugin code, or is PENDING.

    "Read" means ``envs.<NAME>`` or the name as a string literal (e.g. a
    KILL_SWITCHES key); mentions in comments and docstrings don't count.
    """
    sources = {
        p: p.read_text()
        for p in PKG.rglob("*.py")
        if p.name != "envs.py" or p.parent != PKG
    }
    consumed = {
        name
        for name in REGISTERED
        if any(
            re.search(rf"(envs\.{name}\b|[\"']{name}[\"'])", text)
            for text in sources.values()
        )
    }
    dead = set(REGISTERED) - consumed - set(PENDING)
    assert not dead, f"registered but never read: {sorted(dead)}"
    stale = set(PENDING) & consumed
    assert not stale, f"now consumed; drop from PENDING: {sorted(stale)}"
    assert set(PENDING) <= set(OURS)


# --- hash and auto rules -------------------------------------------------


def test_hash_changes_for_every_graph_field():
    base = compute_hash(Sm70Config())
    flips = {
        "quant_backend": "turbomind",
        "flint_qk_rope_kv": False,
        "fp8_qpn8": True,
        "fp8_block_qpn8": False,
        "fp8_block_qpn8_turbomind_copy": True,
        "dflash2_verifier": "off",
        "flint_moe_qpn_decode": False,
        "flint_moe_compact": False,
        "fp8_moe_decode": False,
        "fp8_moe_compact_decode": False,
        "nvfp4_gemv": False,
        "shared_moe_overlap": True,  # part of the hash
    }
    assert set(flips) == set(GRAPH_FIELDS)
    assert set(GRAPH_FIELDS) == set(Sm70Config.model_fields) - NON_GRAPH_FIELDS
    hashes = {compute_hash(Sm70Config(**{k: v})) for k, v in flips.items()}
    assert base not in hashes and len(hashes) == len(flips)


def test_compute_hash_requires_an_argument():
    with pytest.raises(TypeError):
        compute_hash()  # type: ignore[call-arg]
    assert compute_hash(None) == compute_hash(Sm70Config())  # effective defaults


# A non-default config value for each field that has a kill switch, so the
# kill changes the effective value even where the default is already "off".
_ENABLED = {
    "nvfp4_gemv": True,
    "flint_moe_qpn_decode": True,
    "flint_moe_compact": True,
    "fp8_moe_decode": True,
    "fp8_moe_compact_decode": True,
    "flint_qk_rope_kv": True,
    "fp8_qpn8": True,
    "fp8_block_qpn8": True,
    "dflash2_verifier": "on",
    "shared_moe_overlap": True,
}


@pytest.mark.parametrize(
    "name", sorted(set(KILL_SWITCHES) - set(SAMPLER_FIELD_SWITCHES))
)
def test_graph_field_kill_switch_changes_hash(monkeypatch, name):
    field, _ = KILL_SWITCHES[name]
    assert field in GRAPH_FIELDS
    vc = _vc({field: _ENABLED[field]})
    base = compute_hash(vc)
    clear_cache()
    monkeypatch.setenv(name, "0")
    vc2 = _vc({field: _ENABLED[field]})
    assert compute_hash(vc2) != base
    assert compute_hash(sm70_config(vc2)) == compute_hash(vc2)


@pytest.mark.parametrize("name", sorted(SAMPLER_FIELD_SWITCHES))
def test_non_graph_kill_switch_keeps_hash(monkeypatch, name):
    field = SAMPLER_FIELD_SWITCHES[name]
    assert field not in GRAPH_FIELDS
    base = compute_hash(None)
    monkeypatch.setenv(name, "0")
    assert getattr(sm70_config(None), field) is False
    assert compute_hash(None) == base


def test_hash_of_defaults_sees_kill_switch(monkeypatch):
    base = compute_hash(None)
    monkeypatch.setenv("VLLM_SM70_FLINT_QK_ROPE_KV", "0")
    assert compute_hash(None) != base


def test_auto_resolution_rules():
    cfg = Sm70Config()
    assert dflash2_verifier_enabled(cfg, verifier_qualified=True)  # Qwen3.8
    assert not dflash2_verifier_enabled(cfg, verifier_qualified=False)  # Qwen3.6
    assert fp8_qpn8_enabled(cfg, verifier_qualified=True)
    assert not fp8_qpn8_enabled(cfg, verifier_qualified=False)
    assert not fp8_qpn8_enabled(Sm70Config(fp8_qpn8=False), verifier_qualified=True)
    assert not dflash2_verifier_enabled(
        Sm70Config(dflash2_verifier="off"), verifier_qualified=True
    )


def test_fp8_moe_stage_constants_match_fork_resolution():
    """Fork cf9492a Sm70MoEFormatConfig.resolve (vllm/config/sm70_moe.py
    :319-452) with the unit's env (nothing set)."""
    from vllm_sm70.config import CONSTANTS

    assert CONSTANTS["MOE_SINGLE_TOKEN_REDUCE"] == "weighted"  # :393-397
    assert CONSTANTS["MOE_SINGLE_TOKEN_W2"] == "indexed"  # :381-391
    assert CONSTANTS["MOE_SINGLE_TOKEN_W13"] == ("dense",)  # :371-379
    assert CONSTANTS["FP8_MOE_LEGACY_COMPACT"] is True
    assert CONSTANTS["FP8_MOE_COMPACT_EXACT_LAYOUT"] is True  # :344-349
    assert CONSTANTS["FP8_MOE_COMPACT_NATIVE_UNPERMUTE"] is False
    assert CONSTANTS["FP8_MOE_COMPACT_DECOMPOSED"] is False
    assert CONSTANTS["FP8_MOE_BATCHED_GEMM"] is True
    assert CONSTANTS["FP8_MOE_W13_PER_EXPERT"] is False
    assert CONSTANTS["FP8_MOE_W2_PER_EXPERT"] is False
    assert CONSTANTS["FP8_MOE_PERMUTE_WITH_SCRATCH"] is True
