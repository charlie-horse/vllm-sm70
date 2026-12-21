# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer's ModelOpt MIXED_PRECISION package on SM70 (CPU only).

Covers vllm_sm70/quant/modelopt_dense.py (NVFP4/MXFP8 decode, the dense
load-stream transform) and ``Sm70ModelOptMixedConfig`` (configs.py). The
checkpoint is a tiny fake in the stock layout (_glimmer_stock_ckpt.py); the
reference is the FP32 dequantized weight. Real vLLM layers load it with
upstream's Muse Glimmer name mapper and AutoWeightsLoader. TurboMind is the
pure-torch mock of test_m3_nvfp4_linear.py.
"""

import copy
import sys
import types

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm")
import torch
import vllm.config.vllm as vllm_config_module
import vllm.platforms
from _glimmer_stock_ckpt import build, mxfp8_quantize, nvfp4_quantize
from test_m3_nvfp4_linear import _FakeCuda, make_mock_tm
from vllm.model_executor.layers.quantization import modelopt as up_modelopt
from vllm.platforms.interface import DeviceCapability
from vllm_sm70 import _ext
from vllm_sm70 import platform as sm70_platform
from vllm_sm70.quant import modelopt_dense as md

HIDDEN, INTER, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 64, 96, 4, 2, 16, 128
V_HIDDEN, V_INTER, PROJ_HIDDEN, PATCH_DIM = 64, 96, 48, 24
VISION_DENSE = {
    "model.vision_tower.layers.0.attn.q_proj": "MXFP8",
    "model.vision_tower.layers.0.attn.k_proj": "MXFP8",
    "model.vision_tower.layers.0.attn.v_proj": "MXFP8",
    "model.vision_tower.layers.0.attn.proj": "MXFP8",
    "model.vision_tower.layers.0.mlp.fc1": "W4A16_NVFP4",
    "model.vision_tower.layers.0.mlp.fc2": "MXFP8",
}


@pytest.fixture(scope="module")
def ck():
    return build()


@pytest.fixture
def device(monkeypatch):
    def _set(major: int, minor: int, ops: bool = True):
        cls = type("Dev", (_FakeCuda,), {})
        cls.capability = DeviceCapability(major, minor)
        dev = cls()
        monkeypatch.setattr(vllm.platforms, "_current_platform", dev)
        monkeypatch.setattr(vllm_config_module, "current_platform", dev)
        sm70 = (major, minor) == (7, 0)
        monkeypatch.setattr(sm70_platform, "all_visible_gpus_are_sm70", lambda: sm70)
        monkeypatch.setattr(_ext, "is_loaded", lambda: ops)
        sm70_platform.is_sm70_ready.cache_clear()

    yield _set
    sm70_platform.is_sm70_ready.cache_clear()


@pytest.fixture
def mock_tm(monkeypatch):
    tm = make_mock_tm()
    ops = types.ModuleType("vllm_sm70.ops")
    ops.tm = tm
    monkeypatch.setitem(sys.modules, "vllm_sm70.ops", ops)
    monkeypatch.setitem(sys.modules, "vllm_sm70.ops.tm", tm)
    return tm


@pytest.fixture
def tp1(monkeypatch):
    """A TP world of one for layers built outside an engine."""
    import vllm.model_executor.layers.linear as linear
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe
    import vllm.model_executor.parameter as param_mod

    for mod in (linear, vpe, param_mod):
        monkeypatch.setattr(mod, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(mod, "get_tensor_model_parallel_world_size", lambda: 1)


def _config(ck):
    from vllm_sm70.quant.configs import Sm70ModelOptMixedConfig

    return Sm70ModelOptMixedConfig.from_config(copy.deepcopy(ck.quant_config()))


# --------------------------------------------------------------------------
# Decoders
# --------------------------------------------------------------------------
def test_dequant_nvfp4_matches_reference(ck):
    name = "model.language_model.layers.0.mlp.down_proj"
    t = ck.tensors
    got = md.dequant_nvfp4(t[f"{name}.weight"], t[f"{name}.weight_scale"], t[f"{name}.weight_scale_2"])
    torch.testing.assert_close(got, ck.dense[name], rtol=0, atol=0)


def test_dequant_nvfp4_every_code():
    codes = torch.arange(16, dtype=torch.uint8).repeat(2)  # one row, K = 32
    packed = (codes[0::2] | (codes[1::2] << 4)).reshape(1, 16)
    block = torch.tensor([[2.0, 0.5]]).to(torch.float8_e4m3fn)
    got = md.dequant_nvfp4(packed, block, torch.tensor([0.25]))
    e2m1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    want = torch.tensor(e2m1 + [-v for v in e2m1]).repeat(2) * torch.tensor([0.5] * 16 + [0.125] * 16)
    torch.testing.assert_close(got[0], want, rtol=0, atol=0)


def test_dequant_mxfp8_matches_reference(ck):
    name = "model.vision_tower.layers.0.mlp.fc2"
    t = ck.tensors
    got = md.dequant_mxfp8(t[f"{name}.weight"], t[f"{name}.weight_scale_inv"])
    torch.testing.assert_close(got, ck.dense[name], rtol=0, atol=0)
    exp = torch.tensor([[127, 120]], dtype=torch.uint8)
    w = torch.full((1, 64), 3.0).to(torch.float8_e4m3fn)
    got = md.dequant_mxfp8(w, exp)
    assert got[0, :32].eq(3.0).all() and got[0, 32:].eq(3.0 / 128).all()


def test_quantizers_are_close_to_source():
    w = torch.randn(32, 64) * 0.05
    *_, dense = nvfp4_quantize(w)
    assert float((dense - w).norm() / w.norm()) < 0.15
    *_, dense = mxfp8_quantize(w)
    assert float((dense - w).norm() / w.norm()) < 0.05


def test_decoders_reject_bad_input(ck):
    t = ck.tensors
    name = "model.language_model.layers.0.mlp.down_proj"
    with pytest.raises(ValueError, match="scale shape"):
        md.dequant_nvfp4(t[f"{name}.weight"], t[f"{name}.weight_scale"][:, :1], 1.0)
    with pytest.raises(TypeError):
        md.dequant_mxfp8(torch.zeros(1, 32), torch.zeros(1, 1, dtype=torch.uint8))


# --------------------------------------------------------------------------
# Dense stream transform
# --------------------------------------------------------------------------
def test_dense_transform_vision(ck):
    out = dict(md.dense_weights_transform(VISION_DENSE)(iter(ck.tensors.items())))
    for prefix in VISION_DENSE:
        assert out[f"{prefix}.weight"].dtype == torch.float32
        torch.testing.assert_close(out[f"{prefix}.weight"], ck.dense[prefix], rtol=0, atol=0)
        assert f"{prefix}.bias" in out
        assert not any(k.startswith(f"{prefix}.weight_") for k in out)
    # Everything else passes through untouched, in its own dtype.
    for name, t in ck.tensors.items():
        if name.rpartition(".")[0] not in VISION_DENSE:
            assert out[name] is t


def test_dense_transform_drops_input_scale_and_accepts_weight_scale(ck):
    t = ck.tensors
    down = "model.language_model.layers.0.mlp.down_proj"
    fc2 = "model.vision_tower.layers.0.mlp.fc2"
    stream = [
        (f"{down}.input_scale", t[f"{down}.input_scale"]),
        (f"{down}.weight", t[f"{down}.weight"]),
        (f"{down}.weight_scale", t[f"{down}.weight_scale"]),
        (f"{down}.weight_scale_2", t[f"{down}.weight_scale_2"]),
        (f"{fc2}.weight_scale", t[f"{fc2}.weight_scale_inv"]),
        (f"{fc2}.weight", t[f"{fc2}.weight"]),
    ]
    out = dict(md.dense_weights_transform({down: "nvfp4", fc2: "MXFP8"})(iter(stream)))
    assert set(out) == {f"{down}.weight", f"{fc2}.weight"}
    torch.testing.assert_close(out[f"{down}.weight"], ck.dense[down], rtol=0, atol=0)
    torch.testing.assert_close(out[f"{fc2}.weight"], ck.dense[fc2], rtol=0, atol=0)


def test_dense_transform_refuses_incomplete_and_unknown(ck):
    name = "model.vision_tower.layers.0.mlp.fc2"
    stream = [(f"{name}.weight", ck.tensors[f"{name}.weight"])]
    with pytest.raises(ValueError, match="incomplete layers"):
        list(md.dense_weights_transform({name: "MXFP8"})(iter(stream)))
    with pytest.raises(NotImplementedError, match="INT8_PB_WO"):
        md.dense_weights_transform({name: "INT8_PB_WO"})


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
def test_config_detection_and_dense_layers(ck, device):
    from vllm_sm70.quant.configs import SM70_QUANT_CONFIGS, Sm70ModelOptMixedConfig

    raw = ck.quant_config()
    assert Sm70ModelOptMixedConfig.override_quantization_method(raw, None) == "modelopt_mixed"
    assert SM70_QUANT_CONFIGS["modelopt_mixed"] is Sm70ModelOptMixedConfig
    cfg = _config(ck)
    assert cfg.dense_layers == VISION_DENSE
    assert cfg.kv_cache_quant_method is None
    device(7, 0)
    assert Sm70ModelOptMixedConfig.get_min_capability() == 70
    device(8, 0)
    assert Sm70ModelOptMixedConfig.get_min_capability() == 75


def test_weight_mapper_only_on_sm70(ck, device):
    cfg = _config(ck)
    device(8, 0)
    assert cfg.get_checkpoint_weight_mapper().weights_transforms == []
    device(7, 0)
    assert len(cfg.get_checkpoint_weight_mapper().weights_transforms) == 1
    device(7, 0, ops=False)
    assert cfg.get_checkpoint_weight_mapper().weights_transforms == []


def test_mxfp8_linear_on_sm70_raises(ck, device, tp1):
    from vllm.model_executor.layers.linear import ReplicatedLinear

    cfg = _config(ck)
    cfg.quantized_layers["blk.fc"] = {"quant_algo": "MXFP8", "group_size": 32}
    device(7, 0)
    with pytest.raises(NotImplementedError, match="no ModelOpt MXFP8 linear"):
        ReplicatedLinear(64, 64, bias=False, quant_config=cfg, prefix="blk.fc")


def test_other_devices_get_upstream_methods(ck, device, tp1):
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    from vllm_sm70.quant.configs import Sm70ModelOptMixedConfig

    cfg = _config(ck)
    cfg.apply_vllm_mapper(_mapper())
    cfg.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    device(8, 0)
    called = []
    orig = up_modelopt.build_linear_method

    def spy(config, algo, prefix):
        called.append(algo)
        return orig(config, algo, prefix)

    mp = pytest.MonkeyPatch()
    with mp.context() as m:
        m.setattr(up_modelopt, "build_linear_method", spy)
        m.setattr(up_modelopt, "select_linear_kernel", lambda *a, **k: object())
        m.setattr(up_modelopt, "expose_input_quant_key", lambda *a, **k: None)
        layer = MergedColumnParallelLinear(
            HIDDEN, [INTER, INTER], bias=False, quant_config=cfg,
            prefix="model.layers.0.mlp.gate_up_proj",
        )  # fmt: skip
    assert called == ["NVFP4"]
    assert type(layer.quant_method) is up_modelopt.ModelOptLinearMethod
    assert isinstance(cfg, Sm70ModelOptMixedConfig)


# --------------------------------------------------------------------------
# Load the fake stock checkpoint into real vLLM layers
# --------------------------------------------------------------------------
def _mapper():
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

    return MuseGlimmerForCausalLM.hf_to_vllm_mapper


class _Tree(torch.nn.Module):
    pass


def _build_model(cfg):
    """Modules under upstream Muse Glimmer's vLLM names, built the way
    upstream builds them (vision without a quant config). Embeddings take the
    quant config, which upstream's model does not pass."""
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    def tree(**children):
        t = _Tree()
        for k, v in children.items():
            setattr(t, k, v)
        return t

    def norm(n):
        return tree(weight=torch.nn.Parameter(torch.zeros(n), requires_grad=False))

    p = "model.layers.0"
    attn = tree(
        qkv_proj=QKVParallelLinear(HIDDEN, HEAD_DIM, HEADS, KV_HEADS, bias=False, quant_config=cfg, prefix=f"{p}.self_attn.qkv_proj"),
        o_proj=RowParallelLinear(HEADS * HEAD_DIM, HIDDEN, bias=False, quant_config=cfg, prefix=f"{p}.self_attn.o_proj"),
        output_gate_proj=ColumnParallelLinear(HIDDEN, HEADS * HEAD_DIM, bias=False, quant_config=cfg, prefix=f"{p}.self_attn.output_gate_proj"),
    )  # fmt: skip
    mlp = tree(
        gate_up_proj=MergedColumnParallelLinear(HIDDEN, [INTER, INTER], bias=False, quant_config=cfg, prefix=f"{p}.mlp.gate_up_proj"),
        down_proj=RowParallelLinear(INTER, HIDDEN, bias=False, quant_config=cfg, prefix=f"{p}.mlp.down_proj"),
    )  # fmt: skip
    layer = tree(
        self_attn=attn, mlp=mlp, input_layernorm=norm(HIDDEN),
        post_attention_layernorm=norm(HIDDEN), pre_feedforward_layernorm=norm(HIDDEN),
        post_feedforward_layernorm=norm(HIDDEN),
    )  # fmt: skip
    layers = torch.nn.ModuleList([layer])
    vblock = tree(
        attn=tree(
            qkv_proj=QKVParallelLinear(V_HIDDEN, V_HIDDEN // 2, 2, 2, bias=True, prefix="vision_encoder.transformer.0.attn.qkv_proj"),
            o_proj=RowParallelLinear(V_HIDDEN, V_HIDDEN, bias=True, prefix="vision_encoder.transformer.0.attn.o_proj"),
        ),
        mlp=tree(c_fc=torch.nn.Linear(V_HIDDEN, V_INTER), c_proj=torch.nn.Linear(V_INTER, V_HIDDEN)),
    )  # fmt: skip
    root = tree(
        model=tree(
            embed_tokens=VocabParallelEmbedding(VOCAB, HIDDEN, params_dtype=torch.float16, quant_config=cfg, prefix="model.embed_tokens"),
            layers=layers, norm=norm(HIDDEN),
        ),
        lm_head=ParallelLMHead(VOCAB, HIDDEN, params_dtype=torch.float16, quant_config=cfg, prefix="lm_head"),
        vision_encoder=tree(
            transformer=torch.nn.ModuleList([vblock]),
            conv1_linear=torch.nn.Linear(PATCH_DIM, V_HIDDEN, bias=False),
        ),
        vision_adapter=tree(
            c_fc=torch.nn.Linear(4 * V_HIDDEN, PROJ_HIDDEN, bias=False),
            c_proj=torch.nn.Linear(PROJ_HIDDEN, PROJ_HIDDEN, bias=False),
        ),
        vision_projection=torch.nn.Linear(PROJ_HIDDEN, HIDDEN, bias=False),
    )  # fmt: skip
    root.quant_config = cfg
    return root


@pytest.fixture
def loaded(ck, device, mock_tm, tp1):
    from vllm.model_executor.models.utils import AutoWeightsLoader

    device(7, 0)
    cfg = _config(ck)
    cfg.apply_vllm_mapper(_mapper())
    cfg.packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        model = _build_model(cfg)
    finally:
        torch.set_default_dtype(default)
    # Upstream's model stream drops nothing else; norms/biases load as BF16.
    names = AutoWeightsLoader(model).load_weights(
        iter(ck.tensors.items()), mapper=_mapper()
    )
    for module in model.modules():
        qm = getattr(module, "quant_method", None)
        if qm is not None and hasattr(qm, "process_weights_after_loading"):
            qm.process_weights_after_loading(module)
    return model, names


def _w(ck, *names):
    return torch.cat([ck.dense[n] for n in names])


def _ref(x, w, bias=None):
    out = x.float() @ w.t()
    return out if bias is None else out + bias.float()


def _check(module, x, want, rtol=2e-2, atol=2e-3):
    out = module(x)
    out = out[0] if isinstance(out, tuple) else out
    torch.testing.assert_close(out.float(), want, rtol=rtol, atol=atol)


def test_load_text_linears(ck, loaded, mock_tm):
    from vllm_sm70.quant.nvfp4_linear import ModelOptNvFp4Sm70LinearMethod

    model, _ = loaded
    t = "model.language_model.layers.0."
    layer = model.model.layers[0]
    x = torch.randn(3, HIDDEN).half()
    cases = [
        (layer.self_attn.qkv_proj, x, (f"{t}self_attn.q_proj", f"{t}self_attn.k_proj", f"{t}self_attn.v_proj")),
        (layer.self_attn.output_gate_proj, x, (f"{t}self_attn.gate_proj",)),
        (layer.self_attn.o_proj, torch.randn(3, HEADS * HEAD_DIM).half(), (f"{t}self_attn.o_proj",)),
        (layer.mlp.gate_up_proj, x, (f"{t}mlp.gate_proj", f"{t}mlp.up_proj")),
        (layer.mlp.down_proj, torch.randn(3, INTER).half(), (f"{t}mlp.down_proj",)),
    ]  # fmt: skip
    for module, inp, names in cases:
        assert type(module.quant_method) is ModelOptNvFp4Sm70LinearMethod
        _check(module, inp, _ref(inp, _w(ck, *names)))


def test_load_lm_head_and_embedding(ck, loaded):
    from vllm_sm70.quant.nvfp4_linear import ModelOptNvFp4Sm70LinearMethod

    model, _ = loaded
    head = model.lm_head
    assert type(head.quant_method) is ModelOptNvFp4Sm70LinearMethod
    h = torch.randn(2, HIDDEN).half()
    out = head.quant_method.apply(head, h)
    torch.testing.assert_close(out.float(), _ref(h, ck.dense["lm_head"]), rtol=2e-2, atol=2e-3)

    emb = model.model.embed_tokens
    assert type(emb.quant_method) is up_modelopt.ModelOptNvFp4EmbeddingMethod
    ids = torch.tensor([0, 5, VOCAB - 1, 5])
    got = emb.quant_method.embedding(emb, ids)
    assert got.dtype == torch.float16
    want = ck.dense["model.language_model.embed_tokens"][ids]
    torch.testing.assert_close(got.float(), want, rtol=1e-3, atol=1e-3)


def test_load_vision_dense_and_excluded(ck, loaded):
    model, names = loaded
    v = "model.vision_tower.layers.0."
    blk = model.vision_encoder.transformer[0]
    fp16 = dict(rtol=1e-3, atol=1e-4)
    qkv = blk.attn.qkv_proj.weight
    torch.testing.assert_close(qkv.float(), _w(ck, f"{v}attn.q_proj", f"{v}attn.k_proj", f"{v}attn.v_proj"), **fp16)
    torch.testing.assert_close(blk.attn.o_proj.weight.float(), ck.dense[f"{v}attn.proj"], **fp16)
    torch.testing.assert_close(blk.mlp.c_fc.weight.float(), ck.dense[f"{v}mlp.fc1"], **fp16)
    torch.testing.assert_close(blk.mlp.c_proj.weight.float(), ck.dense[f"{v}mlp.fc2"], **fp16)
    bias = ck.tensors[f"{v}mlp.fc1.bias"]
    torch.testing.assert_close(blk.mlp.c_fc.bias, bias.half())
    plain = {
        "model.vision_tower.patch_embedder.patch_embedding.weight": model.vision_encoder.conv1_linear.weight,
        "model.vision_adapter.fc1.weight": model.vision_adapter.c_fc.weight,
        "model.vision_projection.weight": model.vision_projection.weight,
    }  # fmt: skip
    for src, param in plain.items():
        torch.testing.assert_close(param, ck.tensors[src].half())
    assert "vision_encoder.transformer.0.mlp.c_fc.weight" in names
