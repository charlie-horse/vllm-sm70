# SPDX-License-Identifier: Apache-2.0
"""Tiny Muse Glimmer checks for test_g1_muse_glimmer_model_cpu.py, each run in
its own process (``python glimmer_tiny.py <check> [args]``): they swap
vLLM's platform to CPU and set up a TP world of one, which must not leak
into other tests. The reference is transformers' MuseGlimmer model.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import torch

ARCH = "MuseGlimmerSm70ForConditionalGeneration"
WINDOW = 4
LAYERS = 4  # local, local, local, global
QUANT_CFG = {
    "quant_method": "modelopt",
    "quant_algo": "W4A16_NVFP4",
    "group_size": 16,
    "kv_cache_quant_algo": None,
    "exclude_modules": ["lm_head", "model.vision_tower*", "model.vision_adapter*",
                        "model.vision_projection"],
}  # fmt: skip


def hf_config(arch: str = ARCH, **vision):
    from transformers import MuseGlimmerConfig

    theta = [1.0e4, 1.0e4, 1.0e4, 0]
    return MuseGlimmerConfig(
        architectures=[arch], image_token_id=250, video_token_id=251,
        out_hidden_size=128, projector_hidden_size=48, projector_hidden_act="gelu",
        text_config=dict(
            hidden_size=64, intermediate_size=96, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, num_hidden_layers=LAYERS,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
            layer_rope_theta=theta, sliding_window=WINDOW, vocab_size=256,
            max_position_embeddings=1 << 20, hidden_activation="silu",
            rope_parameters={"rope_theta": 1.0e4, "rope_type": "default"},
            final_logit_softcapping=20.0, qk_scale_factor=3.87,
            output_multiplier=0.196, rms_norm_eps=1e-5, post_norm_eps=1e-8,
            tie_word_embeddings=False, pad_token_id=0, bos_token_id=1,
            eos_token_id=2,
        ),
        vision_config=dict(
            hidden_size=32, intermediate_size=64, num_attention_heads=2,
            num_hidden_layers=2, layer_types=["window_attention", "full_attention"],
            patch_size=14, patch_temporal=2, merge_size=2, pos_emb_height=4,
            pos_emb_width=4, rope_parameters={"rope_theta": 1e4, "rope_type": "axial"},
            **vision,
        ),
    )  # fmt: skip


def hf_model(seed: int = 0):
    """transformers' MuseGlimmer in fp32 with random weights (norms too)."""
    from transformers import MuseGlimmerForConditionalGeneration

    torch.manual_seed(seed)
    cfg = hf_config("MuseGlimmerForConditionalGeneration")
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    model = MuseGlimmerForConditionalGeneration(cfg).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "ln_" in name or "embed" in name:
                p.add_(torch.randn_like(p) * 0.5)
            else:
                p.normal_(0, 0.08)
    return model


def checkpoint(model) -> dict[str, torch.Tensor]:
    """HF checkpoint names (as in the released index) -> bf16 tensors."""
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return {k: v.to(torch.bfloat16) for k, v in state.items()}


def build(
    dtype: torch.dtype,
    arch: str = ARCH,
    quant: dict | None = None,
    images: int = 0,
    **vision,
):
    """(vllm_config, model) for the tiny config, on CPU, TP 1."""
    import vllm.platforms
    from vllm.platforms.cpu import CpuPlatform

    old = vllm.platforms.current_platform
    vllm.platforms._current_platform = cpu = CpuPlatform()
    for module in list(sys.modules.values()):
        if getattr(module, "current_platform", None) is old:
            module.current_platform = cpu
    import vllm.triton_utils
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
        model_parallel_is_initialized,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_sm70.models import muse_glimmer_sm70

    # register() needs cc 7.0 GPUs; the CPU build registers the entry itself.
    ModelRegistry.register_model(muse_glimmer_sm70.ARCH, muse_glimmer_sm70.LAZY_TARGET)

    def check_and_update_config(vllm_config, _orig=cpu.check_and_update_config):
        had, vllm.triton_utils.HAS_TRITON = vllm.triton_utils.HAS_TRITON, True
        try:
            return _orig(vllm_config)
        finally:
            vllm.triton_utils.HAS_TRITON = had

    cpu.check_and_update_config = check_and_update_config
    cpu_reference_ops()
    path = pathlib.Path(tempfile.mkdtemp())
    cfg = hf_config(arch, **vision).to_dict()
    if quant is not None:
        cfg["quantization_config"] = quant
    (path / "config.json").write_text(json.dumps(cfg))
    config = EngineArgs(
        model=str(path), dtype=str(dtype).removeprefix("torch."),
        skip_tokenizer_init=True, max_model_len=100, enforce_eager=True,
        max_num_batched_tokens=128, max_num_seqs=2,
        limit_mm_per_prompt={"image": images, "video": 0},
    ).create_engine_config()  # fmt: skip
    cls, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, config.model_config
    )
    with set_current_vllm_config(config), set_default_torch_dtype(dtype):
        if not model_parallel_is_initialized():
            init_distributed_environment(1, 0, f"file://{path}/dist", 0, "gloo")
            initialize_model_parallel(1, 1)
        model = cls(vllm_config=config, prefix="")
    return config, model


def cpu_reference_ops() -> None:
    """The CPU build of vLLM's ops is absent here: linears use F.linear."""
    import vllm.model_executor.layers.utils as layer_utils
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    def dispatch(layer, remove_weight):
        layer.cpu_linear = torch.nn.functional.linear

    layer_utils.dispatch_cpu_unquantized_gemm = dispatch
    vpe.dispatch_cpu_unquantized_gemm = dispatch


def native_custom_ops(model) -> None:
    from vllm.model_executor.custom_op import CustomOp

    for module in model.modules():
        if isinstance(module, CustomOp):
            module._forward_method = module.forward_native


class DenseAttention(torch.nn.Module):
    """Causal attention of one request from position 0, with the layer's
    sliding window, in fp32: stands in for vLLM's paged Attention."""

    def __init__(self, attn) -> None:
        super().__init__()
        self.h, self.kv, self.d = attn.num_heads, attn.num_kv_heads, attn.head_size
        self.scale = attn.impl.scale if hasattr(attn, "impl") else attn.scale
        self.window = attn.sliding_window

    def forward(self, q, k, v):
        n = q.shape[0]
        q = q.view(n, self.h, self.d).float().transpose(0, 1)
        k = k.view(n, self.kv, self.d).float().transpose(0, 1)
        v = v.view(n, self.kv, self.d).float().transpose(0, 1)
        k = k.repeat_interleave(self.h // self.kv, 0)
        v = v.repeat_interleave(self.h // self.kv, 0)
        i = torch.arange(n)
        mask = i[None, :] <= i[:, None]
        if self.window is not None:
            mask &= i[:, None] - i[None, :] < self.window
        s = (q @ k.transpose(1, 2)) * self.scale
        s = s.masked_fill(~mask, float("-inf"))
        out = torch.softmax(s, -1) @ v
        return out.transpose(0, 1).reshape(n, -1).to(q.dtype)


def dense_attention(model) -> None:
    for layer in model.model.layers:
        attn = layer.self_attn.attn
        dense = DenseAttention(attn)
        dense.out_dtype = layer.self_attn.qkv_proj.weight.dtype
        layer.self_attn.attn = _Cast(dense)


class _Cast(torch.nn.Module):
    def __init__(self, inner) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, q, k, v):
        return self.inner(q, k, v).to(v.dtype)


def load(model, weights) -> set[str]:
    """``load_weights``, then vLLM's post-load processing, as the loader does."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    config = model._sm70_test_config
    with set_current_vllm_config(config):
        loaded = model.load_weights(weights)
        process_weights_after_loading(model, config.model_config, torch.device("cpu"))
    return loaded


def run_text(model, ids: torch.Tensor) -> torch.Tensor:
    """fp32 logits of one prompt."""
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    with torch.no_grad(), set_current_vllm_config(model._sm70_test_config):
        with set_forward_context(None, model._sm70_test_config):
            hidden = model(ids, torch.arange(ids.numel()))
            return model.compute_logits(hidden).float()


def built(
    dtype: torch.dtype,
    arch: str = ARCH,
    quant: dict | None = None,
    images: int = 0,
    **vision,
):
    config, model = build(dtype, arch, quant, images, **vision)
    native_custom_ops(model)
    model._sm70_test_config = config
    return config, model


def reference_logits(hf, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return hf(input_ids=ids[None]).logits[0].float()


IDS = torch.tensor([3, 17, 200, 45, 9, 9, 120, 77, 31, 5, 250 - 1, 64])


def check_params() -> None:
    from vllm.model_executor.models import muse_glimmer as up

    from vllm_sm70.models.muse_glimmer_sm70.model import (
        MuseGlimmerSm70ForConditionalGeneration,
    )

    _, model = built(torch.float16)
    assert type(model) is MuseGlimmerSm70ForConditionalGeneration
    bf16 = [n for n, p in model.named_parameters() if p.dtype == torch.bfloat16]
    assert not bf16, bf16
    ropes = [l.self_attn.rotary_emb for l in model.model.layers]
    assert [r is None for r in ropes] == [False, False, False, True]
    # max_model_len 100 -> a 128-position cache, not the config's 1M.
    assert ropes[0].cos_sin_cache.shape[0] == 128, ropes[0].cos_sin_cache.shape
    windows = [l.self_attn.attn.sliding_window for l in model.model.layers]
    assert windows == [WINDOW, WINDOW, WINDOW, None], windows
    assert up.get_rope.__name__ == "get_rope"  # the swap is undone


def check_hf_parity(dtype_name: str, arch: str = ARCH) -> None:
    """Our class (and upstream's) against transformers on the same weights:
    text logits of a prompt longer than the sliding window."""
    dtype = getattr(torch, dtype_name)
    hf = hf_model()
    state = checkpoint(hf)
    hf.load_state_dict({k: v.float() for k, v in state.items()})
    want = reference_logits(hf, IDS)
    _, model = built(dtype, arch)
    loaded = load(model, state.items())
    assert not [k for k, _ in model.named_parameters() if k not in loaded]
    dense_attention(model)
    got = run_text(model, IDS)
    tol = {"float32": 1e-4, "float16": 2e-2}[dtype_name]
    err = float((got - want).abs().max())
    print("max err", err, float(want.abs().max()))
    assert err < tol, (dtype_name, arch, err)
    assert torch.equal(got.argmax(-1), want.argmax(-1))


def check_bf16_overflow_refused() -> None:
    hf = hf_model()
    state = checkpoint(hf)
    state["model.language_model.layers.0.mlp.up_proj.weight"][0, 0] = 1.0e6
    _, model = built(torch.float16)
    try:
        load(model, state.items())
    except ValueError as e:
        assert "does not fit in FP16" in str(e), e
    else:
        raise AssertionError("an FP16 overflow was loaded")


def check_residual_bound_refused() -> None:
    hf = hf_model()
    state = checkpoint(hf)
    key = "model.language_model.layers.2.post_feedforward_layernorm.weight"
    state[key][5] = 9000.0  # sqrt(64) * 9001 > 65504
    _, model = built(torch.float16)
    try:
        load(model, state.items())
    except ValueError as e:
        assert "residual stream" in str(e), e
    else:
        raise AssertionError("a residual stream past FP16 was accepted")


def check_interior_shift(dtype_name: str) -> None:
    """Shifting every MLP up projection and o projection by 2**4 leaves the
    logits as they are (the post norms remove the scale)."""
    from vllm_sm70.models.muse_glimmer_sm70 import fp16

    dtype = getattr(torch, dtype_name)
    hf = hf_model()
    state = checkpoint(hf)
    outs = []
    for shifts in ({}, {(i, s): 4 for i in range(LAYERS) for s in fp16.SHIFT_SITES}):
        fp16.INTERIOR_SHIFTS.clear()
        fp16.INTERIOR_SHIFTS.update(shifts)
        _, model = built(dtype)
        load(model, state.items())
        dense_attention(model)
        outs.append(run_text(model, IDS))
        up = model.model.layers[1].mlp.gate_up_proj.weight
        if shifts:
            # Only the up half moved, by exactly 2**-4.
            plain = state["model.language_model.layers.1.mlp.up_proj.weight"]
            torch.testing.assert_close(up[96:].float(), plain.float().to(dtype).float() / 16)
    torch.testing.assert_close(outs[1], outs[0], atol=3e-2, rtol=0)


def check_stock_package() -> None:
    """Meta's package quantizes the embedding (NVFP4) and vision linears
    (MXFP8, NVFP4): they load as their dense FP16 values."""
    from vllm_sm70.models.muse_glimmer_sm70 import weights as W

    g = torch.Generator().manual_seed(1)
    state = checkpoint(hf_model())

    def nvfp4(key: str):
        rows, k = state.pop(key).shape
        packed = torch.randint(0, 256, (rows, k // 2), generator=g, dtype=torch.uint8)
        scale = (torch.rand(rows, k // 16, generator=g) * 4).to(torch.float8_e4m3fn)
        glob = torch.tensor([0.01])
        state.update({key: packed, key + "_scale": scale, key + "_scale_2": glob})
        return W.dequantize_nvfp4(packed, scale, glob, torch.float16)

    def mxfp8(key: str):
        rows, k = state.pop(key).shape
        weight = torch.randn(rows, k, generator=g).to(torch.float8_e4m3fn)
        exps = torch.randint(120, 127, (rows, k // 32), generator=g, dtype=torch.uint8)
        state.update({key: weight, key + "_scale_inv": exps})
        return W.dequantize_mxfp8(weight, exps, torch.float16)

    vt = "model.vision_tower.layers.0."
    embed = nvfp4("model.language_model.embed_tokens.weight")
    q = mxfp8(vt + "attn.q_proj.weight")
    fc1 = nvfp4(vt + "mlp.fc1.weight")
    fc2 = mxfp8(vt + "mlp.fc2.weight")
    state[vt + "mlp.fc1.input_scale"] = torch.tensor(1.0)
    _, model = built(torch.float16, images=1)
    loaded = load(model, state.items())
    assert not [k for k, _ in model.named_parameters() if k not in loaded]
    block = model.vision_encoder.transformer[0]
    assert torch.equal(model.model.embed_tokens.weight[: embed.shape[0]], embed)
    assert torch.equal(block.attn.qkv_proj.weight[: q.shape[0]], q)
    assert torch.equal(block.mlp.c_fc.weight, fc1)
    assert torch.equal(block.mlp.c_proj.weight, fc2)


def check_ij_positions() -> None:
    """use_ij_pos_encoding reads the table at (row, column): the layout of
    an h x w grid is upstream's layout of w x h."""
    _, plain = built(torch.float16)
    _, ij = built(torch.float16, use_ij_pos_encoding=True)
    for h, w in ((2, 4), (4, 6), (3, 3)):
        want = plain.vision_encoder._get_pos_emb_layout(w, h)
        got = ij.vision_encoder._get_pos_emb_layout(h, w)
        assert all((a == b).all() for a, b in zip(got, want)), (h, w)
    rows = ij.vision_encoder._get_pos_emb_layout(2, 4)[0][0].reshape(2, 4)
    # Row-major: moving down a row moves further in the 4x4 table.
    assert int(rows[1, 0] - rows[0, 0]) > int(rows[0, 1] - rows[0, 0]), rows
    assert not hasattr(plain.vision_encoder, "__dict__") or (
        "_get_pos_emb_layout" not in plain.vision_encoder.__dict__
    )


def check_vision_parity(dtype_name: str) -> None:
    """Image features of our class against transformers on the same
    weights, square and non-square grids. transformers reads the position
    table at (column, row), so this runs without use_ij_pos_encoding."""
    dtype = getattr(torch, dtype_name)
    hf = hf_model()
    state = checkpoint(hf)
    hf.load_state_dict({k: v.float() for k, v in state.items()})
    _, model = built(dtype, images=1)
    load(model, state.items())
    native_custom_ops(model)
    g = torch.Generator().manual_seed(2)
    for grid in ([1, 4, 4], [1, 4, 8]):
        thw = torch.tensor([grid])
        pv = torch.randn(int(thw.prod()), 2 * 3 * 14 * 14, generator=g)
        with torch.no_grad():
            want = hf.model.get_image_features(pv, thw).pooler_output[0].float()
            with _forward(model):
                got = model._encode_pixel_values(pv.to(dtype), thw)[0].float()
        err = float((got - want).abs().max())
        print("vision max err", grid, err, float(want.abs().max()))
        assert err < {"float32": 1e-3, "float16": 3e-2}[dtype_name], (grid, err)


def _forward(model):
    import contextlib

    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    stack = contextlib.ExitStack()
    stack.enter_context(set_current_vllm_config(model._sm70_test_config))
    stack.enter_context(set_forward_context(None, model._sm70_test_config))
    return stack


def check_video_ratio_refused() -> None:
    _, model = built(torch.float16, video_compression_ratio=4)
    try:
        model.embed_multimodal(pixel_values_videos=torch.zeros(1))
    except NotImplementedError as e:
        assert "video_compression_ratio" in str(e), e
    else:
        raise AssertionError("video with compression ratio 4 was accepted")


if __name__ == "__main__":
    {
        "params": check_params,
        "hf_parity": check_hf_parity,
        "bf16_overflow": check_bf16_overflow_refused,
        "residual_bound": check_residual_bound_refused,
        "interior_shift": check_interior_shift,
        "stock_package": check_stock_package,
        "ij_positions": check_ij_positions,
        "video_ratio": check_video_ratio_refused,
        "vision_parity": check_vision_parity,
    }[sys.argv[1]](*sys.argv[2:])
    print("OK")
