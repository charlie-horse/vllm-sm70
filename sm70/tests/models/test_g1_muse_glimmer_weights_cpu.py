# SPDX-License-Identifier: Apache-2.0
"""Dense FP16 weights from Meta's quantized Muse Glimmer package
(vllm_sm70/models/muse_glimmer_sm70/weights.py) against upstream's
NVFP4 and MXFP8 reference dequantizers."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (  # noqa: E402
    dequant_mxfp8_to_bf16,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (  # noqa: E402
    dequantize_to_dtype,
)

from vllm_sm70.models.muse_glimmer_sm70 import weights as W  # noqa: E402


def nvfp4(rows: int, k: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (rows, k // 2), generator=g, dtype=torch.uint8)
    scale = (torch.rand(rows, k // 16, generator=g) * 400 + 2**-9).to(torch.float8_e4m3fn)
    return packed, scale, torch.tensor([3e-4])


def mxfp8(rows: int, k: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    weight = (torch.randn(rows, k, generator=g) * 50).to(torch.float8_e4m3fn)
    exps = torch.randint(110, 130, (rows, k // 32), generator=g, dtype=torch.uint8)
    return weight, exps


@pytest.mark.parametrize("rows", [5, W.ROWS_PER_CHUNK + 3])
def test_nvfp4_matches_upstream_reference(rows):
    packed, scale, glob = nvfp4(rows, 64)
    want = dequantize_to_dtype(packed, scale, glob, torch.float32, swizzle=False)
    got = W.dequantize_nvfp4(packed, scale, glob, torch.float32)
    torch.testing.assert_close(got, want, rtol=0, atol=0)
    half = W.dequantize_nvfp4(packed, scale, glob, torch.float16)
    torch.testing.assert_close(half, want.half(), rtol=0, atol=0)


def test_mxfp8_matches_upstream_reference():
    weight, exps = mxfp8(7, 96)
    want = dequant_mxfp8_to_bf16(weight, exps)
    got = W.dequantize_mxfp8(weight, exps, torch.float32)
    torch.testing.assert_close(got.bfloat16(), want, rtol=0, atol=0)


def test_fp16_overflow_is_refused():
    weight, exps = mxfp8(2, 32)
    exps.fill_(140)  # 2**13 * up to 448
    with pytest.raises(ValueError, match="does not fit in FP16"):
        W.dequantize_mxfp8(weight, exps, torch.float16)


def test_stream_replaces_groups_in_any_order_and_passes_the_rest():
    packed, scale, glob = nvfp4(4, 32)
    weight, exps = mxfp8(3, 64)
    emb = "model.language_model.embed_tokens"
    q = "model.vision_tower.layers.0.attn.q_proj"
    other = torch.ones(2)
    stream = [
        (f"{emb}.weight_scale_2", glob),
        (f"{q}.weight_scale_inv", exps),
        ("model.language_model.layers.0.mlp.up_proj.weight", packed),
        (f"{q}.bias", other),
        (f"{emb}.weight", packed),
        (f"{q}.weight", weight),
        (f"{emb}.weight_scale", scale),
        ("model.vision_tower.layers.0.mlp.fc1.input_scale", other),
    ]
    out = dict(W.dequantize_dense_modules(stream, torch.float16))
    assert sorted(out) == sorted([
        f"{q}.weight", f"{q}.bias", f"{emb}.weight",
        "model.language_model.layers.0.mlp.up_proj.weight",
    ])  # fmt: skip
    assert out["model.language_model.layers.0.mlp.up_proj.weight"] is packed
    torch.testing.assert_close(
        out[f"{emb}.weight"], W.dequantize_nvfp4(packed, scale, glob, torch.float16)
    )
    assert out[f"{q}.weight"].dtype == torch.float16


def test_incomplete_group_raises():
    packed, scale, _ = nvfp4(2, 32)
    stream = [
        ("model.language_model.embed_tokens.weight", packed),
        ("model.language_model.embed_tokens.weight_scale", scale),
    ]
    with pytest.raises(ValueError, match="incomplete quantized weights"):
        list(W.dequantize_dense_modules(stream, torch.float16))
