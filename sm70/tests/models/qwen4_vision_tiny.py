# SPDX-License-Identifier: Apache-2.0
"""Tiny Qwen4 vision checks for test_q10_qwen4_vision_cpu.py, each run in
its own process (``python qwen4_vision_tiny.py <check>``), like qwen4_tiny.py.

A random vision tower is written as an mmproj GGUF in llama.cpp's layout
(``to_mmproj``), loaded through the Qwen4 GGUF adapter, and run at fp32 and
fp16 against transformers' Qwen3-VL vision model at fp32.
"""

from __future__ import annotations

import pathlib
import sys
import tempfile

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qwen4_tiny

V = "model.visual"
SPECIAL = ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>", "<|video_pad|>")


def write_tokenizer(path: pathlib.Path) -> None:
    """A word-level tokenizer that knows the Qwen vision tokens."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"[UNK]": 0, "<|im_end|>": 1, "describe": 2}
    vocab |= {t: i + 3 for i, t in enumerate(SPECIAL)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="[UNK]", eos_token="<|im_end|>",
        additional_special_tokens=list(SPECIAL),
        extra_special_tokens={"image_token": SPECIAL[1], "video_token": SPECIAL[3]},
    ).save_pretrained(path)  # fmt: skip


def hf_vision_state(vc: dict, seed: int = 0) -> dict[str, torch.Tensor]:
    """Random HF-named vision weights for vision config `vc`."""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) * 0.2
    C, inner, out = vc["hidden_size"], vc["intermediate_size"], vc["out_hidden_size"]
    p, t, m = vc["patch_size"], vc["temporal_patch_size"], vc["spatial_merge_size"]
    sd = {
        f"{V}.patch_embed.proj.weight": r(C, vc["in_channels"], t, p, p),
        f"{V}.patch_embed.proj.bias": r(C),
        f"{V}.pos_embed.weight": r(vc["num_position_embeddings"], C),
        f"{V}.merger.norm.weight": 1 + r(C),
        f"{V}.merger.norm.bias": r(C),
        f"{V}.merger.linear_fc1.weight": r(C * m * m, C * m * m),
        f"{V}.merger.linear_fc1.bias": r(C * m * m),
        f"{V}.merger.linear_fc2.weight": r(out, C * m * m),
        f"{V}.merger.linear_fc2.bias": r(out),
    }
    for i in range(vc["depth"]):
        b = f"{V}.blocks.{i}"
        for name, shape in (
            ("attn.qkv", (3 * C, C)), ("attn.proj", (C, C)),
            ("mlp.linear_fc1", (inner, C)), ("mlp.linear_fc2", (C, inner)),
        ):  # fmt: skip
            sd[f"{b}.{name}.weight"], sd[f"{b}.{name}.bias"] = r(*shape), r(shape[0])
        for n in ("norm1", "norm2"):
            sd[f"{b}.{n}.weight"], sd[f"{b}.{n}.bias"] = 1 + r(C), r(C)
    return sd


_GGUF = {
    "attn.qkv": "attn_qkv", "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up",
    "mlp.linear_fc2": "ffn_down", "norm1": "ln1", "norm2": "ln2",
    "merger.norm": "post_ln", "merger.linear_fc1": "mm.0", "merger.linear_fc2": "mm.2",
}  # fmt: skip


def to_mmproj(
    sd: dict[str, torch.Tensor], path: pathlib.Path, bf16: bool = False
) -> None:
    """Write `sd` as llama.cpp's converter does: names, the temporal split of
    the patch kernel, and storage types (F16 matrices, F32 vectors, norms and
    position table). With `bf16`, matrices are BF16 and the patch kernel
    F32."""
    import gguf
    import numpy as np

    w = gguf.GGUFWriter(str(path), "clip")
    for name, x in sd.items():
        rest = name.removeprefix(f"{V}.")
        stem, _, s = rest.rpartition(".")
        if stem == "patch_embed.proj" and s == "weight":
            out = {
                "v.patch_embd.weight": x[:, :, 0],
                "v.patch_embd.weight.1": x[:, :, 1],
            }
        elif stem == "patch_embed.proj":
            out = {"v.patch_embd.bias": x}
        elif stem == "pos_embed":
            out = {"v.position_embd.weight": x}
        elif stem.startswith("blocks."):
            _, i, op = stem.split(".", 2)
            out = {f"v.blk.{i}.{_GGUF[op]}.{s}": x}
        else:
            g = _GGUF[stem]
            out = {f"{g if g.startswith('mm.') else 'v.' + g}.{s}": x}
        for n, y in out.items():
            f16 = y.dim() > 1 and "position" not in n
            if bf16 and f16 and "patch_embd" not in n:
                raw = y.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
                w.add_tensor(n, raw, raw_dtype=gguf.GGMLQuantizationType.BF16)
            elif bf16:
                w.add_tensor(n, y.numpy().astype(np.float32))
            else:
                w.add_tensor(n, y.numpy().astype(np.float16 if f16 else np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def adapter_weights(files: list[str], hf_config, dtype: torch.dtype):
    """The (name, tensor) stream the Qwen4 GGUF adapter hands load_weights."""
    from vllm_sm70.models.qwen4_gguf import adapter, mapping

    dims = mapping.Dims.from_config(hf_config)
    return list(
        adapter.plugin_format(mapping.to_hf(mapping.read_gguf(files), dims), dtype)
    )


def _setup(dtype: torch.dtype, bf16: bool = False):
    tmp = pathlib.Path(tempfile.mkdtemp())
    write_tokenizer(tmp)
    config, model = qwen4_tiny.build(dtype, tokenizer=str(tmp))
    vc = config.model_config.hf_config.vision_config.to_dict()
    sd = hf_vision_state(vc)
    to_mmproj(sd, tmp / "mmproj.gguf", bf16)
    if bf16:  # the values the file holds
        f32 = ("patch_embed.proj.weight", "pos_embed.weight")
        sd = {
            n: x if x.dim() < 2 or n.endswith(f32) else x.bfloat16().float()
            for n, x in sd.items()
        }
    return config, model, sd, [str(tmp / "mmproj.gguf")]


def check_load(storage: str = "f16") -> None:
    """Every vision parameter loads from the mmproj file (F16 or BF16
    matrices), fp16-rounded."""
    from vllm.model_executor.layers.linear import LinearBase

    from vllm_sm70.models.qwen4_gguf import adapter, mapping

    config, model, sd, files = _setup(torch.float16, storage == "bf16")
    hf_config = config.model_config.hf_config
    weights = adapter_weights(files, hf_config, torch.float16)
    assert {n for n, _ in weights} == set(sd)
    loaded = model.load_weights(weights)
    params = {n for n, _ in model.named_parameters() if n.startswith("visual.")}
    assert params and params <= loaded, sorted(params - loaded)
    for name, p in model.named_parameters():
        if name.startswith("visual."):
            assert p.dtype == torch.float16, name
            want = sd[f"model.{name}"].half()
            assert torch.equal(p.data, want), name
    # Under GGUF every vision linear is built unquantized.
    skip = model.hf_to_vllm_mapper.apply_list(
        adapter.unquantized_modules(files, mapping.Dims.from_config(hf_config))
    )
    linears = [n for n, m in model.visual.named_modules() if isinstance(m, LinearBase)]
    assert linears and all(any(s in f"visual.{n}" for s in skip) for n in linears)


def _hf_reference(hf_config, sd):
    from transformers import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    vc = hf_config.vision_config.to_dict()
    vc.pop("model_type", None)
    cfg = Qwen3VLVisionConfig(**vc)
    cfg._attn_implementation = "eager"
    ref = Qwen3VLVisionModel(cfg).float().eval()
    state = {k.removeprefix(f"{V}."): v.half().float() for k, v in sd.items()}
    missing, unexpected = ref.load_state_dict(state, strict=False)
    assert not unexpected and not [m for m in missing if "deepstack" not in m]
    return ref


def check_forward(dtype_name: str) -> None:
    """The vision tower matches transformers' Qwen3-VL vision model at fp32;
    at fp16 it stays finite and within fp16 tolerance."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.model_executor.models import qwen3_vl
    from vllm.utils import torch_utils

    dtype = getattr(torch, dtype_name)
    config, model, sd, files = _setup(dtype)
    # Set at import, before the swap to the CPU platform.
    qwen3_vl.PIN_MEMORY = torch_utils.PIN_MEMORY = False
    hf_config = config.model_config.hf_config
    model.load_weights(adapter_weights(files, hf_config, dtype))
    # CPUs with AMX would take a packed-weight path that needs vLLM's
    # compiled ops; the plain torch matmul path works on every CPU.
    from vllm.model_executor.layers import utils as layer_utils

    layer_utils.check_cpu_sgl_kernel = lambda *args: False
    with set_current_vllm_config(config):
        process_weights_after_loading(
            model.visual, config.model_config, torch.device("cpu")
        )
    vc = hf_config.vision_config
    grid = [[1, 8, 12]]  # one image, 8 x 12 patches
    n = 8 * 12
    pixels = torch.rand(n, 3 * vc.temporal_patch_size * vc.patch_size**2) * 2 - 1
    with torch.no_grad(), set_current_vllm_config(config):
        got = model.visual(pixels, grid_thw=grid).float()
        ref = _hf_reference(hf_config, sd)
        want = ref(pixels, grid_thw=torch.tensor(grid)).pooler_output.float()
    assert got.shape == (n // vc.spatial_merge_size**2, vc.out_hidden_size)
    assert got.shape == want.shape
    # fp32: vLLM and transformers resample the position table in different
    # float steps (about 3e-4 relative), so the bound is 1e-3.
    tol = 1e-3 if dtype == torch.float32 else 2e-2
    err = (got - want).abs().max().item()
    assert torch.isfinite(got).all() and err <= tol * max(
        1.0, want.abs().max().item()
    ), err


def check_processor(switch: str) -> None:
    """vLLM's processor expands an image prompt from a model folder without
    video_preprocessor_config.json, the processor registration (switch "on")
    being what makes that folder load."""
    import os
    import shutil

    import numpy as np
    from PIL import Image

    os.environ["VLLM_SM70_QWEN4_PROCESSOR"] = "1" if switch == "on" else "0"
    import vllm_sm70

    vllm_sm70.register()
    from vllm.engine.arg_utils import EngineArgs
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing import ProcessorInputs, TimingContext

    path = pathlib.Path(tempfile.mkdtemp())
    for name in ("config.json", "preprocessor_config.json", "processor_config.json"):
        shutil.copy(qwen4_tiny.DATA / name, path / name)
    write_tokenizer(path)
    model_config = EngineArgs(model=str(path), dtype="float16").create_model_config()
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    tokenizer = processor.info.get_tokenizer()
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 256, (256, 320, 3), dtype=np.uint8))
    prompt = tokenizer.encode("describe " + " ".join(SPECIAL[:3]))
    try:
        out = processor.apply(
            ProcessorInputs(prompt, processor.info.parse_mm_data({"image": [image]})),
            TimingContext(enabled=False),
        )
    except RuntimeError as e:
        assert switch == "off" and "Failed to load the processor" in str(e), e
        return
    assert switch == "on"
    # 256 x 320 pixels: 16 x 20 patches of 16, 8 x 10 tokens after the 2 x 2 merge.
    pad = tokenizer.convert_tokens_to_ids(SPECIAL[1])
    assert out["prompt_token_ids"].count(pad) == 80
    data = out["mm_kwargs"].get_data()
    assert data["image_grid_thw"].tolist() == [[1, 16, 20]]
    assert tuple(data["pixel_values"].shape) == (320, 3 * 2 * 16 * 16)


if __name__ == "__main__":
    checks = {
        "load": check_load,
        "forward": check_forward,
        "processor": check_processor,
    }
    checks[sys.argv[1]](*sys.argv[2:])
    print("OK")
