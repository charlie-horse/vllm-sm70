# SPDX-License-Identifier: Apache-2.0
"""ModelOpt W4A16_NVFP4 dense linear on SM70 (TurboMind W4A16).

``ModelOptNvFp4Sm70LinearMethod``, plus a ``LINEAR_METHOD_BUILDERS
["W4A16_NVFP4"]`` builder that returns it only when
``vllm_sm70.platform.is_sm70_ready()``; on any other device the builder
falls through to upstream's ``ModelOptLinearMethod``. Upstream's W4A16
path picks Marlin on cc 7.0, which needs SM75+. Parameters come from
upstream's own ``KNvfp4Static`` scheme, so names, dtypes, shapes and the
NaN sentinel match upstream's loader; only kernel selection, post-load
preparation and apply differ. Ops are reached only through
``vllm_sm70.ops.tm``. No op takes a global scale: ``format_nvfp4_scales``
folds weight_scale_2 into the fp16 scales before prepare.
Kill: VLLM_SM70_MODELOPT_NVFP4_GEMV=0 drops the M<=2 GEMV;
VLLM_SM70_QUANT=0 drops the whole route. Online ``--quantization fp8`` has
no SM70 path: upstream refuses it on cc 7.0 (tests/quant/test_m3_nvfp4_linear.py)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import Parameter
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    register_weight_loader_v2_supported_method,
)
from vllm.model_executor.layers.quantization import modelopt as up_modelopt
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Static

from vllm_sm70.config import sm70_config

logger = init_logger("vllm.sm70.quant.nvfp4")

ALGO = "W4A16_NVFP4"
NVFP4_GROUP_SIZE = 16
# SM70 packed NVFP4 GEMM needs complete 32-column tiles.
NVFP4_OUTPUT_ALIGNMENT = 32
STATE_ATTR = "_sm70_turbomind_linear"
GEMM_OP = "nvfp4_gemm_sm70_out"
GEMV_OP = "nvfp4_tm_gemv_dispatch_sm70_out"
PREPARE_OP = "nvfp4_sm70_prepare"

# Per-rank (K, N) of the Flint ModelOpt W4A16 dense layers at TP2: qkv, o,
# shared-expert gate/up and down, dense-MLP gate/up and down. The GEMV launch
# table in the GEMV kernel is tuned for exactly these.
MODELOPT_NVFP4_GEMV_SHAPES = frozenset(
    {
        (2048, 2560),
        (2048, 2048),
        (2048, 1024),
        (512, 2048),
        (2048, 6144),
        (3072, 2048),
    }
)
_FP16_MAX = 65504.0


# --------------------------------------------------------------------------
# TurboMind op surface
# --------------------------------------------------------------------------
def _tm():
    """TurboMind op wrappers (imported lazily)."""
    from vllm_sm70.ops import tm  # type: ignore[import-not-found]

    return tm


def has_tm_op(name: str) -> bool:
    try:
        tm = _tm()
    except ImportError:
        return False
    probe = getattr(tm, "has_op", None)
    if callable(probe):
        return bool(probe(name))
    return callable(getattr(tm, name, None))


# --------------------------------------------------------------------------
# Layer state
# --------------------------------------------------------------------------
@dataclass
class SM70TurboMindLinearState:
    """Prepared TurboMind operands of one linear.

    NVFP4 only. ``provider`` is "gemm" or "tm_gemv".
    """

    weight: torch.Tensor
    scales: torch.Tensor
    group_size: int
    k_ld: int
    q_ld: int
    output_size: int
    padded_output_size: int = 0
    tm_gemv: bool = False
    tm_gemv_scale_shift: int = 14

    @property
    def provider(self) -> str:
        return GEMV_OP if self.tm_gemv else GEMM_OP


def has_prepared_linear(layer: torch.nn.Module) -> bool:
    return getattr(layer, STATE_ATTR, None) is not None


def _store_state(
    layer: torch.nn.Module,
    weight: torch.Tensor,
    scales: torch.Tensor,
    meta: torch.Tensor | None,
    group_size: int,
    output_size: int,
    padded_output_size: int = 0,
) -> SM70TurboMindLinearState:
    state = SM70TurboMindLinearState(
        weight=weight,
        scales=scales,
        group_size=group_size,
        k_ld=0 if meta is None else int(meta[0]),
        q_ld=0 if meta is None else int(meta[1]),
        output_size=output_size,
        padded_output_size=padded_output_size,
    )
    setattr(layer, STATE_ATTR, state)
    return state


# --------------------------------------------------------------------------
# Unpack / format
# --------------------------------------------------------------------------
def _get_u4_slices(x: torch.Tensor, dtype: torch.dtype) -> list[torch.Tensor]:
    if x.dtype == torch.int32:
        count = 8
    elif x.dtype == torch.uint8:
        count = 2
    else:
        raise TypeError(f"expected int32 or uint8 packed int4 tensor, got {x.dtype}")
    xs = []
    for _ in range(count):
        xs.append((x & 15).to(dtype))
        x = x >> 4
    return xs


def unpack_fp4_weight(weight_packed: torch.Tensor) -> torch.Tensor:
    """[N, K/2] u8 (low nibble = even k) -> [K, N] u8 E2M1 codes.

    """
    if weight_packed.dim() > 2:
        weight_packed = torch.flatten(weight_packed, start_dim=-2)
    xs = _get_u4_slices(weight_packed, torch.uint8)
    weight = torch.flatten(torch.stack(xs, dim=-1), start_dim=-2)
    return weight.t().contiguous()


def format_nvfp4_scales(
    weight_scale: torch.Tensor, weight_global_scale: torch.Tensor
) -> torch.Tensor:
    """[N, K/16] E4M3 block scales x FP32 global -> [K/16, N] FP16.

    ModelOpt stores the global scale as amax / (6 * 448), and TurboMind
    combines block * global, so there is no reciprocal. The global is a
    scalar, or one value per output row ([N], see ``row_global_scales``).
    """
    return (
        (weight_scale.t().to(torch.float32) * weight_global_scale.to(torch.float32))
        .to(torch.float16)
        .contiguous()
    )


def row_global_scales(layer: torch.nn.Module) -> torch.Tensor | None:
    """[N] FP32 global scale of each output row, or None when every part of
    a fused linear (q/k/v, gate/up) has the same ``weight_scale_2``.

    Upstream keeps only the largest global of the parts. Each output column
    of the folded FP16 scales can carry its own global, so the parts keep
    theirs exactly. Read before upstream's process retires the parameter.
    """
    globals_ = layer.weight_scale_2.data.to(torch.float32).reshape(-1)
    if globals_.numel() <= 1 or bool((globals_ == globals_[0]).all()):
        return None
    widths = torch.tensor(list(layer.logical_widths), device=globals_.device)
    if widths.numel() != globals_.numel():
        raise ValueError(
            f"{globals_.numel()} global scales for {widths.numel()} output parts"
        )
    return globals_.repeat_interleave(widths)


def _pad_output(
    qweight: torch.Tensor, scales: torch.Tensor, output_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    # No gated-SiLU interleave here.
    padded = (
        (output_size + NVFP4_OUTPUT_ALIGNMENT - 1) // NVFP4_OUTPUT_ALIGNMENT
    ) * NVFP4_OUTPUT_ALIGNMENT
    if padded == output_size:
        return qweight, scales, padded
    padded_qweight = qweight.new_zeros((qweight.size(0), padded))
    padded_scales = scales.new_zeros((scales.size(0), padded))
    padded_qweight[:, :output_size].copy_(qweight)
    padded_scales[:, :output_size].copy_(scales)
    return padded_qweight, padded_scales, padded


def prepare_nvfp4_linear(
    layer: torch.nn.Module, row_globals: torch.Tensor | None = None
) -> SM70TurboMindLinearState:
    """Repack a loaded ModelOpt NVFP4 linear into TurboMind operands.

    No gated-SiLU interleave and no prescale. Expects ``layer.weight`` [N, K/2] u8,
    ``layer.weight_scale`` [N, K/16] E4M3 and ``layer.weight_global_scale``
    (scalar FP32), all produced by upstream's ``KNvfp4Static.process``.
    ``row_globals`` ([N], from ``row_global_scales``) replaces the scalar.
    """
    if not has_tm_op(PREPARE_OP) or not has_tm_op(GEMM_OP):
        raise RuntimeError(
            "SM70 ModelOpt NVFP4 needs vllm_sm70.ops.tm with "
            f"{PREPARE_OP} and {GEMM_OP} (the TurboMind extension)."
        )
    tm = _tm()
    qweight = unpack_fp4_weight(layer.weight.data)
    global_scale = layer.weight_global_scale if row_globals is None else row_globals
    scales = format_nvfp4_scales(layer.weight_scale.data, global_scale)
    output_size = qweight.size(1)
    qweight, scales, padded = _pad_output(qweight, scales, output_size)
    tm_weight, tm_scales, meta = tm.nvfp4_sm70_prepare(
        qweight,
        scales,
        NVFP4_GROUP_SIZE,
        False,  # group_size, interleave_gated_silu
    )
    return _store_state(
        layer,
        tm_weight,
        tm_scales,
        meta,
        NVFP4_GROUP_SIZE,
        output_size,
        padded_output_size=padded,
    )


# --------------------------------------------------------------------------
# M<=2 GEMV admission
# --------------------------------------------------------------------------
def _tm_gemv_scale_shift(scales: torch.Tensor) -> int:
    """Largest power-of-two prescale (<= 2^14) that keeps FP16 scales finite.

    The GEMV multiplies each FP16 scale by 2^shift and each E2M1 code (an FP16
    pattern worth code * 2^-14) by that, then applies 2^(14 - shift) in FP32.
    With shift 14 every weight equals TurboMind's fp16(code * scale).
    """
    peak = float(scales.abs().amax())
    shift = 14
    while shift > 0 and peak * 2.0**shift > _FP16_MAX:
        shift -= 1
    return shift


def admit_modelopt_nvfp4_gemv(
    state: SM70TurboMindLinearState, *, enabled: bool
) -> bool:
    """Route M <= 2 of a prepared ModelOpt W4A16 linear to the TM GEMV.

    Admitted only for the exact Flint per-rank shapes, plain (non-padded)
    TurboMind NVFP4 operands, and an extension that has the operator. The
    operator keeps TurboMind for M > 2, so CUDA graphs and torch.compile see a
    single opaque call either way.

    ``enabled`` is Sm70Config.nvfp4_gemv; the SM70 device check is the
    builder's job.
    """
    k = int(state.weight.shape[0])
    n = int(state.weight.shape[1]) * 8
    if (
        not enabled
        or state.group_size != NVFP4_GROUP_SIZE
        or state.padded_output_size not in (0, state.output_size)
        or (k, n) not in MODELOPT_NVFP4_GEMV_SHAPES
        or state.k_ld != 32 * k
        or state.q_ld != n
        or state.scales.dtype != torch.float16
        or not has_tm_op(GEMV_OP)
    ):
        return False
    state.tm_gemv_scale_shift = _tm_gemv_scale_shift(state.scales)
    state.tm_gemv = True
    return True


# --------------------------------------------------------------------------
# Apply
# --------------------------------------------------------------------------
def flatten_linear_input(x: torch.Tensor, features: int | None = None) -> torch.Tensor:
    """Keep existing matrix views; flatten only additional batch dimensions."""
    features = x.shape[-1] if features is None else features
    if x.ndim == 2 and features != 0 and x.shape[-1] == features:
        return x
    return x.reshape(-1, features)


def restore_linear_output(
    output: torch.Tensor, x: torch.Tensor, features: int | None = None
) -> torch.Tensor:
    features = output.shape[-1] if features is None else features
    if x.ndim == 2 and output.shape == (x.shape[0], features):
        return output
    return output.reshape(*x.shape[:-1], features)


def _run(state: SM70TurboMindLinearState, x: torch.Tensor, out: torch.Tensor) -> None:
    tm = _tm()
    args = (
        out,
        x,
        state.weight,
        state.scales,
        state.group_size,
        state.k_ld,
        state.q_ld,
    )
    if state.tm_gemv:
        # The operator branches on M itself: GEMV for M <= 2, TurboMind above.
        tm.nvfp4_tm_gemv_dispatch_sm70_out(*args, state.tm_gemv_scale_shift)
    else:
        tm.nvfp4_gemm_sm70_out(*args)


def apply_prepared_linear(
    layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Flatten, dispatch, crop the alignment padding, add bias, reshape.

    Raises:
        TypeError: ``x`` is not float16. The TurboMind W4A16 kernels on SM70
            take FP16 activations only (V100 has no BF16; serve with
            ``--dtype half``).
    """
    state: SM70TurboMindLinearState = getattr(layer, STATE_ATTR)
    if x.dtype != torch.float16:
        raise TypeError(
            f"SM70 NVFP4 TurboMind needs float16 activations, got {x.dtype}; "
            "serve with --dtype half"
        )
    x_2d = flatten_linear_input(x)
    logical_n = state.output_size
    physical_n = state.padded_output_size or logical_n
    out = torch.empty((x_2d.shape[0], physical_n), dtype=x.dtype, device=x.device)
    _run(state, x_2d, out)
    if physical_n != logical_n:
        out = out[:, :logical_n]
    if bias is not None:
        out.add_(bias)
    return restore_linear_output(out, x, logical_n)


# --------------------------------------------------------------------------
# Linear method
# --------------------------------------------------------------------------
@register_weight_loader_v2_supported_method
class ModelOptNvFp4Sm70LinearMethod(LinearMethodBase):
    """ModelOpt W4A16_NVFP4 dense linear on SM70 (TurboMind W4A16).

    Lifecycle mirrors upstream ``ModelOptLinearMethod`` for
    ``resolve("W4A16_NVFP4")`` = (kNvfp4Static, no activation,
    _DROP_INPUT_SCALE), with the kernel replaced.
    """

    # Pre-processed (repacked) weights would bypass the TurboMind repack.
    supports_pre_processed_weights = False

    def __init__(self, quant_config: Any, prefix: str = "") -> None:
        self.quant_config = quant_config
        self.prefix = prefix
        group_size = getattr(quant_config, "group_size", NVFP4_GROUP_SIZE)
        if group_size != NVFP4_GROUP_SIZE:
            raise ValueError(
                f"SM70 NVFP4 TurboMind needs group_size {NVFP4_GROUP_SIZE}, "
                f"got {group_size}"
            )
        self.ctx = up_modelopt.CkptCtx(group_size=group_size)
        self.wkey = up_modelopt.SCHEME_FOR[kNvfp4Static]
        self.fmt = up_modelopt._DROP_INPUT_SCALE
        self.gemv_enabled = bool(
            sm70_config(get_current_vllm_config_or_none()).nvfp4_gemv
        )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        # Same as upstream ModelOptLinearMethod.create_weights up to, but
        # excluding, select_linear_kernel, which would pick
        # Marlin and fail on cc 7.0.
        del input_size, output_size
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = sum(output_partition_sizes)
        shapes = up_modelopt.Shapes(
            output_partition_sizes, input_size_per_partition, params_dtype
        )
        self.wkey.create_weights(
            layer, up_modelopt.WEIGHT, self.ctx, shapes, weight_loader
        )
        self.fmt.extra_weights(layer, shapes, self.ctx, weight_loader)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Upstream lifecycle: NaN sentinel check, global
        # scale -> weight_global_scale, input_scale and weight_scale_2 retired.
        row_globals = row_global_scales(layer)
        if row_globals is not None:
            # Upstream's process would warn about the differing parts; the
            # folded scales below keep each part's own global.
            layer.weight_scale_2.data.fill_(float(row_globals.max()))
            logger.info_once(
                "SM70 ModelOpt NVFP4: fused parts with different global "
                "scales keep each part's own global."
            )
        self.wkey.process(layer, up_modelopt.WEIGHT)
        self.fmt.post_process(layer)
        state = prepare_nvfp4_linear(layer, row_globals)
        if admit_modelopt_nvfp4_gemv(state, enabled=self.gemv_enabled):
            logger.info_once(
                "SM70 ModelOpt NVFP4 W4A16 single-token GEMV enabled for the "
                "Flint dense shapes (VLLM_SM70_MODELOPT_NVFP4_GEMV=0 disables it)."
            )
        else:
            logger.info_once(
                "SM70 ModelOpt NVFP4 single-token GEMV not admitted for K=%d N=%d "
                "(switch %s, K11 op %s); M<=2 uses the TurboMind GEMM.",
                int(state.weight.shape[0]),
                int(state.weight.shape[1]) * 8,
                "on" if self.gemv_enabled else "off",
                "present" if has_tm_op(GEMV_OP) else "absent",
            )
        logger.info_once(
            "SM70 ModelOpt NVFP4 TurboMind dense path enabled "
            "(weight-only; activations remain half)."
        )
        # Free the checkpoint layout.
        layer.weight = Parameter(
            torch.empty(0, dtype=torch.uint8, device=layer.weight.device),
            requires_grad=False,
        )
        layer.weight_scale = Parameter(
            torch.empty(0, dtype=torch.float8_e4m3fn, device=layer.weight_scale.device),
            requires_grad=False,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the prepared TurboMind W4A16 linear (GEMV for M<=2 if admitted).

        Raises:
            TypeError: ``x`` is not float16 (SM70 TurboMind is FP16-only).
        """
        return apply_prepared_linear(layer, x, bias)


# --------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------
_upstream_builder: Callable[..., LinearMethodBase] | None = None


def _fallthrough(config: Any, prefix: str) -> LinearMethodBase:
    """Exactly what upstream build_linear_method does with no builder registered."""
    if _upstream_builder is not None:
        return _upstream_builder(config, prefix)
    spec, ctx, format_scheme = up_modelopt.resolve(ALGO, config, prefix)
    return up_modelopt.ModelOptLinearMethod(spec, ctx, format_scheme)


def build_w4a16_nvfp4(config: Any, prefix: str) -> LinearMethodBase:
    # Readiness (all visible GPUs cc 7.0 and _sm70_C loaded), looked up on
    # the module so tests can patch it.
    from vllm_sm70 import platform as sm70_platform

    if sm70_platform.is_sm70_ready():
        return ModelOptNvFp4Sm70LinearMethod(config, prefix)
    return _fallthrough(config, prefix)


def install_linear_builder() -> None:
    """Install the builder (idempotent; keeps any non-SM70 builder to chain to)."""
    global _upstream_builder
    current = up_modelopt.LINEAR_METHOD_BUILDERS.get(ALGO)
    if (
        current is not None
        and getattr(current, "__name__", "") != build_w4a16_nvfp4.__name__
    ):
        _upstream_builder = current
    up_modelopt.LINEAR_METHOD_BUILDERS[ALGO] = build_w4a16_nvfp4


def uninstall_linear_builder() -> None:
    if getattr(up_modelopt.LINEAR_METHOD_BUILDERS.get(ALGO), "__name__", "") == (
        build_w4a16_nvfp4.__name__
    ):
        if _upstream_builder is not None:
            up_modelopt.LINEAR_METHOD_BUILDERS[ALGO] = _upstream_builder
        else:
            del up_modelopt.LINEAR_METHOD_BUILDERS[ALGO]


def builder_installed() -> bool:
    b = up_modelopt.LINEAR_METHOD_BUILDERS.get(ALGO)
    return getattr(b, "__name__", "") == build_w4a16_nvfp4.__name__ and (
        getattr(b, "__module__", "") == __name__
    )
