# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel rank for vllm-gguf-plugin's fused-column GGUF weights.

The plugin's ``load_qkv_weight`` and ``load_merged_column_weight`` take the
rank from a ``tp_rank`` keyword that vLLM's ``QKVParallelLinear`` and
``MergedColumnParallelLinear`` do not pass (layers/linear.py:978, 1203), so
at TP > 1 every rank loads rank 0's rows. ``install()`` wraps both plugin
methods to pass this process's tensor-parallel rank, as vLLM's own
parameters use (model_executor/parameter.py:63), when the caller gives
none. Without the plugin it does nothing. VLLM_SM70_GGUF_TP_SHARD=0 skips
it.
"""

import functools
import importlib

from vllm.distributed import get_tensor_model_parallel_rank
from vllm.logger import init_logger

from vllm_sm70 import envs

logger = init_logger("vllm.sm70.quant")

_METHODS = ("load_qkv_weight", "load_merged_column_weight")
_MARK = "_vllm_sm70_tp_rank"


def _with_rank(fn):
    @functools.wraps(fn)
    def wrapper(self, loaded_weight, **kwargs):
        kwargs.setdefault("tp_rank", get_tensor_model_parallel_rank())
        return fn(self, loaded_weight, **kwargs)

    setattr(wrapper, _MARK, True)
    return wrapper


def install() -> bool:
    """Wrap the plugin's loaders once. True when they are wrapped."""
    if not envs.VLLM_SM70_GGUF_TP_SHARD:
        logger.info("VLLM_SM70_GGUF_TP_SHARD=0: GGUF fused-column loaders unchanged.")
        return False
    try:
        params = importlib.import_module("vllm_gguf_plugin.quantization.params")
    except ImportError:
        return False
    mixin = params._GGUFParamLoadMixin
    for name in _METHODS:
        fn = getattr(mixin, name)
        if not getattr(fn, _MARK, False):
            setattr(mixin, name, _with_rank(fn))
    return True
