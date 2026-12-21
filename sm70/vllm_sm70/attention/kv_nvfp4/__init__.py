# SPDX-License-Identifier: Apache-2.0
"""NVFP4 KV cache shared by the SM70 attention paths.

  format.py      the NVFP4 format and the per-head byte layout (KVHeads)
  triton_ops.py  Triton forms of the format (quantize-store, load)
  reference.py   torch references of the paged cache write and attention
  kernels.py     Triton paged cache write and attention

Importing this package does not import vLLM; kernels.py does.
"""
