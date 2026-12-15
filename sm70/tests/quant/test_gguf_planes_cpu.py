# SPDX-License-Identifier: Apache-2.0
"""GGUF expert planes (vllm_sm70/quant/gguf_planes.py). CPU only.

Random valid Q4_K / Q6_K rows go through pack, unpack and dequantize. The
numpy reference in _gguf_planes_ref.py gives the expected codes and weights.
"""

import _gguf_planes_ref as ref
import numpy as np
import pytest
import torch

from vllm_sm70.quant import gguf_planes as gp

SHAPES = [(2, 32, 256), (3, 64, 512), (1, 256, 2048), (1, 2048, 256), (2, 512, 2048)]
TYPES = [12, 14]


def _raw(gtype, e, n, k, seed=0):
    rng = np.random.default_rng(seed + 7 * gtype + n + k)
    bb = gp.BLOCK_BYTES[gtype]
    raw = rng.integers(0, 256, size=(e, n, k // 256, bb), dtype=np.uint8)
    off = (0, 2) if gtype == 12 else (208,)
    for o in off:
        d = rng.uniform(1e-3, 1e-1, size=(e, n, k // 256)).astype(np.float16)
        raw[..., o : o + 2] = d.view(np.uint8).reshape(e, n, k // 256, 2)
    return torch.from_numpy(raw.reshape(e, n, -1))


def _tiled(x, n, nb, width):
    # rows in lane order: [T, NB, 32, width]
    return x.reshape(n // 32, 32, nb, width)[:, ref.ROWMAP].transpose(0, 2, 1, 3)


@pytest.mark.parametrize("gtype", TYPES)
@pytest.mark.parametrize("e,n,k", SHAPES)
def test_round_trip(gtype, e, n, k):
    raw = _raw(gtype, e, n, k)
    planes = gp.pack_planes(raw, gtype)
    assert planes.dtype == torch.uint8 and planes.is_contiguous()
    assert planes.shape == (e, gp.plane_bytes(gtype, n, k))
    back = gp.unpack_planes(planes, gtype, n, k)
    assert back.dtype == torch.uint8 and back.is_contiguous()
    assert torch.equal(back, raw)


@pytest.mark.parametrize("gtype", TYPES)
@pytest.mark.parametrize("e,n,k", SHAPES)
def test_plane_bytes_equal_raw(gtype, e, n, k):
    assert gp.plane_bytes(gtype, n, k) == n * (k // 256) * gp.BLOCK_BYTES[gtype]
    assert gp.PLANE_TYPES == frozenset({12, 14})


@pytest.mark.parametrize("gtype", TYPES)
@pytest.mark.parametrize("e,n,k", SHAPES)
def test_planes_match_reference(gtype, e, n, k):
    raw = _raw(gtype, e, n, k)
    planes = gp.pack_planes(raw, gtype).numpy()
    nb = k // 256
    for x in range(e):
        rows = raw[x].numpy()
        fmt, q, _, _, _ = ref.decode(rows, gtype)
        codes, high = ref.pack(fmt, q)
        blocks = rows.reshape(n, nb, gp.BLOCK_BYTES[gtype])
        p = planes[x]
        o = n * k // 2
        assert np.array_equal(p[:o], codes)
        if gtype == 12:
            ks = _tiled(blocks[..., 0:16], n, nb, 16).reshape(-1)
            assert np.array_equal(p[o:], ks)
        else:
            assert np.array_equal(p[o : o + n * k // 4], high)
            o += n * k // 4
            ks = _tiled(blocks[..., 192:208], n, nb, 16).reshape(-1)
            assert np.array_equal(p[o : o + 16 * n * nb], ks)
            o += 16 * n * nb
            d = _tiled(blocks[..., 208:210], n, nb, 2).reshape(-1)
            assert np.array_equal(p[o:], d)


@pytest.mark.parametrize("gtype", TYPES)
@pytest.mark.parametrize("e,n,k", SHAPES)
def test_dequantize_matches_kernel_numerics(gtype, e, n, k):
    gguf_quants = pytest.importorskip("gguf.quants")
    raw = _raw(gtype, e, n, k)
    w = gp.dequantize_planes(gp.pack_planes(raw, gtype), gtype, n, k)
    assert w.dtype == torch.float16 and w.shape == (e, n, k)
    for x in range(e):
        rows = raw[x].numpy()
        want = ref.reconstruct(*ref.decode(rows, gtype))
        assert np.array_equal(w[x].numpy().view(np.uint16), want.view(np.uint16))
        g = gguf_quants.dequantize(rows, gtype).astype(np.float32)
        got = w[x].float().numpy()
        tol = 2e-3 * np.abs(g).max() + 1e-6
        np.testing.assert_allclose(got, g, rtol=2e-3, atol=tol)
    w32 = gp.dequantize_planes(gp.pack_planes(raw, gtype), gtype, n, k, torch.float32)
    assert w32.dtype == torch.float32 and torch.equal(w32, w.float())


def test_rejects_bad_shapes():
    with pytest.raises(ValueError):
        gp.plane_bytes(12, 30, 256)
    with pytest.raises(ValueError):
        gp.plane_bytes(12, 32, 200)
    with pytest.raises(ValueError):
        gp.plane_bytes(13, 32, 256)
