# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numpy reference for GGUF Q4_K / Q6_K codes, packing and weights.

Ported from 1Cat-vLLM `gguf_dmv13_dense.py` (commit 4d57473), cut to the
two types the planes use. `decode` gives integer codes and scales per row,
`pack` lays the codes out for the kernel, `reconstruct` builds the fp16
weights the kernel computes.
"""

import numpy as np

Q4K, Q6K = 0, 2
T_Q4_K, T_Q6_K = 12, 14


def _f16(b):
    return np.ascontiguousarray(b).view(np.float16).astype(np.float32)


def _k_scales(sc12):
    sc = np.empty(sc12.shape[:-1] + (8,), np.uint8)
    mn = np.empty_like(sc)
    for j in range(4):
        sc[..., j] = sc12[..., j] & 63
        mn[..., j] = sc12[..., j + 4] & 63
    for j in range(4, 8):
        sc[..., j] = (sc12[..., j + 4] & 0xF) | ((sc12[..., j - 4] >> 6) << 4)
        mn[..., j] = (sc12[..., j + 4] >> 4) | ((sc12[..., j] >> 6) << 4)
    return sc.astype(np.float32), mn.astype(np.float32)


def decode(raw, gtype):
    """Raw rows -> (format, codes, scales, minima or None, group size)."""
    N = raw.shape[0]
    if gtype == T_Q4_K:
        b = raw.reshape(N, -1, 144)
        nb = b.shape[1]
        d = _f16(b[..., 0:2])[..., 0]
        dmin = _f16(b[..., 2:4])[..., 0]
        sc, mn = _k_scales(b[..., 4:16])
        qs = b[..., 16:144]
        q = np.empty((N, nb, 256), np.uint8)
        for i in range(4):
            c = qs[..., 32 * i : 32 * i + 32]
            q[..., 64 * i : 64 * i + 32] = c & 0xF
            q[..., 64 * i + 32 : 64 * i + 64] = c >> 4
        s = d[..., None] * sc
        m = -dmin[..., None] * mn
        return Q4K, q.reshape(N, -1), s.reshape(N, -1), m.reshape(N, -1), 32
    if gtype == T_Q6_K:
        b = raw.reshape(N, -1, 210)
        nb = b.shape[1]
        ql, qh = b[..., 0:128], b[..., 128:192]
        sc = b[..., 192:208].view(np.int8).astype(np.float32)
        d = _f16(b[..., 208:210])[..., 0]
        q = np.empty((N, nb, 256), np.uint8)
        for n in range(2):
            low = ql[..., 64 * n : 64 * n + 64]
            h = qh[..., 32 * n : 32 * n + 32]
            o = 128 * n
            q[..., o : o + 32] = (low[..., :32] & 0xF) | (((h >> 0) & 3) << 4)
            q[..., o + 32 : o + 64] = (low[..., 32:] & 0xF) | (((h >> 2) & 3) << 4)
            q[..., o + 64 : o + 96] = (low[..., :32] >> 4) | (((h >> 4) & 3) << 4)
            q[..., o + 96 : o + 128] = (low[..., 32:] >> 4) | (((h >> 6) & 3) << 4)
        s = d[..., None] * sc
        return Q6K, q.reshape(N, -1), s.reshape(N, -1), None, 16
    raise ValueError(gtype)


def reconstruct(fmt, q, s, m, gs):
    """fp16 weights exactly as the kernel builds them."""
    s16 = s.astype(np.float16).astype(np.float32)
    if fmt == Q4K:
        w = (
            q.astype(np.float32).reshape(q.shape[0], -1, gs) * s16[..., None]
            + m.astype(np.float16).astype(np.float32)[..., None]
        ).astype(np.float16)
    else:
        w = (
            (q.astype(np.float32) - 32).reshape(q.shape[0], -1, gs) * s16[..., None]
        ).astype(np.float16)
    return w.reshape(q.shape[0], -1)


ROWMAP = np.array(
    [((L >> 2) & 3) * 8 + (L & 3) + (4 if L & 16 else 0) for L in range(32)]
)


def pack(fmt, q):
    """Return (codes, high) uint8 arrays laid out for the kernel."""
    N, K = q.shape
    T = (N + 31) // 32
    Sp = (K + 31) // 32
    G = (Sp + 3) // 4
    qp = np.zeros((T * 32, Sp * 32), np.uint8)
    qp[:N, :K] = q
    Q = qp.reshape(T, 32, Sp, 32)[:, ROWMAP].astype(np.uint32)
    lo = Q & 0xF
    regs = np.zeros((T, 32, Sp, 4), np.uint32)
    for c in range(4):
        for j in range(4):
            regs[..., c] |= lo[..., 8 * c + 2 * j] << (4 * j)
            regs[..., c] |= lo[..., 8 * c + 2 * j + 1] << (4 * j + 16)
    codes = regs.transpose(0, 2, 1, 3)
    high = np.zeros(0, np.uint8)
    if fmt == Q6K:
        hb = (Q >> 4) & 3
        H = np.zeros((T, 32, Sp, 2), np.uint32)
        for c in range(4):
            for j in range(4):
                p = 2 * (4 * (c & 1) + j)
                H[..., c >> 1] |= hb[..., 8 * c + 2 * j] << p
                H[..., c >> 1] |= hb[..., 8 * c + 2 * j + 1] << (16 + p)
        high = H.reshape(T, 32, G, 2, 4).transpose(0, 2, 3, 1, 4)

    def f(a):
        return np.ascontiguousarray(a).astype(np.uint32).view(np.uint8).reshape(-1)

    return f(codes), (f(high) if high.size else high)
