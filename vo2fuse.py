"""Fuse gap-1 and gap-5 VO predictions by least squares on heading and distance.
usage: vo2fuse.py in.npy out.npy [w5]"""
import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
W5 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0  # weight of a gap-5 equation relative to gap-1
G = 5


def ls_chain(n, a1, a5):
    """unknowns v_0..v_{n-1}, v_0 = 0; v_{k+1}-v_k=a1, v_{k+5}-v_k=a5"""
    rows = len(a1) + len(a5) + 1
    A = np.zeros((rows, n)); b = np.zeros(rows); w = np.ones(rows)
    r = 0
    for k, v in enumerate(a1): A[r, k + 1] = 1; A[r, k] = -1; b[r] = v; r += 1
    for k, v in enumerate(a5): A[r, k + G] = 1; A[r, k] = -1; b[r] = v; w[r] = W5; r += 1
    A[r, 0] = 1; w[r] = 10
    sw = np.sqrt(w)
    return np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]


d = np.load(src, allow_pickle=True).item(); out = {}
for c, (m1, m5) in d.items():
    n = len(m1) + 1
    if len(m5) == 0: out[c] = m1; continue
    th = ls_chain(n, m1[:, 2], m5[:, 2])
    dist = ls_chain(n, np.hypot(m1[:, 0], m1[:, 1]), np.hypot(m5[:, 0], m5[:, 1]))
    s = np.diff(dist); phi = np.arctan2(m1[:, 1], m1[:, 0])
    out[c] = np.stack([s * np.cos(phi), s * np.sin(phi), np.diff(th)], 1).astype(np.float32)
np.save(dst, out, allow_pickle=True); print(len(out))
