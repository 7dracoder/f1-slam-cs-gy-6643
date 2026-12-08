"""Hybrid motion with per-clip audio reliability: audio = mean of several audio model dicts; where the models
disagree on the clip distance by more than THR (relative spread), the audio weight drops to W_LOW.
usage: hybrid_motion2.py vo.npy out.npy w_high w_low thr aud1.npy aud2.npy ..."""
import sys, numpy as np
vo = np.load(sys.argv[1], allow_pickle=True).item(); out_p = sys.argv[2]
wh, wl, thr = map(float, sys.argv[3:6])
As = [np.load(f, allow_pickle=True).item() for f in sys.argv[6:]]
out = {}; low = 0
for c, m in vo.items():
    n = len(m); P = []
    for A in As:
        p = A[c]; P.append(np.interp(np.arange(n) + 0.5, np.arange(len(p)), p) * 0.1)
    P = np.array(P); tot = P.sum(1); spread = tot.std() / max(tot.mean(), 1e-6)
    w = wh if spread <= thr else wl; low += spread > thr
    d = np.hypot(m[:, 0], m[:, 1]); dn = (1 - w) * d + w * P.mean(0)
    s = dn / np.maximum(d, 1e-6); mm = m.copy(); mm[:, 0] *= s; mm[:, 1] *= s
    out[c] = mm.astype(np.float32)
np.save(out_p, out, allow_pickle=True); print('wrote', out_p, len(out), 'low-reliability clips', low)
