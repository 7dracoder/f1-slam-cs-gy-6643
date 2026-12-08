"""Hybrid motion, audio weight set per clip from the audio-model spread (std/mean of clip distance over models).
Bands chosen on the val seen proxy (span_proxy.py SPREAD=1): audio clearly better below 2% spread, tie at 2-6%,
VO clearly better above 6%.
usage: hybrid_motion3.py vo.npy out.npy w_lo w_mid w_hi aud1.npy aud2.npy ...   (w_* = audio weight per band)"""
import sys, numpy as np
vo = np.load(sys.argv[1], allow_pickle=True).item(); out_p = sys.argv[2]
W = list(map(float, sys.argv[3:6]))
As = [np.load(f, allow_pickle=True).item() for f in sys.argv[6:]]
out = {}; cnt = [0, 0, 0]
for c, m in vo.items():
    n = len(m)
    P = np.array([np.interp(np.arange(n) + 0.5, np.arange(len(A[c])), A[c]) * 0.1 for A in As])
    tot = P.sum(1); sp = tot.std() / max(tot.mean(), 1e-6)
    b = 0 if sp < 0.02 else (1 if sp < 0.06 else 2); cnt[b] += 1; w = W[b]
    d = np.hypot(m[:, 0], m[:, 1]); dn = (1 - w) * d + w * P.mean(0)
    s = dn / np.maximum(d, 1e-6); mm = m.copy(); mm[:, 0] *= s; mm[:, 1] *= s
    out[c] = mm.astype(np.float32)
np.save(out_p, out, allow_pickle=True); print('wrote', out_p, 'band counts', cnt)
