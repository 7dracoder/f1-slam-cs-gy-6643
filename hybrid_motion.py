"""Motion dict with VO direction/yaw and audio speed for the step length.
usage: hybrid_motion.py 'vo_glob' aud.npy out.npy [w_audio=1.0]"""
import sys, glob, numpy as np
vo = {}
for f in sorted(glob.glob(sys.argv[1])): vo.update(np.load(f, allow_pickle=True).item())
A = np.load(sys.argv[2], allow_pickle=True).item(); w = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
out = {}; miss = 0
for c, m in vo.items():
    if isinstance(m, list): m = m[0]
    if c not in A: out[c] = m; miss += 1; continue
    p = A[c]; n = len(m)
    # step k spans frames k -> k+1 : mean of speeds at both ends
    pk = np.interp(np.arange(n) + 0.5, np.arange(len(p)), p) * 0.1
    d = np.hypot(m[:, 0], m[:, 1]); d_new = (1 - w) * d + w * pk
    s = d_new / np.maximum(d, 1e-6)
    mm = m.copy(); mm[:, 0] *= s; mm[:, 1] *= s
    out[c] = mm.astype(np.float32)
np.save(sys.argv[3], out, allow_pickle=True); print('wrote', sys.argv[3], len(out), 'missing audio', miss)
