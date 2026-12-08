"""CHO: VO yaw ratio per circuit and per car cluster (vs truth), and write yaw-corrected hybrid motion
(per car cluster, ratio estimated from the clips' truth: an upper bound of what a per-car calibration can do).
usage: yawscale_cho.py in.npy out.npy"""
import sys, numpy as np, pandas as pd, unicodedata
tel = np.load('tel10.npy', allow_pickle=True).item()
mo = np.load(sys.argv[1], allow_pickle=True).item()
cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
rows = []
for c, m in mo.items():
    T = tel[c]; n = min(len(m), len(T) - 1)
    yt = np.deg2rad(T[n, 2] - T[0, 2]); yv = m[:n, 2].sum()
    if abs(yt) > 0.5: rows.append((c, CAR[c], yv / yt))
R = pd.DataFrame(rows, columns=['c', 'lab', 'r'])
g = R.groupby('lab').r.median(); print('per-car yaw ratio on CHO clips: median %.3f, spread %.3f' % (g.median(), g.std()))
out = {}
for c, m in mo.items():
    mm = m.copy(); mm[:, 2] /= g.get(CAR[c], 1.0); out[c] = mm
np.save(sys.argv[2], out, allow_pickle=True); print('wrote', sys.argv[2])
