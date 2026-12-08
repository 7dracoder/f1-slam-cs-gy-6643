"""Map-derived heading pseudo-labels for confidently placed val clips (test-time adaptation of VO).
target per step: [teacher dx, teacher dy, map heading change along s(t)].
usage: pseudo.py placements.pkl out.npy maxcost"""
import sys
from fuse import *
R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; MAXC = float(sys.argv[3])
import os; vo = np.load(os.environ.get('TEACH', 'vo_validation_b.npy'), allow_pickle=True).item()
lab = {}; st = {'seen': 0, 'unseen': 0}
for r in R.itertuples():
    m = vo[r.clip_id]
    D = vo_solve(m, r.T, k=r.track, fs=r.fs, win=30)
    if D['cost'] > MAXC: continue
    c, k, s0, a = D['res'][0]
    sg, mth, L, fr = MAPS[k]
    d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
    th = np.interp(s0 + a * d, sg, mth)
    y = m.copy(); y[:, 2] = np.diff(th)
    lab[r.clip_id] = y.astype(np.float32); st['unseen' if k in UNSEEN else 'seen'] += 1
np.save(out, lab, allow_pickle=True); print(st)
