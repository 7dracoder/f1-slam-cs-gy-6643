"""A8: gated lfit file (A7) plus, for seen clips where ungated lfit and the base start differ by >40 m, take the
ungated lfit row when its map heading-match cost is lower (76% of 190 disputes; on the sim, lfit wins such
disputes: start error 8 m vs 41 m). usage: dispute_merge.py gated.csv ungated.csv base.csv motion.npy out.csv"""
import sys, numpy as np, pandas as pd
from metric import TR
from mapmatch import MAPS
from fuse import UNSEEN
import unseen_graph as UG, consensus as CS
g = pd.read_csv(sys.argv[1]).set_index('clip_id'); u = pd.read_csv(sys.argv[2]).set_index('clip_id'); a = pd.read_csv(sys.argv[3]).set_index('clip_id')
mo = np.load(sys.argv[4], allow_pickle=True).item(); out = sys.argv[5]
zv = np.load('knn_vv.npz', mmap_mode='r'); n_of = dict(zip(zv['vid'], zv['vc']))
L = a.track.map(lambda k: TR[k][2]); m = (~a.track.isin(UNSEEN)) & ((a.fraction_start - u.fraction_start).abs() * L > 40)
O = g.copy(); n = 0
for c in a.index[m]:
    k = a.track[c]; sg, th, Lm, fr = MAPS[k]
    d, h = UG.clip_series(mo[c], int(n_of[c])); cc = CS.cost_curve(k, d, h, 1.0)
    def cost(f):
        i = int(round(np.interp(f, fr, sg) / CS.STEP)); v = cc[max(0, i - 3):i + 4]
        return np.nanmin(v) if np.isfinite(v).any() else np.inf
    if cost(u.fraction_start[c]) < cost(g.fraction_start[c]): O.loc[c] = u.loc[c]; n += 1
print('disputes', m.sum(), 'switched to ungated lfit', n)
O = O.reset_index()[pd.read_csv('sample_submission.csv').columns]
assert len(O) == 10440 and not O.isna().any().any(); O.to_csv(out, index=False); print('wrote', out)
