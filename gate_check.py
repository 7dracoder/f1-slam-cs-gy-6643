"""Seen val clips where lfit and the base (flow) start differ by more than 40 m: which is right? Independent cue:
map heading-match cost (VO yaw + audio distance) at each candidate start. Writes the ungated alternative."""
import json, numpy as np, pandas as pd
from metric import TR
from mapmatch import MAPS
from fuse import UNSEEN
import unseen_graph as UG, consensus as CS
a = pd.read_csv('/Volumes/T9/f1-work/experiments/sub_optical_flow_fusion.csv').set_index('clip_id')
b = pd.read_csv('sub_A7_nogate.csv').set_index('clip_id')
mo = np.load('/Volumes/T9/f1-work/cho/hyb9_val_s.npy', allow_pickle=True).item()
zv = np.load('knn_vv.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']; n_of = dict(zip(vid, vc))
L = a.track.map(lambda k: TR[k][2]); m = (~a.track.isin(UNSEEN)) & ((a.fraction_start - b.fraction_start).abs() * L > 40)
print('clips differing >40 m:', m.sum())
win = []
for c in a.index[m]:
    k = a.track[c]; sg, th, Lm, fr = MAPS[k]
    d, h = UG.clip_series(mo[c], int(n_of[c])); cc = CS.cost_curve(k, d, h, 1.0)
    def cost(f):
        s = np.interp(f, fr, sg); i = int(round(s / CS.STEP))
        lo, hi = max(0, i - 3), min(len(cc), i + 4); v = cc[lo:hi]
        return np.nanmin(v) if np.isfinite(v).any() else np.nan
    ca, cb = cost(a.fraction_start[c]), cost(b.fraction_start[c])
    win.append((c, ca, cb, np.nanmin(cc)))
W = pd.DataFrame(win, columns=['c', 'flow', 'lfit', 'best'])
print('heading cost lower for lfit: %.3f ; for flow: %.3f ; nan %d' % ((W.lfit < W.flow).mean(), (W.flow < W.lfit).mean(), W.isna().any(axis=1).sum()))
print(W[['flow', 'lfit', 'best']].median().round(4).to_dict())
