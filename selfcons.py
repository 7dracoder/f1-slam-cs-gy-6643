"""Label-free self-consistency: for strong val-val frame matches, compare the along-track positions
two clips' predictions imply. usage: selfcons.py sub.csv [sub2.csv ...]"""
import sys, numpy as np, pandas as pd, json
from metric import TR
from fuse import UNSEEN
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
I, S = zv['I'][:, :3], zv['S'][:, :3].astype(np.float32)
cl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); fi = np.arange(len(cl)) - st[cl]
dur = json.load(open('durations.json'))
TH = float(sys.argv[-1]) if sys.argv[-1].replace('.', '').isdigit() else 0.95
for f in [a for a in sys.argv[1:] if a.endswith('.csv')]:
    s = pd.read_csv(f).set_index('clip_id').loc[vid]
    trk = s.track.values; fs, fe = s.fraction_start.values, s.fraction_end.values
    T = np.array([dur[c] - 0.02 for c in vid])
    # frame position: linear in time (approximation, same for both files)
    pos = fs[cl] + (fe - fs)[cl] * np.minimum(fi * 0.1 / T[cl], 1)
    out = {}
    for j in range(3):
        b = I[:, j]; ok = (S[:, j] > TH) & (cl[b] != cl) & (trk[cl] == trk[cl[b]])
        a_ = np.where(ok)[0]; L = np.array([TR[k][2] for k in trk[cl[a_]]])
        e = np.abs(pos[a_] - pos[b[ok]]) * L
        uns = np.isin(trk[cl[a_]], list(UNSEEN))
        for nm, m in (('seen', ~uns), ('unseen', uns)):
            out.setdefault(nm, []).append(e[m])
    for nm, v in out.items():
        e = np.concatenate(v)
        print(f, nm, 'pairs', len(e), 'median %.2f  mean(clip100) %.2f  frac>30m %.3f' % (np.median(e), np.minimum(e, 100).mean(), (e > 30).mean()))
