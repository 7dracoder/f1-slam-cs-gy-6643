"""Seen clips of cars rare in train (val share >= 0.5): fuse the lfit start with map heading matching
(objective cost/TAU + (s - s_lfit)^2 / (2 SIG^2) within +-60 m; car-out sim: start .9270 -> .9286 at SIG 5,
while it hurts familiar cars, so those are left alone). End moves with the start; path points shift along the map.
usage: fuse_heading_val.py in.csv motion.npy out.csv [SIG]"""
import sys, numpy as np, pandas as pd
from metric import TR, map_xy
from mapmatch import MAPS
from fuse import UNSEEN
import unseen_graph as UG, consensus as CS
S_ = pd.read_csv(sys.argv[1]).set_index('clip_id'); mo = np.load(sys.argv[2], allow_pickle=True).item(); out = sys.argv[3]
SIG = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0; TAU = 0.02; SHIFT = 6.0
cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
spl = np.load('/Volumes/T9/f1-work/clipemb.npz')['split']
Vn = pd.Series(cz['lab'][spl == 'validation']).value_counts(); Tn = pd.Series(cz['lab'][spl == 'train']).value_counts()
share = (Vn / (Vn + Tn.reindex(Vn.index).fillna(0))).to_dict()
zv = np.load('knn_vv.npz', mmap_mode='r'); n_of = dict(zip(zv['vid'], zv['vc']))
n = 0; moved = []
for c, r in S_.iterrows():
    k = r.track
    if k in UNSEEN or share.get(CAR[c], 0) < 0.5: continue
    sg, th, Lm, fr = MAPS[k]
    d, h = UG.clip_series(mo[c], int(n_of[c])); cc = CS.cost_curve(k, d, h, 1.0)
    grid = np.arange(len(cc)) * CS.STEP + SHIFT
    s_l = np.interp(r.fraction_start, fr, sg)
    ok = (np.abs(grid - s_l) < 60) & np.isfinite(cc)
    if not ok.any(): continue
    obj = np.where(ok, cc / TAU + (grid - s_l) ** 2 / (2 * SIG ** 2), np.inf); s_new = grid[np.argmin(obj)]
    ds = s_new - s_l
    if ds == 0: continue
    f0 = np.interp(s_new, sg, fr); f1 = np.interp(np.interp(r.fraction_end, fr, sg) + ds, sg, fr)
    S_.at[c, 'fraction_start'] = float(np.clip(f0, 0, 1)); S_.at[c, 'fraction_end'] = float(np.clip(max(f1, f0), 0, 1))
    n += 1; moved.append(abs(ds))
print('moved', n, 'median shift %.2f m' % np.median(moved))
S_.reset_index()[pd.read_csv('sample_submission.csv').columns].to_csv(out, index=False); print('wrote', out)
