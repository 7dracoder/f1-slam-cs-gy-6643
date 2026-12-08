"""Fuse the retrieval start (lfit) with map heading matching: argmin over s of
  heading_cost(s)/TAU + (s - s_lfit)^2 / (2 SIG^2), searched within +-60 m. Span kept (shifted with the start).
sim: lap-honest or car-out lfit output (env IN) with truth; reports ss before/after for several SIG."""
import os, numpy as np, pandas as pd
from metric import TR
from mapmatch import MAPS
import unseen_graph as UG, consensus as CS
C = '/Volumes/T9/f1-work/cho/'
R = pd.read_pickle(os.environ.get('IN', C + 'lfit_carout.pkl'))
mo = np.load(C + 'hyb_lap_1.0.npy', allow_pickle=True).item()
tel = np.load('tel10.npy', allow_pickle=True).item()
TAU = float(os.environ.get('TAU', 0.02)); SHIFT = float(os.environ.get('SHIFT', 6))
out = {s: [] for s in (0, 3, 5, 8, 12)}
for _, r in R.iterrows():
    k = r.k; Lm = TR[k][2]; n = len(tel[r.clip_id])
    d, th = UG.clip_series(mo[r.clip_id], n)
    cc = CS.cost_curve(k, d, th, 1.0)
    sg = np.arange(len(cc)) * CS.STEP + SHIFT
    s_l = r.fs * Lm
    win = np.abs(sg - s_l) < 60
    ok = win & np.isfinite(cc)
    for sig in out:
        if sig == 0 or ok.sum() == 0: s_new = s_l
        else:
            obj = np.where(ok, cc / TAU + (sg - s_l) ** 2 / (2 * sig ** 2), np.inf); s_new = sg[np.argmin(obj)]
        es = abs(s_new - r.tfs * Lm); out[sig].append(max(0, 1 - es / 100))
for sig, v in out.items(): print('SIG', sig, 'ss %.4f' % np.mean(v))
