"""CHO: independent end placement for span. After consensus (cho3h.pkl), heading-match only the second half of each
clip within +-40 m of its predicted position; end2 = matched half-start + remaining distance. Fuse span estimates."""
import numpy as np, pandas as pd, unicodedata
from mapmatch import MAPS
import unseen_graph as UG, consensus as CS
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
R = pd.read_pickle('/Volumes/T9/f1-work/cho/cho3h.pkl')
mo = np.load('/Volumes/T9/f1-work/cho/hyb2_cho_1.0.npy', allow_pickle=True).item()
rows = []
for _, r in R.iterrows():
    c = r.clip_id; k = r.k; sg, th, Lm, fr = MAPS[k]
    d, h = UG.clip_series(mo[c], len(tel[c])); n = len(d); hlf = n // 2
    dd = d[hlf:] - d[hlf]; hh = h[hlf:]
    cc = CS.cost_curve(k, dd, hh, 1.0); grid = np.arange(len(cc)) * CS.STEP + 6
    pred = r.s0 + d[hlf]
    ok = (np.abs(grid - pred) < 40) & np.isfinite(cc)
    if not ok.any(): continue
    s_half = grid[np.where(ok)[0][np.argmin(cc[ok])]]
    T = r['T']; tk = np.arange(n) * 0.1; dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
    span_a = dT; span_h = (s_half - r.s0) + (dT - d[hlf])
    true = r.true_span
    rows.append((span_a - true, span_h - true))
E = np.array(rows)
for w in (0, 0.2, 0.3, 0.5):
    e = (1 - w) * E[:, 0] + w * E[:, 1]
    print('w %.1f span sn %.4f  med|e| %.2f' % (w, np.maximum(0, 1 - np.abs(e) / 60).mean(), np.median(np.abs(e))))
