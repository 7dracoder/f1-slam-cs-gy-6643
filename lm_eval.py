"""Score learned map-matcher curves on CHO: argmax start error vs the heading-cost argmax, and the combined cost
heading/TAU - BETA*logp (argmax). usage: lm_eval.py curves.npy"""
import sys, numpy as np, pandas as pd, unicodedata
from mapmatch import MAPS
import unseen_graph as UG, consensus as CS
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
LP = np.load(sys.argv[1], allow_pickle=True).item()
mo = np.load('/Volumes/T9/f1-work/cho/hyb2_cho_1.0.npy', allow_pickle=True).item()
tel = np.load('tel10.npy', allow_pickle=True).item()
rows = []
for c, lp in LP.items():
    k = t.track[c]; sg, th, Lm, fr = MAPS[k]; s_true = np.interp(t.fraction_start[c], fr, sg)
    d, h = UG.clip_series(mo[c], len(tel[c])); cc = CS.cost_curve(k, d, h, 1.0)
    n = min(len(lp), len(cc)); lp = lp[:n]; cc = cc[:n]
    ok = np.isfinite(cc)
    r = dict(lm=abs(np.argmax(lp) * 2 - s_true), hd=abs(np.nanargmin(cc) * 2 + 6 - s_true))
    for b in (0.002, 0.005, 0.01, 0.02):
        obj = np.where(ok, cc / 0.02 - lp * (b / 0.02 * 100), np.inf); r[f'comb{b}'] = abs(np.argmin(obj) * 2 + 6 - s_true)
    rows.append(r)
R = pd.DataFrame(rows)
print('n', len(R)); print('start error median / ss-like mean(max(0,1-e/100)):')
for col in R.columns: print('  %-10s med %.1f  ss %.4f  frac>50 %.3f' % (col, R[col].median(), np.maximum(0, 1 - R[col] / 100).mean(), (R[col] > 50).mean()))
