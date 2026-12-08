"""Evaluate audio speed predictions: per-step error and per-clip distance ratio on held-out circuits / seen holdout,
compared with VO. usage: audeval.py aud.npy"""
import sys, glob, numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
tel = np.load('tel10.npy', allow_pickle=True).item()
A = np.load(sys.argv[1], allow_pickle=True).item()
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']
rows = []
for c, p in A.items():
    T = tel[c]; n = min(len(p), len(T) - 1)
    v = 0.5 * (T[:n, 3] + T[1:n + 1, 3]); pp = 0.5 * (p[:n] + p[1:n + 1]) if len(p) > n else p[:n]
    arc = np.hypot(np.diff(T[:n + 1, 0]), np.diff(T[:n + 1, 1])).sum()
    rows.append(dict(k=trk[c], held=trk[c] in HC, mae=np.abs(pp - v).mean(), r=(pp.sum() * 0.1) / arc, rs=pp.sum() / v.sum(),
                     slow=pp[v < 40].sum() / max(v[v < 40].sum(), 1) if (v < 40).sum() > 3 else np.nan,
                     fast=pp[v > 70].sum() / max(v[v > 70].sum(), 1) if (v > 70).sum() > 3 else np.nan))
R = pd.DataFrame(rows)
print(R.groupby(['held', 'k']).agg(n=('r', 'size'), mae=('mae', 'median'), ratio=('r', 'median'), ratio_std=('r', 'std'), slow=('slow', 'median'), fast=('fast', 'median')).round(3).to_string())
