"""VO distance / true distance and yaw error per circuit, using tel10 (light). usage: vo_ratio_light.py 'glob'"""
import sys, glob, numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
tel = np.load('tel10.npy', allow_pickle=True).item()
vo = {}
for f in sorted(glob.glob(sys.argv[1])): vo.update(np.load(f, allow_pickle=True).item())
rows = []
for c, m in vo.items():
    if isinstance(m, list): m = m[0]
    T = tel[c]; n = min(len(m), len(T) - 1)
    arc = np.hypot(np.diff(T[:n + 1, 0]), np.diff(T[:n + 1, 1])).sum(); dv = np.hypot(m[:n, 0], m[:n, 1]).sum()
    yt = np.deg2rad(T[n, 2] - T[0, 2]); yv = m[:n, 2].sum()
    rows.append(dict(k=trk[c], r=dv / arc, ye=abs(yv - yt)))
R = pd.DataFrame(rows)
print(R.groupby('k').agg(n=('r', 'size'), ratio=('r', 'median'), ratio_std=('r', 'std'), yaw_err=('ye', 'median')).round(4).to_string())
