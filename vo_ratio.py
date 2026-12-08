"""VO distance / true distance per circuit for a VO prediction dict (domain-shift check)."""
import sys, glob, numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = pd.read_csv('train_telemetry.csv'); g = {c: d for c, d in tel.groupby('clip_id')}
vo = {}
for f in sorted(glob.glob(sys.argv[1])): vo.update(np.load(f, allow_pickle=True).item())
rows = []
for c, m in vo.items():
    if isinstance(m, list): m = m[0]
    d = g[c]; tk = np.arange(len(m) + 1) * 0.1
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_m), np.diff(d.y_m)))])
    tr = np.interp(tk[-1], d.t_s, arc); dv = np.hypot(m[:, 0], m[:, 1]).sum()
    yaw_t = np.deg2rad(np.interp(tk[-1], d.t_s, d.heading_deg)); yaw_v = m[:, 2].sum()
    rows.append(dict(k=t.track[c], r=dv / tr, dyaw=abs(yaw_v - yaw_t)))
R = pd.DataFrame(rows)
print(R.groupby('k').agg(n=('r', 'size'), ratio=('r', 'median'), ratio_std=('r', 'std'), yaw_err=('dyaw', 'median')).round(4).to_string())
