"""Is the telemetry position noise (arc - integrated speed) consistent across laps at the same track location?"""
import pandas as pd, numpy as np, unicodedata, warnings
warnings.filterwarnings('ignore')
from metric import TR
tel = pd.read_csv('train_telemetry.csv'); t = pd.read_csv('train.csv')
t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
trk = dict(zip(t.clip_id, t.track))
G = {}
for c, d in tel.groupby('clip_id'):
    tt = d.t_s.values; arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_m), np.diff(d.y_m)))])
    sp = np.concatenate([[0], np.cumsum((d.speed_mps.values[1:] + d.speed_mps.values[:-1]) / 2 * np.diff(tt))])
    r = arc - sp
    A = np.stack([np.ones_like(tt), tt], 1); r = r - A @ np.linalg.lstsq(A, r, rcond=None)[0]
    G[c] = (d.track_fraction.values, r)
rng = np.random.RandomState(0); out = []
for k in sorted(set(trk.values()))[:8]:
    cl = [c for c in G if trk[c] == k]; L = TR[k][2]
    for _ in range(150):
        a, b = rng.choice(cl, 2, replace=False)
        fa, ra = G[a]; fb, rb = G[b]
        lo, hi = max(fa[0], fb[0]), min(fa[-1], fb[-1])
        if (hi - lo) * L < 150: continue
        f = np.linspace(lo, hi, 100)
        x = np.interp(f, fa, ra); y = np.interp(f, fb, rb)
        x -= x.mean(); y -= y.mean()
        out.append((k, np.corrcoef(x, y)[0, 1], x.std(), y.std()))
O = pd.DataFrame(out, columns=['k', 'r', 'sa', 'sb'])
print(O.groupby('k').agg(n=('r', 'size'), r=('r', 'mean'), noise_m=('sa', 'mean')).round(3))
print('overall corr', O.r.mean().round(3))
