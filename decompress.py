"""Held-out-circuit VO decompression: per-step distance d' = f(d) (isotonic / linear) and yaw' = b*yaw, fit on 3
CHO circuits, tested on the 4th. Reports span-like ratio stats and VO-only path score vs truth."""
import glob, sys, numpy as np, pandas as pd, unicodedata
from sklearn.isotonic import IsotonicRegression
from metric import s_path
from fuse import vo_path
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
from vo_rel import rel
vo = {}
for f in sorted(glob.glob(sys.argv[1])): vo.update(np.load(f, allow_pickle=True).item())
TS = np.array([.25, .35, .45, .55, .65, .75])
rows = []
for c, m in vo.items():
    T = tel[c]; n = min(len(m), len(T) - 1)
    y = np.array([rel(T[i], T[i + 1]) for i in range(n)])
    rows.append((c, t.track[c], m[:n], y))
circ = sorted(set(r[1] for r in rows))
out = []
for hold in circ:
    tr = [r for r in rows if r[1] != hold]; te = [r for r in rows if r[1] == hold]
    dv = np.concatenate([np.hypot(r[2][:, 0], r[2][:, 1]) for r in tr]); dt = np.concatenate([np.hypot(r[3][:, 0], r[3][:, 1]) for r in tr])
    yv = np.concatenate([r[2][:, 2] for r in tr]); yt = np.concatenate([r[3][:, 2] for r in tr])
    iso = IsotonicRegression(out_of_bounds='clip').fit(dv, dt)
    by = np.dot(yv, yt) / np.dot(yv, yv)
    for c, k, m, y in te:
        Ttrue = tel[c]; T = t.duration_s[c]
        Q = np.stack([np.interp(TS * T, np.arange(len(Ttrue)) * 0.1, Ttrue[:, j]) for j in (0, 1)], 1)
        d0 = np.hypot(m[:, 0], m[:, 1]); d1 = iso.predict(d0)
        m1 = m.copy(); sc = d1 / np.maximum(d0, 1e-6); m1[:, 0] *= sc; m1[:, 1] *= sc
        m2 = m1.copy(); m2[:, 2] *= by
        tdist = np.hypot(y[:, 0], y[:, 1]).sum()
        out.append(dict(k=k, r0=d0.sum() / tdist, r1=d1.sum() / tdist, sp0=s_path(vo_path(m, T), Q), sp1=s_path(vo_path(m1, T), Q), sp2=s_path(vo_path(m2, T), Q), by=by))
R = pd.DataFrame(out)
print(R.groupby('k').agg(r0=('r0', 'median'), r0s=('r0', 'std'), r1=('r1', 'median'), r1s=('r1', 'std'), sp0=('sp0', 'mean'), sp1=('sp1', 'mean'), sp2=('sp2', 'mean'), by=('by', 'first')).round(4).to_string())
