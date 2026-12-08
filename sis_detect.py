"""Can same-lap sister clips be told apart without telemetry? Median similarity of their frame links vs other
linked pairs, on the car-held-out query set (truth from telemetry sisters)."""
import numpy as np, pandas as pd, unicodedata
import unseen_graph as UG
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load(C + 'knn2_car.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
L = UG.links(qcl, qfi, z['vvI'][:, :5], z['vvS'][:, :5].astype(np.float32), th=0.9)
P = L.groupby(['ca', 'cb']).agg(s=('s', 'median'), n=('s', 'size')).reset_index()
def sister(a, b):
    ra, rb = t.loc[tid[a]], t.loc[tid[b]]
    if ra.track != rb.track: return False
    lo, hi = max(ra.fraction_start, rb.fraction_start), min(ra.fraction_end, rb.fraction_end)
    if hi - lo < 0.002: return False
    f = np.linspace(lo, hi, 15); Ta, Tb = tel[tid[a]], tel[tid[b]]
    return np.abs(np.interp(f, Ta[:, 4], Ta[:, 3]) - np.interp(f, Tb[:, 4], Tb[:, 3])).mean() < 0.5
P['sis'] = [sister(a, b) for a, b in zip(P.ca, P.cb)]
print('pairs', len(P), 'sister share %.3f' % P.sis.mean())
for th in (0.96, 0.97, 0.975, 0.98, 0.985):
    m = P.s > th
    print('median link sim > %.3f: flagged %.3f of pairs; precision %.3f recall %.3f' % (th, m.mean(), P.sis[m].mean() if m.any() else 0, (m & P.sis).sum() / max(P.sis.sum(), 1)))
