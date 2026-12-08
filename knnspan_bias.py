"""Lap-honest sim: is the retrieval span (kNN endpoints) biased vs truth, and what is knn/audio there?
Calibrates the val per-car factors in aud_carcal.py."""
import numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit, F, TRK
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item(); SL = np.load(C + 'samelap.npy', allow_pickle=True).item()
Z = [np.load(f + '.npz', mmap_mode='r') for f in ('/Volumes/T9/f1-work/knn3_v1',)]
tid, tc, hq = Z[0]['tid'], Z[0]['tc'], np.asarray(Z[0]['hq'])
cl = np.repeat(np.arange(len(tid)), tc); Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
tix = {c: i for i, c in enumerate(tid)}
HI = [np.asarray(z['hI'][:, :32]) for z in Z]; HS = [np.asarray(z['hS'][:, :32]).astype(np.float32) for z in Z]
AU = np.load(C + 'aud_lap_ens.npy', allow_pickle=True).item()
qcl = cl[hq]; rows_of = {}
for r, ci in enumerate(qcl): rows_of.setdefault(tid[ci], []).append(r)
out = []
for c, rr in rows_of.items():
    k = t.track[c]
    if k in ('2025_british', '2025_hungarian', '2025_spanish'): continue
    rr = np.array(rr); n = len(rr); L = TR[k][2]; T = tel[c]; m = min(n, len(T))
    p = AU[c]; d = np.concatenate([[0], np.cumsum(0.05 * (p[:-1] + p[1:]))])[:n]
    if len(d) < n or m < n: continue
    bad = np.array([tix[b] for b in SL.get(c, set())], int)
    Xs, Ws = [], []
    for I, S in zip(HI, HS):
        Ii = I[rr]; ok = (Tg[Ii] == k) & ~np.isin(cl[Ii], bad); Wf = np.exp((S[rr] - 1) * 20) * ok; o = np.argsort(-Wf, 1)[:, :8]
        Xs.append(np.take_along_axis(np.where(ok, Fg[Ii] * L, 0), o, 1)); Ws.append(np.take_along_axis(Wf, o, 1))
    X = np.concatenate(Xs, 1); W = np.concatenate(Ws, 1)
    w0 = np.arange(n) < 0.25 * n; w1 = np.arange(n) >= 0.75 * n
    r0 = fit(X, W * w0[:, None], d, k, t.duration_s[c]); r1 = fit(X, W * w1[:, None], d, k, t.duration_s[c])
    if r0 is None or r1 is None or d[n - 1] < 50: continue
    ks = (r1['s0'] + r1['a'] * d[n - 1]) - r0['s0']; true = (T[n - 1, 4] - T[0, 4]) * L
    out.append((ks / d[n - 1], ks / true, d[n - 1] / true))
O = np.array(out)
print('sim median knn/audio %.4f  knn/true %.4f  audio/true %.4f (n %d)' % (*np.median(O, 0), len(O)))
