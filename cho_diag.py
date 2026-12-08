"""Diagnose CHO chaining: chained frame positions vs true positions (affine fit per component), and what the
map placement picks vs the truth-optimal gain/shift."""
import os, glob, numpy as np, pandas as pd, unicodedata
from metric import TR
import unseen_graph as UG
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load('/Volumes/T9/f1-work/cho/knn_cho.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc); qcl = clg[hq]; qfi = hq - st[qcl]
vo = {}
for f in sorted(glob.glob('/Volumes/T9/f1-work/cho/vo_train_cho*.npy')): vo.update(np.load(f, allow_pickle=True).item())
clips = sorted(set(qcl)); n_of = pd.Series(qfi).groupby(qcl).max() + 1
D, TH = {}, {}
for c in clips: D[c], TH[c] = UG.clip_series(vo[tid[c]], int(n_of[c]))
L = UG.links(qcl, qfi, z['vvI'], z['vvS'].astype(np.float32), th=float(os.environ.get('TH', 0.93)))
trk = {c: t.track[tid[c]] for c in clips}
L = L[[trk[a] == trk[b] for a, b in zip(L.ca, L.cb)]]
# link truth check: matched frames' true positions should agree
tp = lambda c, i: tel[tid[c]][min(i, len(tel[tid[c]]) - 1), 4] * TR[trk[c]][2]
e = np.array([abs(tp(a, i) - tp(b, j)) for a, b, i, j in zip(L.ca.values[::20], L.cb.values[::20], L.fa.values[::20], L.fb.values[::20])])
print('link true-position disagreement: median %.2f  frac>20m %.3f  frac>100m %.3f' % (np.median(e), (e > 20).mean(), (e > 100).mean()))
for k in sorted(set(trk.values())):
    mem = [c for c in clips if trk[c] == k]
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
    if os.environ.get('C1'):
        off, comp, _ = UG.chain(mem, D, Lk, scale=1.0); s = off; a = {c: 1.0 for c in mem}; res = np.zeros(1)
        print('   mean a n/a (chain1)')
    elif os.environ.get('PRUNE'):
        s, a, comp, res, _ = UG.chain2p(mem, D, Lk, prior=float(os.environ.get('PRIOR', 0.3)), cut=float(os.environ.get('CUT', 12)))
    else:
        s, a, comp, res = UG.chain2(mem, D, Lk, prior=float(os.environ.get('PRIOR', 0.3)))
    comps = pd.Series(comp); big = list(comps[comps == comps.value_counts().index[0]].index)
    U, Y = [], []
    for c in big:
        n = min(len(D[c]), len(tel[tid[c]]))
        U.append(s[c] + a[c] * D[c][:n]); Y.append(tel[tid[c]][:n, 4] * TR[k][2])
    U = np.concatenate(U); Y = np.concatenate(Y)
    A = np.stack([U, np.ones_like(U)], 1); co = np.linalg.lstsq(A, Y, rcond=None)[0]; r = Y - A @ co
    print(k, 'big comp', len(big), 'true gain %.3f' % co[0], 'affine resid med %.2f p90 %.2f' % (np.median(np.abs(r)), np.quantile(np.abs(r), .9)),
          'span of comp %.0f m of L %.0f' % (np.ptp(Y), TR[k][2]))
