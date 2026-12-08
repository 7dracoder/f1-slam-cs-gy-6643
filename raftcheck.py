"""Does pooled RAFT flow measure speed? Ridge on flow -> step distance, grouped CV over clips of one file."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load(sys.argv[1]); ids, cnt, fl = z['ids'], z['counts'], z['flow'].astype(np.float32)
X, Y, G = [], [], []
o = 0
for c, n in zip(ids, cnt):
    T = tel[c]; m = min(n, len(T) - 1)
    f = fl[o:o + m]; o += n
    st = 0.05 * (T[:m, 3] + T[1:m + 1, 3])
    # features: road band rows 5..14 of 27 (pooled), both components; plus abs
    band = f[:, :, 4:14, :]
    X.append(np.concatenate([band.reshape(m, -1), np.abs(band).reshape(m, -1)], 1)); Y.append(st); G += [c] * m
X = np.concatenate(X); Y = np.concatenate(Y); G = np.array(G)
P = np.zeros_like(Y)
for tr, te in GroupKFold(5).split(X, Y, G):
    P[te] = RidgeCV(alphas=[1, 10, 100, 1000]).fit(X[tr], Y[tr]).predict(X[te])
print('rows', len(Y), 'corr %.3f' % np.corrcoef(P, Y)[0, 1], 'rel err %.3f' % np.median(np.abs(P - Y) / Y.clip(1)))
for lo, hi in ((0, 4), (4, 6), (6, 8), (8, 12)):
    m = (Y >= lo) & (Y < hi)
    if m.sum(): print('step %d-%d: est/true %.3f n=%d' % (lo, hi, P[m].sum() / Y[m].sum(), m.sum()))
