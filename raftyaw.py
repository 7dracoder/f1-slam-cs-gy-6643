"""Is yaw observable from pooled RAFT flow (circuit-invariant geometry)? Ridge on the horizontal flow of the upper
rows -> per-step yaw, grouped CV over the 100 clips of one file; report corr and the per-clip integrated error."""
import sys, numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load('/Volumes/T9/f1-work/raft/00000.npz'); ids, cnt, fl = z['ids'], z['counts'], z['flow'].astype(np.float32)
X, Y, G = [], [], []; o = 0
for c, n in zip(ids, cnt):
    T = tel[c]; m = min(n, len(T) - 1); f = fl[o:o + m]; o += n
    y = np.deg2rad(np.diff(T[:m + 1, 2])); y = (y + np.pi) % (2 * np.pi) - np.pi
    X.append(np.concatenate([f[:, 0, :12, :].reshape(m, -1), f[:, 1, :12, :].reshape(m, -1)], 1)); Y.append(y); G += [c] * m
X = np.concatenate(X); Y = np.concatenate(Y); G = np.array(G); P = np.zeros_like(Y)
for tr, te in GroupKFold(5).split(X, Y, G):
    P[te] = RidgeCV(alphas=[1, 10, 100, 1000]).fit(X[tr], Y[tr]).predict(X[te])
print('per-step yaw corr %.3f' % np.corrcoef(P, Y)[0, 1])
E = [abs(P[G == c].sum() - Y[G == c].sum()) for c in np.unique(G)]
print('per-clip integrated yaw abs err median %.3f rad (VO on held-out circuits: 0.09-0.20, in-domain 0.04-0.07)' % np.median(E))
