"""Quick check: does engine audio predict speed? HGB on per-0.1 s band energies (+context), grouped CV by clip."""
import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import GroupKFold
tel = np.load('tel10.npy', allow_pickle=True).item()
X, Y, G = [], [], []
for f in sys.argv[1:]:
    z = np.load(f); ids, cnt, sp = z['ids'], z['counts'], z['spec'].astype(np.float32)
    o = 0
    for c, n in zip(ids, cnt):
        S = sp[o:o + n]; o += n
        if c not in tel: continue
        T = tel[c]; m = min(len(T), n // 5)
        A = S[:m * 5].reshape(m, 5, -1).mean(1)
        A = A - A.mean(1, keepdims=True)
        ctx = [np.roll(A, s, 0) for s in (-2, -1, 1, 2)]
        X.append(np.concatenate([A] + ctx, 1)); Y.append(T[:m, 3]); G += [c] * m
X = np.concatenate(X); Y = np.concatenate(Y); G = np.array(G)
P = np.zeros_like(Y)
for tr, te in GroupKFold(5).split(X, Y, G):
    P[te] = HGB(max_iter=300, learning_rate=0.08).fit(X[tr], Y[tr]).predict(X[te])
print('rows', len(Y), 'corr %.3f' % np.corrcoef(P, Y)[0, 1], 'MAE %.2f m/s' % np.abs(P - Y).mean(), 'rel %.3f' % np.median(np.abs(P - Y) / Y))
