"""Is the unseen start error location-dependent? LOCO GBM on map-geometry features at the placed start
(and at the placed clip segment) predicting the signed start error; reports ss before/after on CHO."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import speedmap as SM
R = pd.read_pickle('/Volumes/T9/f1-work/cho/cho3h.pkl')
R['se'] = R.s0 - R.true_s0
X = []
for k in R.k.unique():
    m = R.k == k
    f0 = SM.feats(k, R.s0[m].values); f1 = SM.feats(k, (R.s0[m] + R.dv[m] / 2).values); f2 = SM.feats(k, (R.s0[m] + R.dv[m]).values)
    X.append(pd.DataFrame(np.c_[f0, f1, f2, R.dv[m].values, R.yaw[m].values], index=R.index[m]))
X = pd.concat(X).loc[R.index].values
P = np.zeros(len(R))
for k in R.k.unique():
    tr, te = (R.k != k).values, (R.k == k).values
    y = R.se.values[tr]; ok = np.abs(y) < 40
    P[te] = HGB(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40).fit(X[tr][ok], y[ok]).predict(X[te])
for nm, e in (('before', R.se.values), ('after', R.se.values - P)):
    print(nm, 'ss %.4f es med %.2f' % (np.maximum(0, 1 - np.abs(e) / 100).mean(), np.median(np.abs(e))))
print('corr(pred, se) on |se|<40: %.3f' % np.corrcoef(P[np.abs(R.se) < 40], R.se[np.abs(R.se) < 40])[0, 1])
