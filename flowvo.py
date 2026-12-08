"""Circuit-generalising VO from optical-flow features: per-step distance and yaw regressors, evaluated
by leave-circuit-group-out. Writes out-of-fold predictions for the CHO circuits and a model fit on all train.
usage: flowvo.py flow_train.npy"""
import sys, numpy as np, pandas as pd, unicodedata, joblib
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
tel = np.load('tel10.npy', allow_pickle=True).item()
FL = np.load(sys.argv[1], allow_pickle=True).item()
from vo_rel import rel
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']


def feats(f):
    f = np.nan_to_num(f.astype(np.float64))
    ctx = [np.roll(f, 1, 0), np.roll(f, -1, 0)]
    ctx[0][0] = f[0]; ctx[1][-1] = f[-1]
    return np.concatenate([f] + ctx, 1)


X, Y, G, C = [], [], [], []
for c, f in FL.items():
    T = tel[c]; n = min(len(f), len(T) - 1)
    if n < 3: continue
    y = np.array([rel(T[k], T[k + 1]) for k in range(n)])
    X.append(feats(f[:n])); Y.append(y); G += [trk[c]] * n; C += [c] * n
X = np.concatenate(X); Y = np.concatenate(Y); G = np.array(G); C = np.array(C)
dist = np.hypot(Y[:, 0], Y[:, 1])
print('rows', len(X))
held = np.isin(G, HC)
models = {}
P = np.zeros((len(X), 2))
for nm, y, j in (('dist', dist, 0), ('yaw', Y[:, 2], 1)):
    m = HGB(max_iter=400, learning_rate=0.06, max_leaf_nodes=63).fit(X[~held], y[~held])
    P[held, j] = m.predict(X[held]); models[nm] = m
    mf = HGB(max_iter=400, learning_rate=0.06, max_leaf_nodes=63).fit(X, y); models[nm + '_all'] = mf
joblib.dump(models, '/Volumes/T9/f1-work/cho/flowvo_models.joblib')
out = {}
for c in np.unique(C[held]):
    s = C == c; d = P[s, 0]; yw = P[s, 1]
    out[c] = np.stack([d, np.zeros_like(d), yw], 1).astype(np.float32)
np.save('/Volumes/T9/f1-work/cho/vo_flow_cho.npy', out, allow_pickle=True)
R = pd.DataFrame(dict(c=C[held], g=G[held], pd=P[held, 0], td=dist[held], py=P[held, 1], ty=Y[held, 2]))
A = R.groupby('c').agg(g=('g', 'first'), pd=('pd', 'sum'), td=('td', 'sum'), py=('py', 'sum'), ty=('ty', 'sum'))
A['r'] = A.pd / A.td; A['ye'] = (A.py - A.ty).abs()
print(A.groupby('g').agg(ratio=('r', 'median'), ratio_std=('r', 'std'), yaw_err=('ye', 'median')).round(4).to_string())
