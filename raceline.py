"""Racing-line heading model. On train telemetry: delta(s) = car heading - map centreline heading at the car's
true position (demeaned per clip). Learn delta from centreline curvature context (speedmap.feats + signed
curvature) on non-CHO circuits; report how much of delta is predictable on the CHO circuits.
Saves the model for corrected heading matching."""
import numpy as np, pandas as pd, unicodedata, joblib
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from mapmatch import MAPS
import speedmap as SM
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
tel = np.load('tel10.npy', allow_pickle=True).item()
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']
OFF = [-60, -30, -15, 0, 15, 30, 60]


def feats(k, s):
    sg, c, ac, L = SM.CT[k]; n = len(sg)
    F = [SM.feats(k, s)]
    for o in OFF:
        i = np.clip((s + o).astype(int), 0, n - 1); F.append(c[i][:, None])   # signed curvature
    return np.concatenate(F, 1)


X, Y, G = [], [], []
for c, T in list(tel.items())[::2]:
    k = trk[c]; sg, th, L, fr = MAPS[k]
    s = np.interp(T[:, 4], fr, sg)
    dmap = np.interp(s, sg, th); dcar = np.deg2rad(T[:, 2])
    dl = dcar - dmap; dl = np.unwrap(dl); dl -= dl.mean()
    X.append(feats(k, s)); Y.append(dl); G += [k] * len(s)
X = np.concatenate(X).astype(np.float32); Y = np.concatenate(Y).astype(np.float32); G = np.array(G)
held = np.isin(G, HC)
print('delta std: %.4f rad' % Y.std())
m = HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31).fit(X[~held], Y[~held])
P = m.predict(X[held]); r = Y[held] - P
print('CHO circuits: delta std %.4f -> residual std %.4f (R2 %.3f)' % (Y[held].std(), r.std(), 1 - r.var() / Y[held].var()))
mall = HGB(max_iter=300, learning_rate=0.05, max_leaf_nodes=31).fit(X, Y)
joblib.dump(dict(cho=m, all=mall), '/Volumes/T9/f1-work/cho/raceline.joblib')
