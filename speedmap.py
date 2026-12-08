"""Circuit-invariant speed prior from map geometry: GBM on curvature features around a map position -> speed.
Trained on all circuits except the CHO four (leave-circuits-out); reports speed error and oracle-start span error
on CHO clips. Saves the model + feature function for reuse (speedmap_feats)."""
import numpy as np, pandas as pd, unicodedata, joblib, os
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from mapmatch import MAPS
HC = ['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian']
OFFS = [-200, -120, -60, -30, 0, 30, 60, 100, 150, 200, 300]
WIN = [(0, 50), (0, 100), (0, 200), (0, 400), (-100, 0), (-200, 0)]


def curv_tables():
    out = {}
    for k, (sg, th, L, fr) in MAPS.items():
        c = np.gradient(th) / (sg[1] - sg[0])
        ker = np.ones(15) / 15; c = np.convolve(np.pad(c, 7, mode='edge'), ker, 'valid')
        ac = np.abs(c)
        out[k] = (sg, c, ac, L)
    return out


CT = curv_tables()


def feats(k, s):
    """s: array of map positions (m). returns (len(s), nf)"""
    sg, c, ac, L = CT[k]; n = len(sg)
    s = np.asarray(s, float)
    F = []
    for o in OFFS:
        i = np.clip(((s + o) / 1.0).astype(int), 0, n - 1); F.append(ac[i])
    cs = np.concatenate([[0], np.cumsum(ac)])
    mx = []
    for a, b in WIN:
        i0 = np.clip((s + a).astype(int), 0, n - 1); i1 = np.clip((s + b).astype(int), 1, n)
        F.append((cs[np.maximum(i1, i0 + 1)] - cs[i0]) / np.maximum(i1 - i0, 1))
    # max curvature ahead within 100/250 m and distance to next sharp point
    for b in (100, 250):
        idx = np.clip(s[:, None].astype(int) + np.arange(0, b, 5)[None], 0, n - 1)
        F.append(ac[idx].max(1))
    idx = np.clip(s[:, None].astype(int) + np.arange(0, 600, 5)[None], 0, n - 1)
    sharp = ac[idx] > 0.01
    F.append(np.where(sharp.any(1), sharp.argmax(1) * 5, 600))
    idxb = np.clip(s[:, None].astype(int) - np.arange(0, 600, 5)[None], 0, n - 1)
    sharpb = ac[idxb] > 0.01
    F.append(np.where(sharpb.any(1), sharpb.argmax(1) * 5, 600))
    return np.stack(F, 1)


if __name__ == '__main__':
    t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
    tel = np.load('tel10.npy', allow_pickle=True).item()
    X, Y, G = [], [], []
    for c, T in tel.items():
        k = trk[c]; L = MAPS[k][2]
        s = T[::3, 4] * L
        X.append(feats(k, s)); Y.append(T[::3, 3]); G += [k] * len(s)
    X = np.concatenate(X).astype(np.float32); Y = np.concatenate(Y).astype(np.float32); G = np.array(G)
    held = np.isin(G, HC)
    m = HGB(max_iter=500, learning_rate=0.05, max_leaf_nodes=63).fit(X[~held], Y[~held])
    P = m.predict(X[held])
    print('held-out speed: MAE %.2f m/s, rel %.3f, corr %.3f' % (np.abs(P - Y[held]).mean(), np.median(np.abs(P - Y[held]) / Y[held]), np.corrcoef(P, Y[held])[0, 1]))
    for k in HC:
        s = G[held] == k; print('  ', k, 'bias %.3f' % (P[s].mean() / Y[held][s].mean()))
    mall = HGB(max_iter=500, learning_rate=0.05, max_leaf_nodes=63).fit(X, Y)
    joblib.dump(dict(cho=m, all=mall), '/Volumes/T9/f1-work/cho/speedmap.joblib')
    # oracle-start span error on CHO clips: integrate predicted speed in time from the true start
    errs = []
    for k in HC:   # step all clips of a circuit together (vectorised predict)
        cs = [c for c in tel if trk[c] == k]; L = MAPS[k][2]
        s0 = np.array([tel[c][0, 4] * L for c in cs]); nstep = np.array([len(tel[c]) - 1 for c in cs])
        tot = np.zeros(len(cs))
        for i in range(nstep.max()):
            a = i < nstep
            v = m.predict(feats(k, s0[a] + tot[a]).astype(np.float32)); tot[a] += v * 0.1
        for c, e0 in zip(cs, tot):
            true = (tel[c][-1, 4] - tel[c][0, 4]) * L; errs.append((k, e0 - true, true))
    E = pd.DataFrame(errs, columns=['k', 'e', 'true'])
    E['sn'] = np.maximum(0, 1 - E.e.abs() / 60)
    print(E.groupby('k').agg(bias=('e', 'mean'), mae=('e', lambda x: x.abs().mean()), sn=('sn', 'mean')).round(3).to_string())
