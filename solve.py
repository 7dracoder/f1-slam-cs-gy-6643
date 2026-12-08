import sys
from metric import *

TAG = sys.argv[1] if len(sys.argv) > 1 else "v1"
import os
TOPK = int(os.environ.get("TOPK", 10)); TEMP = float(os.environ.get("KTEMP", 20)); INL = float(os.environ.get("INL", 0.25)); TRIM = float(os.environ.get("TRIM", 0))
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = pd.read_csv('train_telemetry.csv')
z = np.load(f'knn_{TAG}.npz')
tid, tc = z['tid'], z['tc']
trk_of = dict(zip(t.clip_id, t.track)); dur_of = dict(zip(t.clip_id, t.duration_s))
g = {k: d for k, d in tel.groupby('clip_id')}
# per train frame labels (frames every 0.1 s)
F_frac, F_trk = [], []
for c, n in zip(tid, tc):
    fr = g[c].track_fraction.values[::5]
    assert len(fr) >= n, (c, len(fr), n)
    F_frac.append(fr[:n]); F_trk += [trk_of[c]] * n
F_frac = np.concatenate(F_frac); F_trk = np.array(F_trk)
TRACKS = sorted(TR); tix = {k: i for i, k in enumerate(TRACKS)}; F_ti = np.array([tix[k] for k in F_trk])
PROF = np.load('prof.npy', allow_pickle=True).item(); B = 2000
PHI = {}
for k, v in PROF.items():
    L = TR[k][2]; dt = (L / B) / v
    PHI[k] = np.concatenate([[0], np.cumsum(dt)])  # time at fraction i/B
FB = np.linspace(0, 1, B + 1)
TS = np.array([.25, .35, .45, .55, .65, .75])


def solve_clip(I, S, n, T):
    """I,S: (n,K) neighbours of the clip's frames. returns track, fs, fe, frac at TS"""
    I = I[:, :TOPK]; S = S[:, :TOPK].astype(np.float32)
    votes = np.bincount(F_ti[I].ravel(), np.exp((S.ravel() - 1) * TEMP), len(TRACKS))
    k = TRACKS[int(votes.argmax())]
    tk = np.arange(n) * 0.1
    gs, ts, ws = [], [], []
    for i in range(n):
        m = F_ti[I[i]] == tix[k]
        if not m.any(): continue
        f = F_frac[I[i][m]]; w = np.exp((S[i][m] - 1) * TEMP)
        o = np.argsort(f); cw = np.cumsum(w[o]); fm = f[o][np.searchsorted(cw, cw[-1] / 2)]
        if TRIM > 0:
            near = np.abs(f - fm) * TR[k][2] < TRIM
            fm = np.average(f[near], weights=w[near])
        gs.append(np.interp(fm, FB, PHI[k])); ts.append(tk[i]); ws.append(w.sum())
    gs, ts, ws = map(np.array, (gs, ts, ws))
    # RANSAC on g = a + b t with b around 1
    best = None
    rng = np.random.RandomState(0)
    for it in range(200):
        if len(ts) < 2: break
        i, j = rng.choice(len(ts), 2, replace=False)
        if abs(ts[i] - ts[j]) < 1: continue
        b = (gs[j] - gs[i]) / (ts[j] - ts[i])
        if not 0.6 < b < 1.5: continue
        a = gs[i] - b * ts[i]
        inl = np.abs(gs - a - b * ts) < INL
        sc = ws[inl].sum()
        if best is None or sc > best[0]: best = (sc, inl)
    inl = best[1] if best else np.ones(len(ts), bool)
    if inl.sum() >= 2:
        A = np.stack([np.ones(inl.sum()), ts[inl]], 1); W = ws[inl]
        a, b = np.linalg.lstsq(A * W[:, None] ** .5, gs[inl] * W ** .5, rcond=None)[0]
    else:
        a, b = (gs[0] if len(gs) else 0), 1.0
    inv = lambda x: np.interp(x, PHI[k], FB)
    return k, float(inv(a)), float(inv(a + b * T)), inv(a + b * TS * T), inl.mean() if len(ts) else 0


def evaluate():
    hq = z['hq']; hI, hS = z['hI'], z['hS']
    starts = np.concatenate([[0], np.cumsum(tc)])
    clip_of = np.repeat(np.arange(len(tid)), tc)
    res = []; qpos = {}
    for r, gi in enumerate(hq): qpos.setdefault(clip_of[gi], []).append(r)
    for ci, rows in qpos.items():
        c = tid[ci]; n = len(rows); T = (n - 1) * 0.1 + 0.04
        k, fs, fe, fts, q = solve_clip(hI[rows], hS[rows], n, T)
        d = g[c]; Tt = d.t_s.values[-1]
        Q = np.stack([np.interp(TS * Tt, d.t_s, d.x_m), np.interp(TS * Tt, d.t_s, d.y_m)], 1)
        tr = trk_of[c]; row = t[t.clip_id == c].iloc[0]
        P = map_xy(k, fts)
        sc = clip_score(k, fs, fe, P, tr, row.fraction_start, row.fraction_end, Q)
        L = TR[tr][2]
        res.append(dict(clip=c, track=tr, ok=k == tr, es=L * abs(fs - row.fraction_start),
                        ep=L * abs((fe - fs) - (row.fraction_end - row.fraction_start)),
                        sp=s_path(P, Q) if k == tr else 0, score=sc, q=q, dT=T - Tt))
    R = pd.DataFrame(res)
    print('holdout clips', len(R), 'score', R.score.mean().round(4), 'track acc', R.ok.mean().round(4))
    print('start err median', R.es.median().round(2), 'span err median', R.ep.median().round(2), 'path', R.sp.mean().round(4))
    print('s_start', np.maximum(0, 1 - R.es / 100)[R.ok].mean().round(4), 's_span', np.maximum(0, 1 - R.ep / 60)[R.ok].mean().round(4))
    print('dT', R.dT.describe().round(3).to_dict())
    R.to_csv(f'ho_{TAG}.csv', index=False)


if __name__ == '__main__':
    evaluate()
