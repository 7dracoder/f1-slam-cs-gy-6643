"""Apply the clip-level line fit (lfit) to validation clips on seen circuits. Vectorised (global frame indices).
usage: lfit_val.py base.csv out.csv [pathmode]
base.csv: a submission whose track (and unseen rows) are kept. pathmode: keep | map | blend<w>
env: VOV motion dict, SCALE, LOCAL, BLOC, GATE, KNNS (comma list of knn val files, top-8 each)"""
import sys, os, json, numpy as np, pandas as pd
from metric import TR, map_xy, umeyama
from lfit import fit, vo_dist, F, TRK
from fuse import vo_path, UNSEEN

base = pd.read_csv(sys.argv[1]).set_index('clip_id'); out = sys.argv[2]
pathmode = sys.argv[3] if len(sys.argv) > 3 else 'keep'
temp = 20.0; K = 8
vo = np.load(os.environ.get('VOV', 'vo_validation.npy'), allow_pickle=True).item()
dur = json.load(open('durations.json'))
sets = []
for f in os.environ.get('KNNS', 'knn_v1,/Volumes/T9/f1-work/knn3_v1').split(','):
    z = np.load(f + '.npz', mmap_mode='r')
    sets.append((np.asarray(z['vI'][:, :K]), np.asarray(z['vS'][:, :K]).astype(np.float32)))
    if len(sets) == 1:
        tid, tc, vid, vc = z['tid'], z['tc'], z['vid'], z['vc']
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)])
Tg = np.repeat(np.array([TRK[c] for c in tid]), tc)
vst = np.concatenate([[0], np.cumsum(vc)])
O = base.copy(); n = 0
SC = float(os.environ.get('SCALE', 1.0)); LOC = float(os.environ.get('LOCAL', 0)); BL = float(os.environ.get('BLOC', 0.5))
for ci, c in enumerate(vid):
    r = base.loc[c]; k = r.track
    if k in UNSEEN: continue
    rr = np.arange(vst[ci], vst[ci + 1]); L = TR[k][2]
    Xs, Ws = [], []
    for I, S in sets:
        Ii = I[rr]; ok = Tg[Ii] == k
        Xs.append(np.where(ok, Fg[Ii] * L, 0)); Ws.append(np.exp((S[rr] - 1) * temp) * ok)
    X = np.concatenate(Xs, 1); W = np.concatenate(Ws, 1)
    T = dur[c] - 0.02  # container duration is ~1 frame longer than the last-frame time
    d = vo_dist(vo[c], len(rr))
    res = fit(X, W, d, k, T, scale=SC)
    if res is None: continue
    if LOC:  # same local end refinement as the sim (lfit.py LOCAL/BLOC)
        n_ = len(rr); w0 = np.arange(n_) < max(5, LOC * n_); w1 = np.arange(n_) >= min(n_ - 5, (1 - LOC) * n_)
        r0 = fit(X, W * w0[:, None], d, k, T, prior=30, scale=res['a']); r1 = fit(X, W * w1[:, None], d, k, T, prior=30, scale=res['a'])
        if r0 is not None and r1 is not None:
            res = dict(res, fs=(1 - BL) * res['fs'] + BL * r0['fs'], fe=(1 - BL) * res['fe'] + BL * r1['fe'])
    if abs(res['fs'] - r.fraction_start) * L > float(os.environ.get('GATE', 40)): continue
    fs, fe = float(np.clip(res['fs'], 0, 1)), float(np.clip(res['fe'], 0, 1))
    O.at[c, 'fraction_start'] = fs; O.at[c, 'fraction_end'] = max(fe, fs)
    if pathmode != 'keep':
        P = map_xy(k, np.clip(res['fts'], 0, 1))
        if pathmode.startswith('blend'):
            w = float(pathmode[5:]); P = (1 - w) * P + w * umeyama(vo_path(vo[c], T), P)
        for i in range(6): O.at[c, f'x{i+1}'] = P[i, 0]; O.at[c, f'y{i+1}'] = P[i, 1]
    n += 1
print('refit', n, 'of', len(base))
O = O.reset_index()[pd.read_csv('sample_submission.csv').columns]
assert len(O) == 10440 and not O.isna().any().any()
O.to_csv(out, index=False); print('wrote', out)
