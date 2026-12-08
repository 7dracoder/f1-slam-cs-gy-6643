"""Session-honest seen sim: lfit on the 1500 holdout clips with kNN neighbours from the SAME LAP removed
(74% of holdout clips have sister clips of their own lap in the DB; val clips do not look like that).
Neighbours: top-32 of knn_v1 and knn3_v1 holdout queries, same-lap and wrong-track removed, best 8 kept per set.
env: NOSAME=1 (default) / 0, VO motion dict, SCALE, LOCAL, BLOC, SAVE"""
import os, numpy as np, pandas as pd, unicodedata
from metric import TR, map_xy, umeyama, s_path
from lfit import fit, vo_dist, F, TRK, TS
from fuse import vo_path
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
SL = np.load('/Volumes/T9/f1-work/cho/samelap.npy', allow_pickle=True).item()
NOSAME = os.environ.get('NOSAME', '1') == '1'
sets = []
for f in os.environ.get('KNNS', 'knn_v1,/Volumes/T9/f1-work/knn3_v1').split(','):
    z = np.load(f + '.npz', mmap_mode='r')
    sets.append((np.asarray(z['hI'][:, :32]), np.asarray(z['hS'][:, :32]).astype(np.float32)))
    if len(sets) == 1: tid, tc, hq = z['tid'], z['tc'], np.asarray(z['hq'])
    else: assert (np.asarray(z['hq']) == hq).all()
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)])
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
qcl = cl[hq]
vo = np.load(os.environ.get('VO', 'vo_train.npy'), allow_pickle=True).item()
SC = float(os.environ.get('SCALE', 1.0)); LOC = float(os.environ.get('LOCAL', 0)); BL = float(os.environ.get('BLOC', 0.5))
HID = {'2025_british', '2025_hungarian', '2025_spanish'}
CAROUT = os.environ.get('CAROUT') == '1'
if CAROUT:
    cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
    CARL = np.array([CAR.get(x, -2) for x in tid])
rows = []; PATHS = {}
order = np.argsort(qcl, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(qcl[order], minlength=len(tid)))]
for ci in np.unique(qcl):
    c = tid[ci]; tr = t.loc[c]; k = tr.track
    if k in HID: continue
    rr = order[bnd[ci]:bnd[ci + 1]]; L = TR[k][2]
    bad = set(SL.get(c, set())) if NOSAME else set()
    badidx = np.array([i for i, x in enumerate(tid) if x in bad], int) if bad else np.zeros(0, int)
    if CAROUT:  # also drop every DB clip of the same car cluster (simulates a car absent from train)
        badidx = np.union1d(badidx, np.where(CARL == CAR.get(c, -1))[0])
    Xs, Ws = [], []
    for I, S in sets:
        Ii = I[rr]; ok = (Tg[Ii] == k) & ~np.isin(cl[Ii], badidx)
        Wf = np.exp((S[rr] - 1) * float(os.environ.get('KT', 20))) * ok
        # keep the best 8 surviving neighbours per frame
        o = np.argsort(-Wf, 1)[:, :int(os.environ.get('KK', 8))]
        Xs.append(np.take_along_axis(np.where(ok, Fg[Ii] * L, 0), o, 1)); Ws.append(np.take_along_axis(Wf, o, 1))
    X = np.concatenate(Xs, 1); W = np.concatenate(Ws, 1)
    T = tr.duration_s; d = vo_dist(vo[c], len(rr))
    res = fit(X, W, d, k, T, scale=SC, prior=float(os.environ.get('PRIOR', 30)))
    if res is None: continue
    if LOC:
        n_ = len(rr); w0 = np.arange(n_) < max(5, LOC * n_); w1 = np.arange(n_) >= min(n_ - 5, (1 - LOC) * n_)
        r0 = fit(X, W * w0[:, None], d, k, T, prior=30, scale=res['a']); r1 = fit(X, W * w1[:, None], d, k, T, prior=30, scale=res['a'])
        if r0 is not None and r1 is not None:
            res = dict(res, fs=(1 - BL) * res['fs'] + BL * r0['fs'], fe=(1 - BL) * res['fe'] + BL * r1['fe'])
    PW = float(os.environ.get('PWIN', 0))
    if PW:  # local fits around each of the six path times
        n_ = len(rr); tk = np.arange(n_) * 0.1; ft = []
        for tt in TS * T:
            wmask = np.abs(tk - tt) <= PW * T
            r_ = fit(X, W * wmask[:, None], d, k, T, prior=30, scale=res['a']) if wmask.sum() >= 5 else None
            ft.append(np.nan if r_ is None else np.interp(tt, np.arange(len(d)) * 0.1, d))
            if r_ is not None: ft[-1] = (r_['s0'] + r_['a'] * ft[-1]) / L
        ft = np.array(ft); BP = float(os.environ.get('BPATH', 0.5))
        res['fts'] = np.where(np.isfinite(ft), (1 - BP) * res['fts'] + BP * ft, res['fts'])
    T10 = tel[c]; Q = np.stack([np.interp(TS * T, np.arange(len(T10)) * 0.1, T10[:, j]) for j in (0, 1)], 1)
    es = L * abs(res['fs'] - tr.fraction_start); ep = L * abs((res['fe'] - res['fs']) - (tr.fraction_end - tr.fraction_start))
    Pm = map_xy(k, np.clip(res['fts'], 0, 1)); Pv = umeyama(vo_path(vo[c], T), Pm); PATHS[c] = (Pm, Pv, Q, k)
    rows.append(dict(fs=res['fs'], fe=res['fe'], T=T, tfs=tr.fraction_start, tfe=tr.fraction_end, clip_id=c, k=k, es=es, ep=ep, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), sp=s_path(Pm, Q),
                     spb=s_path(0.5 * Pm + 0.5 * Pv, Q), spv=s_path(vo_path(vo[c], T), Q), nsame=len(bad)))
R = pd.DataFrame(rows); R['score'] = 0.1 + 0.25 * R.ss + 0.15 * R.sn + 0.5 * R.spb
print('n', len(R), R[['ss', 'sn', 'sp', 'spb', 'spv', 'score']].mean().round(4).to_dict(), 'es med %.2f ep med %.2f' % (R.es.median(), R.ep.median()))
if os.environ.get('SAVE'): R.to_pickle(os.environ['SAVE'])
if os.environ.get('SAVEP'): np.save(os.environ['SAVEP'], PATHS, allow_pickle=True)
