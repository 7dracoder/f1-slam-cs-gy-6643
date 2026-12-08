"""Car-held-out sim for transductive pseudo-labels. Queries: all train clips of car clusters 18/7/0 (3806 clips),
DB: train without those cars. Distances: true arc length x (1 + N(0, 0.03)) per clip (stands in for audio).
Round 0: lfit on DB neighbours. Rounds 1..R: confident query clips become pseudo-labelled DB entries; every clip is
re-fitted with DB + pseudo neighbours (query-query kNN of the same embedding).
env: KNN (knn_car | knn2_car), R rounds, Q confident quantile, WP pseudo weight, KP pseudo neighbours"""
import os, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit, F, TRK
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load(C + os.environ.get('KNN', 'knn_car') + '.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)])
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
hI, hS = z['hI'][:, :32], z['hS'][:, :32].astype(np.float32); vI, vS = z['vvI'][:, :32], z['vvS'][:, :32].astype(np.float32)
qcl = cl[hq]; qfi = hq - st[qcl]
rng = np.random.RandomState(0)
clips = np.unique(qcl); rows_of = {}
order = np.argsort(qcl, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(qcl[order], minlength=len(tid)))]
info = {}
for ci in clips:
    c = tid[ci]; rr = order[bnd[ci]:bnd[ci + 1]]; rr = rr[np.argsort(qfi[rr])]
    T = tel[c]; n = len(rr); m = min(n, len(T))
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(T[:m, 0]), np.diff(T[:m, 1])))])
    if m < n: arc = np.concatenate([arc, arc[-1] + np.arange(1, n - m + 1) * (arc[-1] - arc[-2])])
    d = arc * (1 + rng.normal(0, 0.03))
    tr = t.loc[c]; info[ci] = (c, rr, d, tr.track, tr.duration_s, tr.fraction_start, tr.fraction_end)
R = int(os.environ.get('R', 2)); Q = float(os.environ.get('Q', 0.5)); WP = float(os.environ.get('WP', 1.0)); KP = int(os.environ.get('KP', 8))
qtrk = np.array([info[ci][3] for ci in qcl])  # track of each query row's clip
NOSIS = os.environ.get('NOSIS', '1') == '1'
SIS = {}
if NOSIS:  # same-lap sister clips (overlapping fractions, identical speed trace): their audio would share errors
    df = pd.DataFrame([(ci, info[ci][3], info[ci][5], info[ci][6]) for ci in clips], columns=['ci', 'k', 'fs', 'fe'])
    for k, g in df.groupby('k'):
        g = g.values
        for a in range(len(g)):
            ca, _, fa, ea = g[a]; Ta = tel[tid[ca]]
            for b in range(len(g)):
                cb, _, fb, eb = g[b]
                if cb == ca or fb >= ea or eb <= fa: continue
                lo, hi = max(fa, fb), min(ea, eb)
                if hi - lo < 0.002: continue
                f = np.linspace(lo, hi, 15); Tb = tel[tid[cb]]
                if np.abs(np.interp(f, Ta[:, 4], Ta[:, 3]) - np.interp(f, Tb[:, 4], Tb[:, 3])).mean() < 0.5:
                    SIS.setdefault(ca, []).append(cb)
    print('clips with sisters in the query set', len(SIS), flush=True)


def db_cands(rr, k):
    I = hI[rr]; ok = Tg[I] == k; W = np.exp((hS[rr] - 1) * 20) * ok
    o = np.argsort(-W, 1)[:, :8]
    return np.take_along_axis(np.where(ok, Fg[I] * TR[k][2], 0), o, 1), np.take_along_axis(W, o, 1)


pos = np.full(len(hq), np.nan); conf = {}
for rnd in range(R + 1):
    if rnd > 0:
        QQ = [float(x) for x in os.environ.get('QS', str(Q)).split(',')]; thr = np.quantile(list(conf.values()), QQ[min(rnd, len(QQ)) - 1]); good = {ci for ci, v in conf.items() if v <= thr}
        goodrow = np.isin(qcl, list(good))
    newpos = np.full(len(hq), np.nan); res_rows = []
    for ci in clips:
        c, rr, d, k, T, tfs, tfe = info[ci]; L = TR[k][2]
        X, W = db_cands(rr, k)
        if rnd > 0:
            I = vI[rr][:, :KP]; ok = (qcl[I] != ci) & goodrow[I] & (qtrk[I] == k) & np.isfinite(pos[I])
            if NOSIS: ok &= ~np.isin(qcl[I], SIS.get(ci, []))
            ok &= vS[rr][:, :KP] < float(os.environ.get('SMAX', 9))
            Xp = np.where(ok, pos[I], 0); Wp = np.exp((vS[rr][:, :KP] - 1) * 20) * ok * WP
            X = np.concatenate([X, Xp], 1); W = np.concatenate([W, Wp], 1)
        r = fit(X, W, d, k, T, scale=1.0)
        if r is None: continue
        n_ = len(rr); w0 = np.arange(n_) < max(5, 0.3 * n_); w1 = np.arange(n_) >= min(n_ - 5, 0.7 * n_)
        r0 = fit(X, W * w0[:, None], d, k, T, prior=30, scale=r['a']); r1 = fit(X, W * w1[:, None], d, k, T, prior=30, scale=r['a'])
        fs, fe = r['fs'], r['fe']
        if r0 is not None and r1 is not None: fs = 0.5 * fs + 0.5 * r0['fs']; fe = 0.5 * fe + 0.5 * r1['fe']
        line = r['s0'] + r['a'] * d[:n_]
        newpos[rr] = line
        res = np.abs(X - line[:, None]); m_ = (W > 0) & (res < 40)
        conf[ci] = np.median(res[m_]) if m_.sum() > 10 else 99
        es = L * abs(fs - tfs); ep = L * abs((fe - fs) - (tfe - tfs))
        res_rows.append(dict(ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), es=es, ep=ep, conf=conf[ci]))
    pos = newpos
    if os.environ.get('SAVEPOS') and rnd == R:
        # per-clip pseudo track fractions per frame (for place-model self-training)
        lab = {info[ci][0]: (newpos[info[ci][1]] / TR[info[ci][3]][2]).astype(np.float32) for ci in clips}
        np.save(os.environ['SAVEPOS'], lab, allow_pickle=True); print('saved pseudo labels', len(lab))
    O = pd.DataFrame(res_rows)
    hi = O.conf <= O.conf.quantile(Q)
    print('round', rnd, 'n', len(O), 'ss %.4f sn %.4f  es med %.2f ep med %.2f | confident half es med %.2f, rest %.2f' % (
        O.ss.mean(), O.sn.mean(), O.es.median(), O.ep.median(), O.es[hi].median(), O.es[~hi].median()), flush=True)
