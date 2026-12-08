"""CHO sim, oracle track: consensus placement. env GAIN=oracle|map|<float>, TAU, CAP, W, ROUNDS, TH"""
import os, glob, numpy as np, pandas as pd, unicodedata
from metric import TR, map_xy, s_path
from mapmatch import s_to_frac
import unseen_graph as UG, consensus as CS
from metric import umeyama
from fuse import vo_path
TS = np.array([.25, .35, .45, .55, .65, .75])
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load('/Volumes/T9/f1-work/cho/' + os.environ.get('KNN', 'knn_cho') + '.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc); qcl = clg[hq]; qfi = hq - st[qcl]
vo = {}
for f in sorted(glob.glob(os.environ.get('VO', '/Volumes/T9/f1-work/cho/vo_train_cho*.npy'))): vo.update(np.load(f, allow_pickle=True).item())
clips = sorted(set(qcl)); n_of = pd.Series(qfi).groupby(qcl).max() + 1
D, TH = {}, {}
for c in clips: D[c], TH[c] = UG.clip_series(vo[tid[c]], int(n_of[c]))
L = UG.links(qcl, qfi, z['vvI'], z['vvS'].astype(np.float32), th=float(os.environ.get('TH', 0.93)))
trk = {c: t.track[tid[c]] for c in clips}
L = L[[trk[a] == trk[b] for a, b in zip(L.ca, L.cb)]]
GE = pd.read_pickle('/Volumes/T9/f1-work/cho/gain_est.pkl').groupby('k').a.median()
rows = []; PATHS = {}
for k in sorted(set(trk.values())):
    mem = [c for c in clips if trk[c] == k]; Lm = TR[k][2]
    gm = os.environ.get('GAIN', 'map')
    if gm == 'oracle':
        g = np.median([np.hypot(np.diff(tel[tid[c]][:, 0]), np.diff(tel[tid[c]][:, 1])).sum() / max(D[c][min(len(D[c]), len(tel[tid[c]])) - 1], 1) for c in mem])
    elif gm == 'map': g = GE[k] * float(os.environ.get('GCORR', 1.0))
    else: g = float(gm)
    LAM = float(os.environ.get('LAM', 0))
    if LAM:
        SPD = {c: np.diff(np.r_[D[c], D[c][-1] + (D[c][-1] - D[c][-2])]) / 0.1 for c in mem}
        C = {c: CS.cost_curve_speed(k, D[c], TH[c], SPD[c], g, LAM, 'cho') for c in mem}
    else:
        C = {c: CS.cost_curve(k, D[c], TH[c], g) for c in mem}
    if os.environ.get('LMC'):  # learned map matcher: subtract LMB * log-prob (same 2 m start grid); LMS shifts its grid
        if 'LMD' not in globals(): globals()['LMD'] = np.load(os.environ['LMC'], allow_pickle=True).item()
        b_ = float(os.environ.get('LMB', 0.005)); sh = int(round(float(os.environ.get('LMS', 0)) / CS.STEP))
        for c in mem:
            lp = LMD[tid[c]]; cc = C[c]; n = min(len(lp), len(cc)); lp2 = np.full(len(cc), np.nan)
            src = lp[:n]
            if sh > 0: lp2[sh:n] = src[:n - sh]
            elif sh < 0: lp2[:n + sh] = src[-sh:n]
            else: lp2[:n] = src
            C[c] = cc - b_ * np.nan_to_num(lp2, nan=-50)
    P = CS.pair_offsets(L[L.ca.isin(mem) & L.cb.isin(mem)], D, g)
    if os.environ.get('SISX'):
        # same-lap sister pairs with an exact time offset (what audio gives, +-10 ms): s_b - s_a = d_a(t) - d_b(t + dt)
        SLx = np.load('/Volumes/T9/f1-work/cho/sis_cho.npy', allow_pickle=True).item()
        mset = set(mem); extra = []
        for (a, b), dt in SLx.items():
            if a not in mset or b not in mset: continue
            da, db = D[a], D[b]; ta = np.arange(len(da)) * 0.1; tb = np.arange(len(db)) * 0.1
            t0, t1 = max(0, -dt), min(ta[-1], tb[-1] - dt)
            if t1 - t0 < 1.0: continue
            tt = np.linspace(t0, t1, 10); rel = g * (np.interp(tt, ta, da) - np.interp(tt + dt, tb, db))
            extra.append((a, b, float(np.median(rel)), int(os.environ.get('SISW', 50))))
        if extra:
            E_ = pd.DataFrame(extra, columns=['a', 'b', 'median', 'size'])
            P = pd.concat([P.merge(E_[['a', 'b']], on=['a', 'b'], how='left', indicator=True).query('_merge == "left_only"').drop(columns='_merge'), E_])
        print('   sister pairs used', len(extra))
    best, _ = CS.consensus(C, P, tau=float(os.environ.get('TAU', 0.02)), cap=float(os.environ.get('CAP', 4)), w=float(os.environ.get('W', 1)), rounds=int(os.environ.get('ROUNDS', 2)))
    print(k, 'gain %.3f' % g, 'pairs', len(P))
    aa = {c: g for c in mem}
    if int(os.environ.get('REF', 0)):
        Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
        best, aa = CS.refine(best, aa, Lk, D, g, iters=int(os.environ.get('REF')), prior=float(os.environ.get('RPRIOR', 1.0)))
    if os.environ.get('FIX'):
        Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
        best, nf = CS.fix_gross(best, aa, Lk, D, thr=float(os.environ.get('FIX')))
        print('   fixed', nf)
    for c in mem:
        SV = [float(x) for x in os.environ.get('SHIFTV', '').split(',') if x]; s0 = best[c] + (SV[0] + SV[1] * (D[c][5] - D[c][0]) / 0.5 if SV else float(os.environ.get('SHIFT', 0))); ac = aa[c]; tr = t.loc[tid[c]]; T = tr.duration_s; d = D[c]; tk = np.arange(len(d)) * 0.1
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
        fs = s_to_frac(k, s0); fe = s_to_frac(k, s0 + ac * dT); fts = np.array([s_to_frac(k, s0 + ac * x) for x in np.interp(TS * T, tk, d)])
        T10 = tel[tid[c]]; Q = np.stack([np.interp(TS * T, np.arange(len(T10)) * 0.1, T10[:, j]) for j in (0, 1)], 1)
        es = Lm * abs(fs - tr.fraction_start); ep = Lm * abs((fe - fs) - (tr.fraction_end - tr.fraction_start))
        Pm = map_xy(k, np.clip(fts, 0, 1)); Pv = umeyama(vo_path(vo[tid[c]], T), Pm)
        bl = {f'spb{w}': s_path((1 - w) * Pm + w * Pv, Q) for w in (0.2, 0.4, 0.6)}
        if os.environ.get('SAVEP'): PATHS[tid[c]] = (Pm, Pv, Q)
        rows.append(dict(**bl, clip_id=tid[c], s0=s0, dv=dT, g=g, T=T, true_span=(tr.fraction_end - tr.fraction_start) * Lm, true_s0=tr.fraction_start * Lm,
                         yaw=abs(TH[c][-1] - TH[c][0]), k=k, es=es, ep=ep, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), sp=s_path(map_xy(k, np.clip(fts, 0, 1)), Q)))
R = pd.DataFrame(rows); R['score'] = 0.1 + 0.25 * R.ss + 0.15 * R.sn + 0.5 * R.sp
if os.environ.get('SAVE'): R.to_pickle(os.environ['SAVE'])
if os.environ.get('SAVEP'): np.save(os.environ['SAVEP'], PATHS, allow_pickle=True)
print('path blends', R.filter(like='spb').mean().round(4).to_dict())
print(R.groupby('k')[['ss', 'sn', 'sp', 'score']].mean().round(4).to_string())
print('ALL', R[['ss', 'sn', 'sp', 'score']].mean().round(4).to_dict(), 'es med %.1f ep med %.1f  frac es>50 %.3f' % (R.es.median(), R.ep.median(), (R.es > 50).mean()))
