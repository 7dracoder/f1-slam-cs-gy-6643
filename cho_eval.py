"""Circuit-held-out sim for unseen circuits: chain + place with ORACLE track id (placement quality only).
env: VO=vo file (dict for held-out clips), TH=link sim threshold"""
import os, glob, numpy as np, pandas as pd, unicodedata
from metric import TR, map_xy, s_path
from mapmatch import MAPS, match, s_to_frac
import unseen_graph as UG
TS = np.array([.25, .35, .45, .55, .65, .75])
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
z = np.load('/Volumes/T9/f1-work/cho/' + os.environ.get('KNN', 'knn_cho') + '.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc)
qcl = clg[hq]; qfi = hq - st[qcl]
vo = {}
for f in sorted(glob.glob(os.environ.get('VO', '/Volumes/T9/f1-work/cho/vo_train_cho*.npy'))): vo.update(np.load(f, allow_pickle=True).item())
clips = sorted(set(qcl)); n_of = pd.Series(qfi).groupby(qcl).max() + 1
D, TH = {}, {}
for c in clips:
    D[c], TH[c] = UG.clip_series(vo[tid[c]], int(n_of[c]))
L = UG.links(qcl, qfi, z['vvI'], z['vvS'].astype(np.float32), th=float(os.environ.get('TH', 0.93)))
trk = {c: t.track[tid[c]] for c in clips}
L = L[[trk[a] == trk[b] for a, b in zip(L.ca, L.cb)]]
print('links', L.groupby(['ca', 'cb']).ngroups)
SC = float(os.environ.get('SCALE', 1.012))
tel = pd.read_csv('train_telemetry.csv'); g = {c: d for c, d in tel.groupby('clip_id') if c in set(tid[clips])}
rows = []
for k in sorted(set(trk.values())):
    mem = [c for c in clips if trk[c] == k]
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
    off, comp, P = UG.chain(mem, {c: SC * D[c] / SC for c in mem}, Lk, scale=SC)
    comps = pd.Series(comp)
    sizes = comps.value_counts()
    print(k, 'clips', len(mem), 'components', len(sizes), 'largest', sizes.iloc[:5].tolist(), 'link res med %.2f' % np.median(np.abs(P.res)) if len(P) else '')
    Lm = TR[k][2]
    for cid, sz in sizes.items():
        ms = list(comps[comps == cid].index)
        if sz >= 3:
            cost, S, gg = UG.place(k, ms, {c: SC * off[c] / SC for c in ms}, {c: SC * D[c] for c in ms}, TH,
                                   gains=np.arange(float(os.environ.get('G0', 0.8)), float(os.environ.get('G1', 1.25)), 0.01))
            pos = {c: (gg * (off[c]) + S, gg * SC) for c in ms}
        else:
            pos = {}
            for c in ms:
                cst, kk, s0, a = match(vo[tid[c]], [k])[0]; pos[c] = (s0, a)
        for c in ms:
            s0, a = pos[c]; tr = t.loc[tid[c]]; T = tr.duration_s
            d = D[c]; tk = np.arange(len(d)) * 0.1
            dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
            fs = s_to_frac(k, s0); fe = s_to_frac(k, s0 + a * dT); fts = np.array([s_to_frac(k, s0 + a * x) for x in np.interp(TS * T, tk, d)])
            dd = g[tid[c]]; Q = np.stack([np.interp(TS * T, dd.t_s, dd.x_m), np.interp(TS * T, dd.t_s, dd.y_m)], 1)
            es = Lm * abs(fs - tr.fraction_start); ep = Lm * abs((fe - fs) - (tr.fraction_end - tr.fraction_start))
            rows.append(dict(k=k, sz=sz, es=es, ep=ep, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), sp=s_path(map_xy(k, np.clip(fts, 0, 1)), Q)))
R = pd.DataFrame(rows); R['score'] = 0.1 + 0.25 * R.ss + 0.15 * R.sn + 0.5 * R.sp
print(R.groupby('k')[['ss', 'sn', 'sp', 'score']].mean().round(4).to_string())
print('ALL', R[['ss', 'sn', 'sp', 'score']].mean().round(4).to_dict(), 'es med %.1f ep med %.1f' % (R.es.median(), R.ep.median()))
R['big'] = R.sz >= 3
print(R.groupby('big')[['ss', 'sn', 'sp', 'score']].agg(['mean', 'size']).round(4).to_string())
if os.environ.get('SAVE'): R.to_pickle(os.environ['SAVE'])
