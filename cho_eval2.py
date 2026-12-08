"""CHO sim, oracle track: chain2 (per-clip offset+scale from frame links), one circuit gain from the largest
component(s) fitted to the map, then shift per component; small components fall back to per-clip map match.
env: VO glob, TH link threshold, PRIOR scale prior, TOPK links, MINM"""
import os, glob, numpy as np, pandas as pd, unicodedata
from metric import TR, map_xy, s_path
from mapmatch import match, s_to_frac
import unseen_graph as UG
TS = np.array([.25, .35, .45, .55, .65, .75])
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
z = np.load('/Volumes/T9/f1-work/cho/' + os.environ.get('KNN', 'knn_cho') + '.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc)
qcl = clg[hq]; qfi = hq - st[qcl]
vo = {}
for f in sorted(glob.glob(os.environ.get('VO', '/Volumes/T9/f1-work/cho/vo_train_cho*.npy'))): vo.update(np.load(f, allow_pickle=True).item())
clips = sorted(set(qcl)); n_of = pd.Series(qfi).groupby(qcl).max() + 1
D, TH = {}, {}
for c in clips: D[c], TH[c] = UG.clip_series(vo[tid[c]], int(n_of[c]))
L = UG.links(qcl, qfi, z['vvI'], z['vvS'].astype(np.float32), th=float(os.environ.get('TH', 0.93)), topk=int(os.environ.get('TOPK', 5)), minm=int(os.environ.get('MINM', 6)))
trk = {c: t.track[tid[c]] for c in clips}
L = L[[trk[a] == trk[b] for a, b in zip(L.ca, L.cb)]]
PRIOR = float(os.environ.get('PRIOR', 0.3)); MINC = int(os.environ.get('MINC', 3))
GAINS = np.arange(0.8, 1.25, 0.01)
rows = []
for k in sorted(set(trk.values())):
    mem = [c for c in clips if trk[c] == k]; Lm = TR[k][2]
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
    s, a, comp, res = UG.chain2(mem, D, Lk, prior=PRIOR)
    comps = pd.Series(comp); sizes = comps.value_counts()
    big = list(comps[comps == sizes.index[0]].index)
    cost, S, g = UG.place2(k, big, s, a, D, TH, GAINS)
    print(k, 'clips', len(mem), 'comps', len(sizes), 'largest', sizes.iloc[:4].tolist(), 'link res med %.2f' % np.median(res), 'gain %.3f' % g,
          'a_c spread %.3f' % np.std([a[c] for c in big]))
    for cid, sz in sizes.items():
        ms = list(comps[comps == cid].index)
        if sz >= MINC:
            if cid == sizes.index[0]: SS = S
            else: _, SS, _ = UG.place2(k, ms, s, a, D, TH, np.array([g]))
            pos = {c: (g * s[c] + SS, g * a[c]) for c in ms}
        else:
            pos = {}
            for c in ms:
                _, _, s0, al = match(vo[tid[c]], [k], alphas=np.array([g * 0.97, g, g * 1.03]))[0]; pos[c] = (s0, al)
        for c in ms:
            s0, al = pos[c]; tr = t.loc[tid[c]]; T = tr.duration_s
            d = D[c]; tk = np.arange(len(d)) * 0.1
            dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
            fs = s_to_frac(k, s0); fe = s_to_frac(k, s0 + al * dT); fts = np.array([s_to_frac(k, s0 + al * x) for x in np.interp(TS * T, tk, d)])
            T10 = tel[tid[c]]; Q = np.stack([np.interp(TS * T, np.arange(len(T10)) * 0.1, T10[:, j]) for j in (0, 1)], 1)
            es = Lm * abs(fs - tr.fraction_start); ep = Lm * abs((fe - fs) - (tr.fraction_end - tr.fraction_start))
            rows.append(dict(k=k, sz=sz, es=es, ep=ep, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), sp=s_path(map_xy(k, np.clip(fts, 0, 1)), Q)))
R = pd.DataFrame(rows); R['score'] = 0.1 + 0.25 * R.ss + 0.15 * R.sn + 0.5 * R.sp
print(R.groupby('k')[['ss', 'sn', 'sp', 'score']].mean().round(4).to_string())
print('ALL', R[['ss', 'sn', 'sp', 'score']].mean().round(4).to_dict(), 'es med %.1f ep med %.1f' % (R.es.median(), R.ep.median()))
print(R.groupby(R.sz >= MINC)[['ss', 'sn', 'sp', 'score']].agg(['mean', 'size']).round(4).to_string())
