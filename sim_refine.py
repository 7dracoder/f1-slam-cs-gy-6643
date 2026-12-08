"""Seen sim: does val-val style graph refinement (holdout-holdout frame links, CS.refine) improve lfit placements?"""
import os, numpy as np, pandas as pd
from metric import TR
import unseen_graph as UG, consensus as CS
R = pd.read_pickle(os.environ.get('IN', '/Volumes/T9/f1-work/cho/lfit_sim2.pkl')).set_index('clip_id')
z = np.load('knn_sim2.npz', mmap_mode='r'); tid, tc, hq = z['tid'], z['tc'], np.asarray(z['hq'])
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
vo = np.load(os.environ.get('VO', 'vo_train.npy'), allow_pickle=True).item()
L = UG.links(qcl, qfi, np.asarray(z['vvI'][:, :5]), np.asarray(z['vvS'][:, :5]).astype(np.float32), th=float(os.environ.get('TH', 0.93)))
L = L[[tid[a] in R.index and tid[b] in R.index and R.k[tid[a]] == R.k[tid[b]] for a, b in zip(L.ca, L.cb)]]
print('link pairs', L.groupby(['ca', 'cb']).ngroups)
n_of = pd.Series(qfi).groupby(qcl).max() + 1
D = {ci: UG.clip_series(vo[tid[ci]], int(n_of[ci]))[0] for ci in set(L.ca) | set(L.cb)}
rows = []
for k, g in R.groupby('k'):
    Lm = TR[k][2]; mem = [ci for ci in D if R.k[tid[ci]] == k]
    if not mem: continue
    s = {}; a = {}
    for ci in mem:
        r = R.loc[tid[ci]]; d = D[ci]; tk = np.arange(len(d)) * 0.1
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(r['T'] - tk[-1], 0)
        s[ci] = r.fs * Lm; a[ci] = (r.fe - r.fs) * Lm / dT
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
    s2, a2 = CS.refine(s, a, Lk, D, 1.0, iters=int(os.environ.get('IT', 3)), prior=float(os.environ.get('RP', 1.0)), keep_own=float(os.environ.get('KO', 0.3)))
    for ci in mem:
        r = R.loc[tid[ci]]; d = D[ci]; tk = np.arange(len(d)) * 0.1
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(r['T'] - tk[-1], 0)
        for nm, ss, aa in (('old', s[ci], a[ci]), ('new', s2[ci], a2[ci])):
            es = abs(ss - r.tfs * Lm); ep = abs(aa * dT - (r.tfe - r.tfs) * Lm)
            rows.append(dict(v=nm, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), es=es, ep=ep))
O = pd.DataFrame(rows)
print('linked clips', len(O) // 2); print(O.groupby('v')[['ss', 'sn', 'es', 'ep']].mean().round(4))
