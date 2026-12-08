"""Sim of the val situation: some cars are absent from train. Holdout clips of half the car clusters use car-out
retrieval (lfit_carout.pkl), the rest lap-honest retrieval (lfit_sim2.pkl). Test transductive repair: unknown-car
clips take start/end positions implied by frame links to known-car clips (place-model val-val links).
env: WO = weight of own estimate, MINP = min linked known clips, SEED"""
import os, numpy as np, pandas as pd
from metric import TR
import unseen_graph as UG
C = '/Volumes/T9/f1-work/cho/'
K = pd.read_pickle(C + 'lfit_sim2.pkl').set_index('clip_id'); U = pd.read_pickle(C + 'lfit_carout.pkl').set_index('clip_id')
cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
rng = np.random.RandomState(int(os.environ.get('SEED', 0))); labs = sorted(set(CAR.values()))
unk = set(rng.choice(labs, len(labs) // 2 + 4, replace=False))   # ~60% unknown, as in val
z = np.load(os.environ.get('VV', 'knn3_sim.npz'), mmap_mode='r'); tid, tc, hq = z['tid'], z['tc'], np.asarray(z['hq'])
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
vo = np.load(C + 'hyb_lap_0.85.npy', allow_pickle=True).item()
L = UG.links(qcl, qfi, np.asarray(z['vvI'][:, :5]), np.asarray(z['vvS'][:, :5]).astype(np.float32), th=float(os.environ.get('TH', 0.8)), minm=int(os.environ.get('MINM', 6)))
names = tid
B = {}
for c in K.index:
    B[c] = U.loc[c] if (CAR[c] in unk and c in U.index) else K.loc[c]
isunk = {c: CAR[c] in unk for c in K.index}
n_of = pd.Series(qfi).groupby(qcl).max() + 1
D = {}
def dist(ci):
    if ci not in D: D[ci] = UG.clip_series(vo[names[ci]], int(n_of[ci]))[0]
    return D[ci]
WO = float(os.environ.get('WO', 0.3)); MINP = int(os.environ.get('MINP', 2))
rows = []
L = L[[names[a] in B and names[b] in B and B[names[a]].k == B[names[b]].k for a, b in zip(L.ca, L.cb)]]
print('links', L.groupby(['ca', 'cb']).ngroups)
g = L.groupby('ca')
for c in K.index:
    r = B[c]; k = r.k; Lm = TR[k][2]; s_own, e_own = r.fs * Lm, r.fe * Lm
    s_new, e_new = s_own, e_own
    ci = np.where(names == c)[0][0]
    if isunk[c] and ci in g.groups:
        G = g.get_group(ci); G = G[[not isunk[names[b]] for b in G.cb]]
        if G.cb.nunique() >= MINP:
            dA = dist(ci); dT = r.fe * Lm - r.fs * Lm  # own span
            imp = []
            for b, Gb in G.groupby('cb'):
                rb = B[names[b]]; dB = dist(b); ab = (rb.fe - rb.fs) * Lm / max(dB[-1], 1)
                a_ = (r.fe - r.fs) * Lm / max(dA[-1], 1)
                v = np.median([rb.fs * Lm + ab * dB[j] - a_ * dA[i] for i, j in zip(Gb.fa, Gb.fb)])
                imp.append(v)
            sm = np.median(imp)
            if abs(sm - s_own) < 60:
                s_new = WO * s_own + (1 - WO) * sm; e_new = s_new + (e_own - s_own)
    for nm, s_, e_ in (('base', s_own, e_own), ('xcar', s_new, e_new)):
        es = abs(s_ - r.tfs * Lm); ep = abs((e_ - s_) - (r.tfe - r.tfs) * Lm)
        rows.append(dict(v=nm, unk=isunk[c], ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), es=es))
O = pd.DataFrame(rows)
print(O.groupby(['v', 'unk'])[['ss', 'sn', 'es']].agg(['mean']).round(4).to_string())
print('changed', ((O[O.v == 'xcar'].es.values - O[O.v == 'base'].es.values) != 0).sum())
