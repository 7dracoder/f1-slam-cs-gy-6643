"""CHO (unseen circuits): pseudo-label round. Start from consensus placements (cho3h.pkl), then each clip is re-fitted
with lfit on frame neighbours from OTHER held-out clips (query-query kNN), whose per-frame positions are the
current pseudo labels; own consensus start enters as a prior candidate set. Sisters excluded (telemetry, sim only).
env: KNN (knn_cho | knn2_cho), Q, KP, WOWN (weight of own-placement candidates)"""
import os, glob, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit
import unseen_graph as UG
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
R0 = pd.read_pickle(C + 'cho3h.pkl').set_index('clip_id')
z = np.load(C + os.environ.get('KNN', 'knn2_cho') + '.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
vI, vS = z['vvI'][:, :32], z['vvS'][:, :32].astype(np.float32)
mo = np.load(C + 'hyb2_cho_1.0.npy', allow_pickle=True).item()
Q = float(os.environ.get('Q', 0.9)); KP = int(os.environ.get('KP', 8)); WOWN = float(os.environ.get('WOWN', 0.3))
order = np.argsort(qcl, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(qcl[order], minlength=len(tid)))]
clips = np.unique(qcl); info = {}; pos = np.full(len(hq), np.nan)
for ci in clips:
    c = tid[ci]; rr = order[bnd[ci]:bnd[ci + 1]]; rr = rr[np.argsort(qfi[rr])]
    d = UG.clip_series(mo[c], len(rr))[0]; r = R0.loc[c]
    a = 1.0; s0 = r.s0  # consensus start (m, map arc ~ fraction*L)
    info[ci] = (c, rr, d, r.k, t.duration_s[c], t.fraction_start[c], t.fraction_end[c])
    pos[rr] = s0 + a * d
qtrk = np.array([info[ci][3] for ci in qcl])
# sisters (telemetry) for honesty
SIS = {}
df = pd.DataFrame([(ci, info[ci][3], info[ci][5], info[ci][6]) for ci in clips], columns=['ci', 'k', 'fs', 'fe'])
for k, g in df.groupby('k'):
    g = g.values
    for x in range(len(g)):
        ca, _, fa, ea = g[x]; Ta = tel[tid[ca]]
        for y in range(len(g)):
            cb, _, fb, eb = g[y]
            if cb == ca or fb >= ea or eb <= fa or min(ea, eb) - max(fa, fb) < 0.002: continue
            f = np.linspace(max(fa, fb), min(ea, eb), 15); Tb = tel[tid[cb]]
            if np.abs(np.interp(f, Ta[:, 4], Ta[:, 3]) - np.interp(f, Tb[:, 4], Tb[:, 3])).mean() < 0.5: SIS.setdefault(ca, []).append(cb)
# confidence from consensus: agreement of own line with neighbours' positions
conf = {}
for ci in clips:
    c, rr, d, k, T, _, _ = info[ci]
    I = vI[rr][:, :KP]; ok = (qcl[I] != ci) & (qtrk[I] == k) & ~np.isin(qcl[I], SIS.get(ci, []))
    e = np.abs(pos[I] - pos[rr][:, None]); m = ok & (e < 40)
    conf[ci] = np.median(e[m]) if m.sum() > 10 else 99
thr = np.quantile(list(conf.values()), Q); good = np.array([conf.get(x, 99) <= thr for x in range(len(tid))])
rows = []
for ci in clips:
    c, rr, d, k, T, tfs, tfe = info[ci]; L = TR[k][2]
    I = vI[rr][:, :KP]; ok = (qcl[I] != ci) & good[qcl[I]] & (qtrk[I] == k) & ~np.isin(qcl[I], SIS.get(ci, []))
    X = np.where(ok, pos[I], 0); W = np.exp((vS[rr][:, :KP] - 1) * 20) * ok
    own = pos[rr][:, None]; X = np.concatenate([X, own], 1); W = np.concatenate([W, np.full((len(rr), 1), WOWN)], 1)
    r = fit(X, W, d, k, T, scale=1.0, prior=30)
    s_old = pos[rr][0]; e_old = s_old + d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - 0.1 * (len(d) - 1), 0)
    for nm, fs, fe in (('old', s_old / L, e_old / L), ('new', (r['fs'] if r else s_old / L), (r['fe'] if r else e_old / L))):
        es = L * abs(fs - tfs); ep = L * abs((fe - fs) - (tfe - tfs))
        rows.append(dict(v=nm, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), es=es, ep=ep))
O = pd.DataFrame(rows); print(O.groupby('v')[['ss', 'sn']].mean().round(4).to_string(), O.groupby('v')[['es', 'ep']].median().round(2).to_string())
