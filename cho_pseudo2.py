"""CHO unseen: several pseudo-label rounds (see cho_pseudo.py). Each round re-selects confident clips (quantile QS
per round) by agreement with their neighbours, refits every clip, and updates the per-frame pseudo positions."""
import os, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit
import unseen_graph as UG
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
R0 = pd.read_pickle(C + 'cho3h.pkl').set_index('clip_id')
z = np.load(C + 'knn2_cho.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
vI, vS = z['vvI'][:, :8], z['vvS'][:, :8].astype(np.float32)
mo = np.load(C + 'hyb2_cho_1.0.npy', allow_pickle=True).item()
QS = [float(x) for x in os.environ.get('QS', '0.9,0.9,0.9').split(',')]
order = np.argsort(qcl, kind='stable'); bnd = np.r_[0, np.cumsum(np.bincount(qcl[order], minlength=len(tid)))]
clips = np.unique(qcl); info = {}; pos = np.full(len(hq), np.nan); line = {}
for ci in clips:
    c = tid[ci]; rr = order[bnd[ci]:bnd[ci + 1]]; rr = rr[np.argsort(qfi[rr])]
    d = UG.clip_series(mo[c], len(rr))[0]
    info[ci] = (c, rr, d, R0.k[c], t.duration_s[c], t.fraction_start[c], t.fraction_end[c])
    line[ci] = (R0.s0[c], 1.0); pos[rr] = R0.s0[c] + d
qtrk = np.array([info[ci][3] for ci in qcl])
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


def score(tag):
    rows = []
    for ci in clips:
        c, rr, d, k, T, tfs, tfe = info[ci]; L = TR[k][2]; s0, a = line[ci]
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - 0.1 * (len(d) - 1), 0)
        es = abs(s0 - tfs * L); ep = abs(a * dT - (tfe - tfs) * L)
        rows.append((max(0, 1 - es / 100), max(0, 1 - ep / 60)))
    r = np.array(rows).mean(0); print(tag, 'ss %.4f sn %.4f' % tuple(r), flush=True)


score('round 0')
for rnd, q in enumerate(QS):
    conf = {}
    for ci in clips:
        c, rr, d, k, T, _, _ = info[ci]; I = vI[rr]
        ok = (qcl[I] != ci) & (qtrk[I] == k) & ~np.isin(qcl[I], SIS.get(ci, []))
        e = np.abs(pos[I] - pos[rr][:, None]); m = ok & (e < 40); conf[ci] = np.median(e[m]) if m.sum() > 10 else 99
    thr = np.quantile(list(conf.values()), q); good = np.array([conf.get(x, 99) <= thr for x in range(len(tid))])
    newpos = pos.copy(); newline = {}
    for ci in clips:
        c, rr, d, k, T, _, _ = info[ci]; I = vI[rr]
        ok = (qcl[I] != ci) & good[qcl[I]] & (qtrk[I] == k) & ~np.isin(qcl[I], SIS.get(ci, []))
        X = np.concatenate([np.where(ok, pos[I], 0), pos[rr][:, None]], 1)
        W = np.concatenate([np.exp((vS[rr] - 1) * 20) * ok, np.full((len(rr), 1), 0.3)], 1)
        r = fit(X, W, d, k, T, scale=1.0, prior=float(os.environ.get('PRIOR', 30)))
        newline[ci] = (r['s0'], r['a']) if r else line[ci]
        newpos[rr] = newline[ci][0] + newline[ci][1] * d
    pos, line = newpos, newline
    score(f'round {rnd + 1} (Q {q})')
