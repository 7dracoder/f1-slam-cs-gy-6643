"""Per-circuit audio weight for seen clips, chosen on one half of the val seen clips by the retrieval-span stand-in
(median |distance - knn span|) and checked on the other half. Writes a hybrid motion with the chosen weights.
usage: circ_w.py out.npy"""
import os, sys, json, numpy as np, pandas as pd
from metric import TR
from lfit import fit, vo_dist, F, TRK
from fuse import UNSEEN
C = '/Volumes/T9/f1-work/cho/'
KN = ['/Volumes/T9/f1-work/knn3_v1', '/Volumes/T9/f1-work/knn4_v1', '/Volumes/T9/f1-work/knn5_v1']
Z = [np.load(f + '.npz', mmap_mode='r') for f in KN]
tid, tc, vid, vc = Z[0]['tid'], Z[0]['tc'], Z[0]['vid'], Z[0]['vc']
cl = np.repeat(np.arange(len(tid)), tc); Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
VI = [np.asarray(z['vI'][:, :8]) for z in Z]; VS = [np.asarray(z['vS'][:, :8]).astype(np.float32) for z in Z]
st = np.concatenate([[0], np.cumsum(vc)]); dur = json.load(open('durations.json')); sub = pd.read_csv('sub_A11.csv').set_index('clip_id')
vo = np.load('vo_validation.npy', allow_pickle=True).item(); au = np.load(C + 'aud6_val_carcal.npy', allow_pickle=True).item()
WS = [0.3, 0.5, 0.7, 0.85, 1.0]
rows = []
for ci, c in enumerate(vid):
    k = sub.track[c]
    if k in UNSEEN: continue
    rr = np.arange(st[ci], st[ci + 1]); n = len(rr); L = TR[k][2]
    m = vo[c]; dv = np.hypot(m[:, 0], m[:, 1]); p = au[c]; pa = np.interp(np.arange(len(m)) + 0.5, np.arange(len(p)), p) * 0.1
    X = np.concatenate([np.where(Tg[I[rr]] == k, Fg[I[rr]] * L, 0) for I in VI], 1)
    W = np.concatenate([np.exp((S[rr] - 1) * 20) * (Tg[I[rr]] == k) for I, S in zip(VI, VS)], 1)
    dmix = np.concatenate([[0], np.cumsum(0.5 * dv + 0.5 * pa)]); d0 = np.interp(np.arange(n), np.arange(len(dmix)), dmix)  # neutral distance for the retrieval span
    T = dur[c] - 0.02; w0 = np.arange(n) < 0.25 * n; w1 = np.arange(n) >= 0.75 * n
    r0 = fit(X, W * w0[:, None], d0, k, T); r1 = fit(X, W * w1[:, None], d0, k, T)
    if r0 is None or r1 is None: continue
    ks = (r1['s0'] + r1['a'] * d0[n - 1]) - r0['s0']
    rec = dict(c=c, k=k, half=int(c[:6], 16) % 2)
    for w in WS:
        dn = np.concatenate([[0], np.cumsum((1 - w) * dv + w * pa)]); rec[w] = abs(dn[min(n - 1, len(dn) - 1)] - ks)
    rows.append(rec)
R = pd.DataFrame(rows)
A, B = R[R.half == 0], R[R.half == 1]
best = {k: max(WS, key=lambda w: -g[w].median()) for k, g in A.groupby('k')}
fixed = B[0.85].median(); chosen = np.median([r[best[r.k]] for _, r in B.iterrows()])
print('held-out half: fixed 0.85 -> %.2f ; per-circuit -> %.2f' % (fixed, chosen)); print(best)
best_all = {k: max(WS, key=lambda w: -g[w].median()) for k, g in R.groupby('k')}
out = {}
for c, m in vo.items():
    k = sub.track[c]; w = best_all.get(k, 1.0 if k in UNSEEN else 0.85)
    p = au[c]; pa = np.interp(np.arange(len(m)) + 0.5, np.arange(len(p)), p) * 0.1; d = np.hypot(m[:, 0], m[:, 1])
    s = ((1 - w) * d + w * pa) / np.maximum(d, 1e-6); mm = m.copy(); mm[:, 0] *= s; mm[:, 1] *= s; out[c] = mm.astype(np.float32)
np.save(sys.argv[1], out, allow_pickle=True); print('wrote', sys.argv[1], best_all)
