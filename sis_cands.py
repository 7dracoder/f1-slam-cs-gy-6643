"""Candidate same-lap pairs from predicted positions: every train clip on the same circuit whose fraction range
overlaps the query's predicted range, with the predicted audio lag (50 Hz frames).
usage: sis_cands.py val sub.csv | sim  -> /Volumes/T9/f1-work/ls/cands_{mode}.npy (qsplit, q, t, lag0)"""
import sys, json, numpy as np, pandas as pd, unicodedata
from metric import TR
from fuse import UNSEEN
mode = sys.argv[1]
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = np.load('tel10.npy', allow_pickle=True).item()
if mode == 'val':
    S = pd.read_csv(sys.argv[2]); S = S[~S.track.isin(UNSEEN)]
    Q = pd.DataFrame(dict(q=S.clip_id, k=S.track, fs=S.fraction_start, fe=S.fraction_end))
else:
    R = pd.read_pickle('/Volumes/T9/f1-work/cho/lfit_sim2_same.pkl')
    Q = pd.DataFrame(dict(q=R.clip_id, k=R.k, fs=R.fs, fe=R.fe))
by = {k: g for k, g in t.groupby('track')}
import os
ONLY_BEFORE = os.environ.get('ONLY_BEFORE') == '1'
_mo = np.load('/Volumes/T9/f1-work/cho/' + ('hyb11_val_s.npy' if mode == 'val' else 'hyb_lap_0.85.npy'), allow_pickle=True).item()
OWN = {c: np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]) for c, m in _mo.items()}
out = []
for _, r in Q.iterrows():
    g = by[r.k]; L = TR[r.k][2]; pad = 15 / L
    m = (g.fraction_start < r.fe + pad) & (g.fraction_end > r.fs - pad) & (g.clip_id != r.q)
    for c in g.clip_id[m]:
        T = tel[c]; tg = np.arange(len(T)) * 0.1; f = T[:, 4]
        if r.fs >= f[0]:
            if ONLY_BEFORE: continue
            t0 = np.interp(r.fs, f, tg)
        else:  # query starts first: time at which the QUERY reaches the train clip's start, from its own motion
            d = OWN[r.q]; tk = np.arange(len(d)) * 0.1; fo = r.fs + (r.fe - r.fs) * d / max(d[-1], 1e-6)
            t0 = -np.interp(f[0], fo, tk)
        out.append((mode, r.q, c, int(round(t0 / 0.02))))
np.save(f'/Volumes/T9/f1-work/ls/cands_{mode}.npy', np.array(out, dtype=object), allow_pickle=True)
print(mode, 'queries', len(Q), 'candidate pairs', len(out))
