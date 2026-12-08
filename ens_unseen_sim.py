"""Unseen: the user's sim placements for hidden-circuit clips (graph-refined-sim etc.) vs mine (CHO) on the same
clips, and blends of the two where they agree."""
import glob, numpy as np, pandas as pd, unicodedata
from metric import TR
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
M = pd.read_pickle('/Volumes/T9/f1-work/cho/cho3h.pkl').set_index('clip_id')
HID = ['2025_british', '2025_hungarian', '2025_spanish']
for f in sorted(glob.glob('/Volumes/T9/f1-work/experiments/*sim*.pkl')):
    U = pd.read_pickle(f); U = U.set_index('clip_id') if 'clip_id' in U.columns else U
    if 'fs' not in U.columns: continue
    idx = [c for c in U.index if c in M.index and t.track[c] in HID and U.track[c] == t.track[c]]
    if len(idx) < 30: continue
    L = np.array([TR[t.track[c]][2] for c in idx]); tfs = t.fraction_start[idx].values; tsp = (t.fraction_end - t.fraction_start)[idx].values
    mfs = M.s0[idx].values / L; mfe = mfs + M.dv[idx].values / L  # mine (gain 1)
    ufs, ufe = U.fs[idx].values, U.fe[idx].values
    agree = np.abs(mfs - ufs) * L < 20
    out = []
    for w in (0, 0.2, 0.4, 1.0):
        fs = np.where(agree, (1 - w) * mfs + w * ufs, mfs); fe = np.where(agree, (1 - w) * mfe + w * ufe, mfe)
        es = L * np.abs(fs - tfs); ep = L * np.abs((fe - fs) - tsp)
        out.append('w%.1f ss %.4f sn %.4f' % (w, np.maximum(0, 1 - es / 100).mean(), np.maximum(0, 1 - ep / 60).mean()))
    us = np.maximum(0, 1 - L * np.abs(ufs - tfs) / 100).mean()
    print(f.split('/')[-1], 'n', len(idx), 'theirs ss %.4f |' % us, ' | '.join(out))
