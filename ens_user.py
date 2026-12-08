"""Seen sim: does averaging lfit with the user's retrieval placement (retrieval-sim.pkl, same 1500 holdout) help?
Uses the NOSAME=0 lfit output (same DB conditions as the user's sim)."""
import numpy as np, pandas as pd
from metric import TR
R = pd.read_pickle('/Volumes/T9/f1-work/cho/lfit_sim2_same.pkl').set_index('clip_id')
U = pd.read_pickle('/Volumes/T9/f1-work/experiments/retrieval-sim.pkl')
U = U.set_index('clip_id') if 'clip_id' in U.columns else U
idx = [c for c in R.index if c in U.index and U.track[c] == R.k[c]]
R = R.loc[idx]; U = U.loc[idx]; L = R.k.map(lambda k: TR[k][2]).values
for w in (0, 0.1, 0.2, 0.3, 0.5):
    fs = (1 - w) * R.fs.values + w * U.fs.values; fe = (1 - w) * R.fe.values + w * U.fe.values
    es = L * np.abs(fs - R.tfs.values); ep = L * np.abs((fe - fs) - (R.tfe - R.tfs).values)
    print('w %.1f ss %.4f sn %.4f' % (w, np.maximum(0, 1 - es / 100).mean(), np.maximum(0, 1 - ep / 60).mean()))
