"""Score the user's sim placement files against truth on seen clips, next to lfit on the same clips."""
import json, glob, numpy as np, pandas as pd, unicodedata
from metric import TR
E = '/Volumes/T9/f1-work/experiments/'
ho = json.load(open(E + 'heldout-clips.json'))
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
mine = set(t.sample(1500, random_state=1).index) if False else None
ho1 = set(pd.read_csv('train.csv').clip_id.sample(1500, random_state=1))
print('user heldout', len(ho), 'overlap with mine', len(set(ho) & ho1))
O = pd.read_pickle('sim_lfit.pkl').set_index('clip_id')
HID = {'2025_british', '2025_hungarian', '2025_spanish'}
def sc(fs, fe, idx):
    tr = t.loc[idx]; L = tr.track.map(lambda k: TR[k][2]).values
    es = np.abs(fs - tr.fraction_start.values) * L; ep = np.abs((fe - fs) - (tr.fraction_end - tr.fraction_start).values) * L
    return np.maximum(0, 1 - es / 100).mean(), np.maximum(0, 1 - ep / 60).mean()
for f in sorted(glob.glob(E + '*sim*.pkl')) + ['sim_R3.pkl']:
    try:
        R = pd.read_pickle(f)
        if 'clip_id' in R.columns: R = R.set_index('clip_id')
        if 'fs' not in R.columns: print(f, 'cols', list(R.columns)[:8]); continue
        idx = [c for c in O.index if c in R.index and R.track[c] == t.track[c]]
        a = sc(R.loc[idx].fs.values, R.loc[idx].fe.values, idx); b = sc(O.loc[idx].fs.values, O.loc[idx].fe.values, idx)
        print(f.split('/')[-1], 'n', len(idx), 'theirs ss %.4f sn %.4f | lfit ss %.4f sn %.4f' % (a + b))
    except Exception as ex:
        print(f, 'ERR', ex)
