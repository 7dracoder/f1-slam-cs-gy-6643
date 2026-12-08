"""Seen clips: blend start/end with the user's flow-fusion file (weight W, sim: w 0.2 gives ss +.0007 sn +.003),
only where the two starts agree within 20 m (disputes are left to A8's choice).
usage: ens_seen.py ours.csv theirs.csv out.csv [W]"""
import sys, numpy as np, pandas as pd
from metric import TR
from fuse import UNSEEN
a = pd.read_csv(sys.argv[1]).set_index('clip_id'); b = pd.read_csv(sys.argv[2]).set_index('clip_id').loc[a.index]; w = float(sys.argv[4]) if len(sys.argv) > 4 else 0.2
L = a.track.map(lambda k: TR[k][2])
m = (~a.track.isin(UNSEEN)) & (a.track == b.track) & ((a.fraction_start - b.fraction_start).abs() * L < 20)
for col in ('fraction_start', 'fraction_end'):
    a.loc[m, col] = (1 - w) * a.loc[m, col] + w * b.loc[m, col]
a['fraction_end'] = np.maximum(a.fraction_end, a.fraction_start)
print('blended', m.sum())
a.reset_index()[pd.read_csv('sample_submission.csv').columns].to_csv(sys.argv[3], index=False)
