import sys
import mrf
from mrf import *
R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
vo = np.load('vo_validation.npy', allow_pickle=True).item()
Ri = R.set_index('clip_id').loc[vid]
sol = mrf.solve(vid, vc, zv['I'], zv['S'], vo, Ri.track.values, Ri['T'].values, UNSEEN)
O = R.copy(); dif = []
for i, r in O.iterrows():
    if r.clip_id in sol:
        k, fs, fe, fts = sol[r.clip_id]; L = TR[k][2]; dif.append(abs(fs - r.fs) * L)
        O.at[i, 'fs'] = fs; O.at[i, 'fe'] = fe; O.at[i, 'fts'] = fts
dif = np.array(dif)
print('moved', len(dif), 'median shift m', np.median(dif).round(1), 'p<20', (dif < 20).mean().round(3), 'p>100', (dif > 100).mean().round(3))
O.to_pickle(out)
