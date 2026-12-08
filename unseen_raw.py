"""unseen-track clips: per-clip global VO match on their (cluster-chosen) track. usage: in.pkl out.pkl"""
import sys
from fuse import *
R = pd.read_pickle(sys.argv[1]).copy()
vo = np.load('vo_validation.npy', allow_pickle=True).item()
for i, r in R.iterrows():
    if r.track in UNSEEN:
        G = vo_solve(vo[r.clip_id], r['T'], tracks=[r.track])
        R.at[i, 'fs'] = G['fs']; R.at[i, 'fe'] = G['fe']; R.at[i, 'fts'] = G['fts']
R.to_pickle(sys.argv[2]); print('ok')
