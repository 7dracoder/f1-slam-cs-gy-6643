"""post-propagation: local VO refine (+-WIN m) and VO span for unseen-track clips.
usage: refine_unseen.py in.pkl out.pkl [vo file] [win]"""
import sys
from fuse import *

R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]
vo = np.load(sys.argv[3] if len(sys.argv) > 3 else 'vo_validation.npy', allow_pickle=True).item()
WIN = float(sys.argv[4]) if len(sys.argv) > 4 else 60
R = R.copy(); n = 0
for i, r in R.iterrows():
    if r.track in UNSEEN:
        D = vo_solve(vo[r.clip_id], r['T'], k=r.track, fs=r.fs, win=WIN)
        R.at[i, 'fts'] = D['fts']; R.at[i, 'fe'] = D['fe']; R.at[i, 'fs'] = D['fs']; n += 1
print('refined', n)
R.to_pickle(out)
