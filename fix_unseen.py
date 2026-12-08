"""clips the place-rec embedding (e3) cannot match (clip median top1 sim < TH) are on unseen circuits.
usage: fix_unseen.py in.pkl out.pkl [TH]"""
import sys
from fuse import *
R = pd.read_pickle(sys.argv[1]).copy(); TH = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
sim = np.load('e3_clipsim.npy', allow_pickle=True).item()
vo = np.load('vo_validation.npy', allow_pickle=True).item()
n = 0
for i, r in R.iterrows():
    if sim[r.clip_id] < TH and r.track not in UNSEEN:
        G = vo_solve(vo[r.clip_id], r['T'], tracks=UNSEEN)
        R.at[i, 'track'] = G['track']; R.at[i, 'fs'] = G['fs']; R.at[i, 'fe'] = G['fe']; R.at[i, 'fts'] = G['fts']; n += 1
print('moved to unseen', n); R.to_pickle(sys.argv[2])
