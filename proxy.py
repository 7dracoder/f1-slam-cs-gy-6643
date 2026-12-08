import sys
from fuse import *

vo = np.load('vo_validation.npy', allow_pickle=True).item()
for f in sys.argv[1:]:
    R = pd.read_pickle(f)
    a = []
    for _, r in R.iterrows():
        P = map_xy(r.track, np.clip(r.fts, 0, 1)); V = vo_path(vo[r.clip_id], r['T'])
        a.append(s_path(P, V))
    a = np.array(a)
    print(f, 'agree', a.mean().round(4), 'p<0.5', (a < 0.5).mean().round(4))
