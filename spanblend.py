"""seen-track clips: span = 0.44*prop + 0.22*raw VO + 0.34*fuse-stage span (weights from sim CV).
usage: spanblend.py prop.pkl fuse.pkl out.pkl"""
import sys
from fuse import *
R = pd.read_pickle(sys.argv[1]).copy(); Fz = pd.read_pickle(sys.argv[2]).set_index('clip_id')
vo = np.load('vo_validation.npy', allow_pickle=True).item()
n = 0
for i, r in R.iterrows():
    if r.track in UNSEEN or Fz.loc[r.clip_id].track != r.track: continue
    L = TR[r.track][2]; m = vo[r.clip_id]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
    raw = d[-1] + (d[-1] - d[-2]) / 0.1 * max(r['T'] - 0.1 * (len(d) - 1), 0)
    f = Fz.loc[r.clip_id]
    sp = 0.441 * (r.fe - r.fs) * L + 0.223 * raw + 0.343 * (f.fe - f.fs) * L
    R.at[i, 'fe'] = r.fs + sp / L; n += 1
print('blended', n); R.to_pickle(sys.argv[3])
