"""track from A; on seen clips where B agrees on track: average placements if close, else lower heading cost.
usage: hybrid.py A.pkl B.pkl out.pkl"""
import sys
import headcost as H
from fuse import *
A = pd.read_pickle(sys.argv[1]).set_index('clip_id'); B = pd.read_pickle(sys.argv[2]).set_index('clip_id').loc[A.index]
O = A.copy(); na = nb = nav = 0
for c in A.index:
    a, b = A.loc[c], B.loc[c]
    if a.track in UNSEEN or a.track != b.track: continue
    L = TR[a.track][2]
    if abs(a.fs - b.fs) * L < 20:
        O.at[c, 'fs'] = (a.fs + b.fs) / 2; O.at[c, 'fe'] = (a.fe + b.fe) / 2; O.at[c, 'fts'] = (np.asarray(a.fts) + np.asarray(b.fts)) / 2; nav += 1
    elif H.cost(dict(b, clip_id=c)) < H.cost(dict(a, clip_id=c)):
        O.at[c, 'fs'] = b.fs; O.at[c, 'fe'] = b.fe; O.at[c, 'fts'] = b.fts; nb += 1
    else:
        na += 1
print('averaged', nav, 'took B', nb, 'kept A', na)
O.reset_index().to_pickle(sys.argv[3])
