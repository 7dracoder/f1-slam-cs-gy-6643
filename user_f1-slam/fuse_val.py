import sys
from fuse import *

R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]
vo = np.load('vo_validation.npy', allow_pickle=True).item()
rows = []
for _, r in R.iterrows():
    m = vo[r.clip_id]; T = r['T']
    D = vo_solve(m, T, k=r.track, fs=r.fs); U = vo_solve(m, T, tracks=UNSEEN)
    if U['cost'] < D['cost']:
        rows.append(dict(clip_id=r.clip_id, track=U['track'], fs=U['fs'], fe=U['fe'], fts=U['fts'], src='U', cs=D['cost'], cu=U['cost'], q=r.q))
    else:
        span = r.fe - r.fs
        rows.append(dict(clip_id=r.clip_id, track=r.track, fs=D['fs'], fe=D['fs'] + span, fts=D['fts'], src='D', cs=D['cost'], cu=U['cost'], q=r.q))
O = pd.DataFrame(rows); O['T'] = R['T'].values
print(O.src.value_counts().to_dict()); print(O.groupby('track').size().to_string())
O.to_pickle(out)
