import sys
from fuse import *

R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; QT = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
vo = np.load('vo_validation.npy', allow_pickle=True).item()
rows = []
for _, r in R.iterrows():
    m = vo[r.clip_id]; T = r['T']
    if r.q >= QT:
        D = vo_solve(m, T, k=r.track, fs=r.fs)
        rows.append(dict(clip_id=r.clip_id, track=r.track, fs=D['fs'], fe=D['fs'] + (r.fe - r.fs), fts=D['fts'], src='D', q=r.q))
    else:
        G = vo_solve(m, T, tracks=[r.track] + UNSEEN)
        rows.append(dict(clip_id=r.clip_id, track=G['track'], fs=G['fs'], fe=G['fe'], fts=G['fts'],
                         src='G_seen' if G['track'] == r.track else 'G_unseen', q=r.q))
O = pd.DataFrame(rows); O['T'] = R['T'].values
print(O.src.value_counts().to_dict()); print(O[O.src == 'G_unseen'].track.value_counts().to_dict())
O.to_pickle(out)
