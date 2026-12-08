"""Cluster-level track decision for unseen-track clusters.
usage: cluster_fix.py base.pkl out.pkl [vo file]"""
import sys
from fuse import *

base = pd.read_pickle(sys.argv[1]); out = sys.argv[2]
vo = np.load(sys.argv[3] if len(sys.argv) > 3 else 'vo_validation.npy', allow_pickle=True).item()
SEENFIX = len(sys.argv) > 4 and sys.argv[4] == 'seenfix'
zv = np.load('knn_vv.npz'); vid = zv['vid']
import os; lab = np.load(os.environ.get('CLUS', 'clusters.npy'))
B = base.set_index('clip_id').loc[vid].reset_index(); B['lab'] = lab; B['src'] = 'D'
sz = np.bincount(lab)
rows = B.to_dict('records')
nfix = 0
for c in np.where(sz >= 5)[0]:
    idx = np.where(lab == c)[0]
    tr = B.track.values[idx]
    if np.isin(tr, UNSEEN).mean() < 0.5:
        if SEENFIX:
            vc_ = pd.Series(tr).value_counts(); k = vc_.index[0]
            if vc_.iloc[0] / len(idx) < 0.6: continue
            for i in idx:
                if rows[i]['track'] != k:
                    r = B.iloc[i]; s = vo_solve(vo[r.clip_id], r['T'], tracks=[k]); nfix += 1
                    rows[i].update(track=k, fs=s['fs'], fe=s['fe'], fts=s['fts'], src='C')
        continue
    C = np.zeros((len(idx), 3)); sols = {}
    for j, i in enumerate(idx):
        r = B.iloc[i]; m = vo[r.clip_id]
        for kk, k in enumerate(UNSEEN):
            s = vo_solve(m, r['T'], tracks=[k]); C[j, kk] = s['cost']; sols[(i, k)] = s
    sc = np.log(C + 1e-6).sum(0)
    k = UNSEEN[int(sc.argmin())]
    print(c, len(idx), dict(pd.Series(tr).value_counts().head(3)), '->', k, np.round(sc - sc.min(), 1), flush=True)
    for i in idx:
        s = sols[(i, k)]
        if rows[i]['track'] != k:
            nfix += 1
            rows[i].update(track=k, fs=s['fs'], fe=s['fe'], fts=s['fts'], src='C')
        else:
            rows[i]['src'] = 'D'
O = pd.DataFrame(rows)
print('changed', nfix); print(O.track.value_counts().to_dict())
O.drop(columns=['lab']).to_pickle(out)
