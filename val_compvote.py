"""Per link-component circuit vote (mean log heading cost per circuit) vs the current label; margin report.
Same evaluation on CHO for calibration of the margin."""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fuse import UNSEEN
import unseen_graph as UG
sub = pd.read_csv('sub_A1.csv').set_index('clip_id')
zv = np.load('knn_vv.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']
qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - st[qcl]
trk = sub.loc[vid].track.values; uns = np.isin(trk, list(UNSEEN))
I = np.asarray(zv['I'][:, :5]); S = np.asarray(zv['S'][:, :5]).astype(np.float32); S[~uns[qcl]] = 0
L = UG.links(qcl, qfi, I, S, th=0.93); L = L[uns[L.ca.values] & uns[L.cb.values]]
P = L.groupby(['ca', 'cb']).size().reset_index()
n = len(vid); nc, comp = connected_components(coo_matrix((np.ones(len(P)), (P.ca, P.cb)), shape=(n, n)), directed=False)
cz = np.load('/Volumes/T9/f1-work/cho/val_unseen_costs.npy', allow_pickle=True).item()
idx, C = cz['idx'], np.log(cz['C'])
df = pd.DataFrame(C, columns=UNSEEN); df['comp'] = comp[idx]; df['lab'] = trk[idx]
g = df.groupby('comp')
M = g[UNSEEN].mean(); M['n'] = g.size(); M['lab'] = g.lab.agg(lambda x: x.value_counts().index[0])
vals = M[UNSEEN].values; o = np.sort(vals, 1)
M['vote'] = np.array(UNSEEN)[vals.argmin(1)]; M['margin'] = o[:, 1] - o[:, 0]
M['lab_minus_best'] = vals[np.arange(len(M)), [UNSEEN.index(x) for x in M.lab]] - o[:, 0]
D = M[M.vote != M.lab].sort_values('n', ascending=False)
print('components', len(M), 'disagreeing', len(D), 'clips in them', D.n.sum())
print(D[['n', 'lab', 'vote', 'margin', 'lab_minus_best']].head(20).round(3).to_string())
print('agreeing comps margin quantiles', M[M.vote == M.lab].margin.quantile([.1, .5, .9]).round(3).tolist())
