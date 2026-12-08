"""Validation unseen clips: link components (CHO: links never cross circuits) vs current circuit labels."""
import sys, numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from fuse import UNSEEN
import unseen_graph as UG
sub = pd.read_csv(sys.argv[1]).set_index('clip_id')
zv = np.load('knn_vv.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']
qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - st[qcl]
trk = sub.loc[vid].track.values; uns = np.isin(trk, list(UNSEEN))
I = np.asarray(zv['I'][:, :5]); S = np.asarray(zv['S'][:, :5]).astype(np.float32); S[~uns[qcl]] = 0
L = UG.links(qcl, qfi, I, S, th=float(sys.argv[2]) if len(sys.argv) > 2 else 0.93)
L = L[uns[L.ca.values] & uns[L.cb.values]]
P = L.groupby(['ca', 'cb']).size().reset_index()
print('pairs', len(P), 'cross-label pairs %.4f' % (trk[P.ca] != trk[P.cb]).mean())
n = len(vid); G = coo_matrix((np.ones(len(P)), (P.ca, P.cb)), shape=(n, n))
nc, comp = connected_components(G, directed=False)
cu = comp[uns]; tu = trk[uns]
df = pd.DataFrame(dict(c=cu, t=tu)); sz = df.c.map(df.c.value_counts())
maj = df.groupby('c').t.agg(lambda x: x.value_counts().index[0]); df['maj'] = df.c.map(maj)
big = sz >= 3
print('clips in comps>=3: %d ; label != comp majority: %d' % (big.sum(), ((df.t != df.maj) & big).sum()))
mixed = df[big].groupby('c').t.nunique(); print('mixed components', (mixed > 1).sum(), 'of', len(mixed))
print(df[big & (df.t != df.maj)].groupby(['t', 'maj']).size())
