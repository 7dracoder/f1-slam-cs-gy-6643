import sys
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.95
MINC = int(sys.argv[2]) if len(sys.argv) > 2 else 3
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
fclip = np.repeat(np.arange(len(vid)), vc)
I, S = zv['I'][:, :10], zv['S'][:, :10].astype(np.float32)
a = np.repeat(fclip, 10); b = fclip[I.ravel()]; m = S.ravel() > TH
A = coo_matrix((np.ones(m.sum()), (a[m], b[m])), shape=(len(vid),) * 2).tocsr()
A = A + A.T; A.data = (A.data >= MINC).astype(float); A.eliminate_zeros()
n, lab = connected_components(A, directed=False)
sz = np.bincount(lab)
print('components', n, 'sizes top', np.sort(sz)[::-1][:30], 'singletons', (sz == 1).sum())
P = pd.read_pickle(sys.argv[3]) if len(sys.argv) > 3 else pd.read_pickle('val_p1.pkl')
P = P.set_index('clip_id').loc[vid]
df = pd.DataFrame(dict(lab=lab, track=P.track.values))
big = np.argsort(sz)[::-1][:30]
for c in big:
    vcnt = df.track[df.lab == c].value_counts()
    print(c, sz[c], vcnt.head(3).to_dict())
np.save('clusters.npy', lab)
