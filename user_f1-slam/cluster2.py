"""clusters from offset-consistent clip links (livery-only matches give inconsistent offsets)"""
import sys
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.93
MINL = int(sys.argv[2]) if len(sys.argv) > 2 else 3
vo = np.load('vo_validation.npy', allow_pickle=True).item()
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
fclip = np.repeat(np.arange(len(vid)), vc)
fD = np.concatenate([np.concatenate([[0], np.cumsum(np.hypot(vo[c][:, 0], vo[c][:, 1]))])[:n] for c, n in zip(vid, vc)])
I, S = zv['I'][:, :10], zv['S'][:, :10].astype(np.float32)
fa = np.repeat(np.arange(len(fclip)), 10); fb = I.ravel(); m = S.ravel() > TH
fa, fb = fa[m], fb[m]
df = pd.DataFrame(dict(a=fclip[fa], b=fclip[fb], o=fD[fb] - fD[fa]))
df = df[df.a != df.b]
df['ob'] = np.round(df.o / 5)  # 5 m bins
cnt = df.groupby(['a', 'b', 'ob']).size().reset_index(name='n')
tot = df.groupby(['a', 'b']).size().rename('t')
best = cnt.sort_values('n').groupby(['a', 'b']).tail(1).set_index(['a', 'b']).join(tot)
# allow neighbouring bin
best = best[(best.n >= MINL) & (best.n / best.t >= 0.5)].reset_index()
A = coo_matrix((np.ones(len(best)), (best.a, best.b)), shape=(len(vid),) * 2)
n, lab = connected_components(A, directed=False)
sz = np.bincount(lab)
print('links', len(best), 'components', n, 'top', np.sort(sz)[::-1][:20], 'singletons', (sz == 1).sum())
P = pd.read_pickle('val_bc1p.pkl').set_index('clip_id').loc[vid]
pur = []
for c in np.argsort(sz)[::-1][:40]:
    v = P.track.values[lab == c]; pur.append(pd.Series(v).value_counts().iloc[0] / len(v))
print('purity of top40 (vs bc1p tracks)', np.round(pur, 2))
np.save('clusters2.npy', lab)
