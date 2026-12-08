"""group unseen clips by scene look (k-means on clip-mean frozen DINOv2 features), compare with current track labels.
usage: unseen_km.py base.pkl [K]"""
import sys, glob
import numpy as np, pandas as pd
from fuse import UNSEEN
K = int(sys.argv[2]) if len(sys.argv) > 2 else 3
R = pd.read_pickle(sys.argv[1]).set_index('clip_id')
U = set(R.index[R.track.isin(UNSEEN)])
X, ids = [], []
for f in sorted(glob.glob('emb2_val/*.npz')):
    z = np.load(f); st = np.concatenate([[0], np.cumsum(z['counts'])])
    for i, c in enumerate(z['ids']):
        if c in U:
            e = z['emb'][st[i]:st[i + 1]].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True)
            X.append(e.mean(0)); ids.append(c)
X = np.array(X); X /= np.linalg.norm(X, axis=1, keepdims=True)
from sklearn.cluster import KMeans
lab = KMeans(K, n_init=10, random_state=0).fit_predict(X)
print(pd.crosstab(lab, R.loc[ids].track.values))
np.save('unseen_km.npy', dict(zip(ids, lab)), allow_pickle=True)
