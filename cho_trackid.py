"""CHO: which-unseen-circuit assignment. Per-clip heading-cost argmin vs. link-graph label propagation
(each clip's score = own cost-rank evidence + neighbours'), oracle-free (links built across all CHO clips)."""
import os, glob, numpy as np, pandas as pd, unicodedata
from scipy.sparse import coo_matrix
import unseen_graph as UG, consensus as CS
from joblib import Parallel, delayed
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
HC = ['2025_british', '2025_canadian', '2025_hungarian', '2025_spanish']
z = np.load('/Volumes/T9/f1-work/cho/knn_cho.npz')
tid, tc, hq = z['tid'], z['tc'], z['hq']
st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc); qcl = clg[hq]; qfi = hq - st[qcl]
mo = np.load('/Volumes/T9/f1-work/cho/hyb_cho.npy', allow_pickle=True).item()
clips = sorted(set(qcl)); n_of = pd.Series(qfi).groupby(qcl).max() + 1
lab = np.array([t.track[tid[c]] for c in clips])


def costs(c):
    d, th = UG.clip_series(mo[tid[c]], int(n_of[c]))
    return [np.nanmin(CS.cost_curve(k, d, th, 1.0)) for k in HC]
C = np.array(Parallel(n_jobs=4)(delayed(costs)(c) for c in clips))
print('per-clip argmin acc %.3f' % (np.array(HC)[C.argmin(1)] == lab).mean())
L = UG.links(qcl, qfi, z['vvI'], z['vvS'].astype(np.float32), th=0.93)
idx = {c: i for i, c in enumerate(clips)}
P = L.groupby(['ca', 'cb']).size().reset_index()
a = P.ca.map(idx).values; b = P.cb.map(idx).values; w = np.sqrt(P[0].values.astype(float))
n = len(clips); A = coo_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), shape=(n, n)).tocsr()
print('cross-circuit link pairs: %.4f' % (lab[a] != lab[b]).mean())
# evidence: softmax over negative costs
for tau in (0.01, 0.03, 0.1):
    E = np.exp(-(C - C.min(1, keepdims=True)) / tau); E /= E.sum(1, keepdims=True)
    Pp = E.copy()
    for it in range(10):
        Pp = 0.5 * E + 0.5 * (A @ Pp) / np.maximum(A.sum(1).A, 1e-9) * (A.sum(1).A > 0) + 0.5 * E * (A.sum(1).A == 0)
        Pp /= Pp.sum(1, keepdims=True)
    print('tau', tau, 'propagated acc %.3f' % (np.array(HC)[Pp.argmax(1)] == lab).mean())
# component vote
from scipy.sparse.csgraph import connected_components
nc, comp = connected_components(A, directed=False)
cv = np.zeros_like(C)
for k in range(nc):
    m = comp == k; cv[m] = np.log(C[m]).mean(0)
print('component mean-log-cost acc %.3f (components %d)' % ((np.array(HC)[cv.argmin(1)] == lab).mean(), nc))
