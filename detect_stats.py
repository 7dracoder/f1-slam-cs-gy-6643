"""Unseen detection signal: per-clip retrieval stats against the train DB, held-out circuits (CHO) vs seen holdout clips."""
import numpy as np, pandas as pd, unicodedata
meta = np.load('pairmeta.npy', allow_pickle=True).item(); TRK = meta['TRK'] if 'TRK' in meta else meta['trk']


def stats(path, qset=None):
    z = np.load(path); tid, tc, hq = z['tid'], z['tc'], z['hq']
    st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc); qcl = clg[hq]
    S = z['hS'][:, :8].astype(np.float32); I = z['hI'][:, :8]
    tg = np.array([TRK[c] for c in tid])[clg]
    top = S[:, 0]
    # vote purity: fraction of top-8 neighbours on the clip's majority circuit
    df = pd.DataFrame(dict(c=qcl, s=top))
    vt = pd.DataFrame(dict(c=np.repeat(qcl, 8), k=tg[I].ravel()))
    pur = vt.groupby('c').k.agg(lambda x: x.value_counts().iloc[0] / len(x))
    out = df.groupby('c').s.agg(['mean', 'median']).join(pur.rename('purity'))
    out['track'] = [TRK[tid[c]] for c in out.index]
    return out


A = stats('/Volumes/T9/f1-work/cho/knn_cho.npz'); B = stats('knn_sim2.npz')
B = B[~B.track.isin(['2025_british', '2025_hungarian', '2025_spanish', '2025_canadian'])]
for nm, X in (('heldout', A), ('seen', B)):
    print(nm, len(X), X[['mean', 'purity']].quantile([.05, .25, .5, .75, .95]).round(3).to_dict())
from sklearn.metrics import roc_auc_score
y = np.r_[np.ones(len(A)), np.zeros(len(B))]
for f in ('mean', 'median', 'purity'):
    print(f, 'AUC', roc_auc_score(y, -np.r_[A[f], B[f]]).round(4))
