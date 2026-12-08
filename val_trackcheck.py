"""Track-id sanity on validation: kNN vote purity per clip vs assigned label, and heading-match cost of
unseen-labelled clips on each unseen circuit (audio-hybrid motion)."""
import sys, numpy as np, pandas as pd
from fuse import UNSEEN
import unseen_graph as UG, consensus as CS
from joblib import Parallel, delayed
meta = np.load('pairmeta.npy', allow_pickle=True).item(); TRK = meta['trk']
sub = pd.read_csv(sys.argv[1]).set_index('clip_id')
z = np.load('knn_v1.npz', mmap_mode='r'); tid, tc, vid, vc = z['tid'], z['tc'], z['vid'], z['vc']
Tg = np.repeat(np.array([TRK[c] for c in tid]), tc)
I = np.asarray(z['vI'][:, :8]); S = np.asarray(z['vS'][:, :8]).astype(np.float32)
cl = np.repeat(np.arange(len(vid)), vc)
lab = sub.loc[vid].track.values
top = pd.Series(S[:, 0]).groupby(cl).mean().values
votes = pd.DataFrame(dict(c=np.repeat(cl, 8), k=Tg[I].ravel()))
vc_ = votes.groupby('c').k.agg(lambda x: x.value_counts().index[0]); pur = votes.groupby('c').k.agg(lambda x: x.value_counts().iloc[0] / len(x))
R = pd.DataFrame(dict(lab=lab, uns=np.isin(lab, list(UNSEEN)), top=top, pur=pur.values, vote=vc_.values))
print(R.groupby('uns')[['top', 'pur']].describe().round(3).T.to_string())
seen = R[~R.uns]
print('seen-labelled: label==vote %.4f ; purity<0.6: %d ; top<0.88: %d' % ((seen.lab == seen.vote).mean(), (seen.pur < 0.6).sum(), (seen.top < 0.88).sum()))
uns = R[R.uns]
print('unseen-labelled with purity>0.9: %d (top>0.93: %d)' % ((uns.pur > 0.9).sum(), ((uns.pur > 0.9) & (uns.top > 0.93)).sum()))
mo = np.load(sys.argv[2], allow_pickle=True).item()
idx = np.where(R.uns)[0]


def costs(ci):
    d, th = UG.clip_series(mo[vid[ci]], int(vc[ci]))
    return [np.nanmin(CS.cost_curve(k, d, th, 1.0)) for k in UNSEEN]
C = np.array(Parallel(n_jobs=4)(delayed(costs)(ci) for ci in idx))
best = np.array(UNSEEN)[C.argmin(1)]
agree = best == lab[idx]
print('unseen-labelled: best-cost circuit == label %.3f' % agree.mean())
print(pd.crosstab(lab[idx], best))
np.save('/Volumes/T9/f1-work/cho/val_unseen_costs.npy', dict(idx=idx, C=C), allow_pickle=True)
