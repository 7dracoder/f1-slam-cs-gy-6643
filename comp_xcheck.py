"""Independent check of the joint-placement relabels: for clips of each disputed component, vote with frame-level
val-val neighbours (emb2 and place-model emb3, top-10) that belong to OTHER components (labels outside the dispute).
First calibrates on CHO: neighbour-vote accuracy for clips, using the same rule."""
import numpy as np, pandas as pd
from fuse import UNSEEN
R = pd.read_pickle('/Volumes/T9/f1-work/cho/val_compjoint.pkl')
sub = pd.read_csv('sub_A8.csv').set_index('clip_id')
for f in ('knn_vv', '/Volumes/T9/f1-work/knn3_vv'):
    zv = np.load(f + '.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']
    qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)])
    I = np.asarray(zv['I'][:, :10]); S = np.asarray(zv['S'][:, :10]).astype(np.float32)
    trk = sub.loc[vid].track.to_numpy(dtype=object)
    comp_of = {}
    for _, r in R.iterrows():
        for c in r.members: comp_of[c] = r.comp
    disputed = R[R.joint != R.cur]
    print(f.split('/')[-1])
    for _, r in disputed.iterrows():
        votes = {}
        for c in r.members:
            rr = np.arange(st[c], st[c + 1]); nb = qcl[I[rr]].ravel(); s = S[rr].ravel()
            ok = (s > 0.9) & np.array([comp_of.get(x, -1) != r.comp for x in nb]) & np.isin(trk[nb], list(UNSEEN))
            for x in trk[nb[ok]]: votes[x] = votes.get(x, 0) + 1
        print('  comp %d n %d cur %s joint %s | outside-neighbour votes %s' % (r.comp, r.n, r.cur, r.joint, votes))
