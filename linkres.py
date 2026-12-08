"""Label-free placement quality per circuit: median |pos_a(i) - pos_b(j)| over frame links after placement,
using the hybrid (audio) distances. usage: linkres.py cho|val"""
import sys, json, glob, numpy as np, pandas as pd, unicodedata
from metric import TR
import unseen_graph as UG
from fuse import UNSEEN
mode = sys.argv[1]
if mode == 'cho':
    R = pd.read_pickle('/Volumes/T9/f1-work/cho/cho3h.pkl').set_index('clip_id')
    z = np.load('/Volumes/T9/f1-work/cho/knn_cho.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
    st = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc); qcl = clg[hq]; qfi = hq - st[qcl]
    I, S = z['vvI'][:, :5], z['vvS'][:, :5].astype(np.float32)
    mo = np.load('/Volumes/T9/f1-work/cho/hyb_cho_ens.npy', allow_pickle=True).item()
    name = lambda ci: tid[ci]
    pos0 = {c: (r.s0, r.k) for c, r in R.iterrows()}
    print(R.groupby('k').es.median().round(2).to_dict())
else:
    sub = pd.read_csv(sys.argv[2]).set_index('clip_id'); dur = json.load(open('durations.json'))
    zv = np.load('knn_vv.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']
    qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - st[qcl]
    trk = sub.loc[vid].track.values; uns = np.isin(trk, list(UNSEEN))
    I = np.asarray(zv['I'][:, :5]); S = np.asarray(zv['S'][:, :5]).astype(np.float32); S[~uns[qcl]] = 0
    mo = np.load(sys.argv[3], allow_pickle=True).item()
    name = lambda ci: vid[ci]
    pos0 = {c: (sub.fraction_start[c] * TR[sub.track[c]][2], sub.track[c]) for c in vid[uns]}
L = UG.links(qcl, qfi, I, S, th=0.93)
L = L[[name(a) in pos0 and name(b) in pos0 and pos0[name(a)][1] == pos0[name(b)][1] for a, b in zip(L.ca, L.cb)]]
n_of = pd.Series(qfi).groupby(qcl).max() + 1
D = {ci: UG.clip_series(mo[name(ci)], int(n_of[ci]))[0] for ci in set(L.ca) | set(L.cb)}
e = np.array([abs(pos0[name(a)][0] + D[a][i] - pos0[name(b)][0] - D[b][j]) for a, b, i, j in zip(L.ca, L.cb, L.fa, L.fb)])
k = np.array([pos0[name(a)][1] for a in L.ca])
print(pd.Series(e).groupby(k).agg(['median', lambda x: (x > 25).mean(), 'size']).round(3))
