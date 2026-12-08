"""Circuit choice per link component by JOINT placement: place the whole component on each unseen circuit with
the consensus method, sum each clip's heading cost at its placed start, pick the lowest. Run on CHO (truth known,
4 circuits) to measure accuracy, and on val to list components whose label would change.
usage: comp_joint.py cho|val"""
import sys, os, json, glob, numpy as np, pandas as pd, unicodedata
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import unseen_graph as UG, consensus as CS
from fuse import UNSEEN
mode = sys.argv[1]
if mode == 'cho':
    t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
    z = np.load('/Volumes/T9/f1-work/cho/knn_cho.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
    cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)]); qcl = cl[hq]; qfi = hq - st[qcl]
    I, S = z['vvI'][:, :5], z['vvS'][:, :5].astype(np.float32)
    mo = np.load('/Volumes/T9/f1-work/cho/hyb2_cho_1.0.npy', allow_pickle=True).item()
    name = lambda ci: tid[ci]; CIRC = ['2025_british', '2025_canadian', '2025_hungarian', '2025_spanish']
    clips = sorted(set(qcl)); lab = {ci: t.track[tid[ci]] for ci in clips}
else:
    sub = pd.read_csv(sys.argv[2]).set_index('clip_id')
    zv = np.load('knn_vv.npz', mmap_mode='r'); vid, vc = zv['vid'], zv['vc']
    qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - st[qcl]
    trk = sub.loc[vid].track.to_numpy(dtype=object); uns = np.isin(trk, list(UNSEEN))
    I = np.asarray(zv['I'][:, :5]); S = np.asarray(zv['S'][:, :5]).astype(np.float32); S[~uns[qcl]] = 0
    mo = np.load(sys.argv[3], allow_pickle=True).item(); name = lambda ci: vid[ci]; CIRC = list(UNSEEN)
    clips = list(np.where(uns)[0]); lab = {ci: trk[ci] for ci in clips}
L = UG.links(qcl, qfi, I, S, th=0.93); cs = set(clips)
L = L[L.ca.isin(cs) & L.cb.isin(cs)]
n_of = pd.Series(qfi).groupby(qcl).max() + 1
D, TH = {}, {}
for ci in clips: D[ci], TH[ci] = UG.clip_series(mo[name(ci)], int(n_of[ci]))
P0 = L.groupby(['ca', 'cb']).size().reset_index(); idx = {c: i for i, c in enumerate(clips)}
G = coo_matrix((np.ones(len(P0)), (P0.ca.map(idx), P0.cb.map(idx))), shape=(len(clips), len(clips)))
nc, comp = connected_components(G, directed=False)
rows = []
for k_ in range(nc):
    mem = [clips[i] for i in np.where(comp == k_)[0]]
    if len(mem) < 2: continue
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]; P = CS.pair_offsets(Lk, D, 1.0)
    tot = {}
    for k in CIRC:
        C = {c: CS.cost_curve(k, D[c], TH[c], 1.0) for c in mem}
        best, _ = CS.consensus(C, P, tau=0.02, cap=4.0, rounds=2)
        tot[k] = np.mean([np.log(C[c][int(best[c] / CS.STEP)] + 1e-4) for c in mem])
    o = sorted(tot, key=tot.get)
    cur = pd.Series([lab[c] for c in mem]).value_counts().index[0]
    rows.append(dict(comp=k_, n=len(mem), cur=cur, joint=o[0], margin=tot[o[1]] - tot[o[0]], members=mem))
R = pd.DataFrame(rows)
if mode == 'cho':
    acc_j = np.average(R.joint == R.cur, weights=R.n)  # in CHO 'cur' = true majority label
    print('CHO joint-placement circuit accuracy (clip-weighted, comps>=2): %.4f over %d clips' % (acc_j, R.n.sum()))
    print('wrong comps:', R[R.joint != R.cur][['n', 'cur', 'joint', 'margin']].to_string())
else:
    D_ = R[R.joint != R.cur]
    print('val comps', len(R), 'clips', R.n.sum(), '| would change:', len(D_), 'comps,', D_.n.sum(), 'clips')
    print(D_[['n', 'cur', 'joint', 'margin']].sort_values('n', ascending=False).head(20).round(3).to_string())
    R.to_pickle('/Volumes/T9/f1-work/cho/val_compjoint.pkl')
