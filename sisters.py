"""Find train clips cut from the SAME lap as a validation (or sim holdout) clip: many frames whose nearest train
frames are near-identical (sim > TH) and come from one train clip with a constant frame offset.
usage: sisters.py val|sim  -> /Volumes/T9/f1-work/cho/sisters_{mode}.pkl (query, train clip, offset, n, sim)
In sim mode the truth (samelap.npy) gives precision/recall."""
import sys, os, numpy as np, pandas as pd
mode = sys.argv[1]; TH = float(os.environ.get('TH', 0.97)); MINN = int(os.environ.get('MINN', 8))
F = ['knn_v1', '/Volumes/T9/f1-work/knn3_v1', '/Volumes/T9/f1-work/knn5_v1']
rows = []
for f in F:
    z = np.load(f + '.npz', mmap_mode='r'); tid, tc = z['tid'], z['tc']; cl = np.repeat(np.arange(len(tid)), tc); st = np.concatenate([[0], np.cumsum(tc)])
    if mode == 'val':
        vid, vc = z['vid'], z['vc']; I = np.asarray(z['vI'][:, :5]); S = np.asarray(z['vS'][:, :5]).astype(np.float32)
        qcl = np.repeat(np.arange(len(vid)), vc); qst = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - qst[qcl]; qname = vid
    else:
        hq = np.asarray(z['hq']); I = np.asarray(z['hI'][:, :5]); S = np.asarray(z['hS'][:, :5]).astype(np.float32)
        qcl = cl[hq]; qfi = hq - st[qcl]; qname = tid
    a = np.repeat(np.arange(len(qcl)), 5); b = I.ravel(); s = S.ravel(); ok = s > TH
    a, b, s = a[ok], b[ok], s[ok]
    df = pd.DataFrame(dict(q=qcl[a], t=cl[b], off=(b - st[cl[b]]) - qfi[a], s=s, src=f))
    rows.append(df)
D = pd.concat(rows)
if mode == 'sim': D = D[D.q != D.t]
g = D.groupby(['q', 't', 'off']).agg(n=('s', 'size'), s=('s', 'mean')).reset_index()
# merge neighbouring offsets (frame grid jitter)
g = g.sort_values('n', ascending=False).drop_duplicates(['q', 't'])
g = g[g.n >= MINN]
z0 = np.load(F[0] + '.npz', mmap_mode='r'); tid = z0['tid']
qn = z0['vid'] if mode == 'val' else tid
g['query'] = qn[g.q.values]; g['train'] = tid[g.t.values]
g.to_pickle(f'/Volumes/T9/f1-work/cho/sisters_{mode}.pkl')
print('pairs', len(g), 'queries with a sister', g['query'].nunique())
if mode == 'sim':
    SL = np.load('/Volumes/T9/f1-work/cho/samelap.npy', allow_pickle=True).item()
    prec = np.mean([t in SL.get(q, set()) for q, t in zip(g['query'], g['train'])])
    have = sum(1 for q in SL if SL[q]); found = g[[t in SL.get(q, set()) for q, t in zip(g['query'], g['train'])]]['query'].nunique()
    print('precision %.3f ; holdout clips with sisters %d, found %d' % (prec, have, found))
