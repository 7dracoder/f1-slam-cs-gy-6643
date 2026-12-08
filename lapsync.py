"""Assemble clips of a track into one lap coordinate via val-val frame links,
then align each connected component to the map heading profile.
usage: lapsync.py base.pkl out.pkl [tracks=unseen|all] [vo file]"""
import sys
from fuse import *
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.sparse.csgraph import connected_components

base = pd.read_pickle(sys.argv[1]); out = sys.argv[2]
WHICH = sys.argv[3] if len(sys.argv) > 3 else 'unseen'
vo = np.load(sys.argv[4] if len(sys.argv) > 4 else 'vo_validation.npy', allow_pickle=True).item()
import os
SIM = float(os.environ.get('SIM', 0.95)); MINL = int(os.environ.get('MINL', 3))
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
I, S = zv['I'][:, :10], zv['S'][:, :10].astype(np.float32)
fclip = np.repeat(np.arange(len(vid)), vc); starts = np.concatenate([[0], np.cumsum(vc)])
fidx = np.arange(len(fclip)) - starts[fclip]
B = base.set_index('clip_id').loc[vid].reset_index()
trk = B.track.values
D = []; TH = []
for c, n in zip(vid, vc):
    m = vo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); P = integrate(m)
    D.append(d); TH.append(P[:, 2])
fD = np.concatenate([D[i][np.minimum(np.arange(vc[i]), len(D[i]) - 1)] for i in range(len(vid))])
tracks = UNSEEN if WHICH == 'unseen' else (sorted(set(trk)) if WHICH == 'all' else WHICH.split(','))
rows = B.to_dict('records')
for k in tracks:
    L = MAPS[k][2]
    cl = np.where(trk == k)[0]
    if len(cl) < 5: continue
    loc = -np.ones(len(vid), int); loc[cl] = np.arange(len(cl))
    fa = np.repeat(np.arange(len(fclip)), 10); fb = I.ravel(); s = S.ravel()
    ca, cb = fclip[fa], fclip[fb]
    m = (s > SIM) & (loc[ca] >= 0) & (loc[cb] >= 0)
    ca, cb = ca[m], cb[m]
    off = fD[fb[m]] - fD[fa[m]]          # s0_a - s0_b
    df = pd.DataFrame(dict(a=loc[ca], b=loc[cb], o=off))
    df = df[df.a != df.b]
    def agg(o):
        o = o.values; md = np.median(o); good = np.abs(o - md) < 5
        return pd.Series({'median': np.median(o[good]), 'size': good.sum(), 'frac': good.mean()})
    pr = df.groupby(['a', 'b']).o.apply(agg).unstack().reset_index()
    pr = pr[(pr['size'] >= MINL) & (pr['frac'] >= 0.6)]
    n = len(cl)
    A = coo_matrix((np.ones(len(pr)), (pr.a, pr.b)), shape=(n, n))
    ncomp, comp = connected_components(A, directed=False)
    s0 = np.zeros(n)
    for ci in range(ncomp):
        mem = np.where(comp == ci)[0]
        if len(mem) < 3: continue
        mi = -np.ones(n, int); mi[mem] = np.arange(len(mem))
        p = pr[(mi[pr.a] >= 0)]
        w = np.minimum(p['size'].values, 10).astype(float)
        for it in range(6):
            r = np.arange(len(p))
            M = coo_matrix((np.concatenate([w, -w, [1.0]]), (np.concatenate([r, r, [len(p)]]),
                            np.concatenate([mi[p.a], mi[p.b], [0]]))), shape=(len(p) + 1, len(mem)))
            y = np.concatenate([w * p['median'].values, [0]])
            x = lsqr(M.tocsr(), y)[0]
            res = x[mi[p.a]] - x[mi[p.b]] - p['median'].values
            w = np.minimum(p['size'].values, 10) * (np.abs(res) < (40 if it < 3 else 15))
        x = x - x.min()
        ref = np.array([rows[cl[j]]['fs'] * L for j in mem]); dif = ref - x; dif -= np.median(dif)
        print('  rel err vs base: median', np.median(np.abs(dif)).round(1), 'p<20', (np.abs(dif) < 20).mean().round(3), flush=True)
        # align component to map heading: search global offset c (mod L) and scale
        sg, mth, _, fr = MAPS[k]
        best = (1e18, 0, 1)
        for a in np.linspace(0.97, 1.03, 7):
            cs = np.arange(0, L, 2.0)
            cost = np.zeros(len(cs))
            for j in mem:
                i = cl[j]; d = D[i][::3]; th = TH[i][::3]
                pos = (cs[:, None] + a * (x[mi[j]] + d[None])) % L
                idx = (pos / DS).astype(int).clip(0, len(sg) - 1)
                rr = mth[idx] - th[None]
                # map heading is unwrapped along the lap; wrap residual
                rr = (rr - rr[:, :1] + np.pi) % (2 * np.pi) - np.pi
                cost += ((rr - rr.mean(1, keepdims=True)) ** 2).mean(1)
            j0 = cost.argmin()
            if cost[j0] < best[0]: best = (cost[j0], cs[j0], a)
        _, c0, a = best
        for j in mem:
            i = cl[j]; r = rows[i]
            st = (c0 + a * x[mi[j]]) % L
            span = (r['fe'] - r['fs']) * L
            dd = D[i]; T = r['T']; tk = np.arange(len(dd)) * 0.1
            dend = dd[-1] + (dd[-1] - dd[-2]) / 0.1 * max(T - tk[-1], 0)
            al = span / max(dend, 1)
            if st + span > L: st = L - span - 1  # clips never cross the line
            r.update(fs=s_to_frac(k, st), fe=s_to_frac(k, st + span),
                     fts=np.array([s_to_frac(k, st + al * v) for v in np.interp(TS * T, tk, dd)]), src='S')
        print(k, 'comp', ci, 'size', len(mem), 'offset', round(c0, 1), 'scale', a, 'cost/clip', round(best[0] / len(mem), 5), flush=True)
O = pd.DataFrame(rows)
print((O.src == 'S').sum(), 'clips re-placed')
O.to_pickle(out)
