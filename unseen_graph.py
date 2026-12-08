"""Unseen-circuit placement by chaining clips into one lap coordinate, then fitting the whole chain to the map.

Library used both on the circuit-held-out sim (CHO) and on validation.
  links(...)      clip-pair relations from query-query frame matches with a stable frame offset
  chain(...)      robust least squares for one offset per clip (scale fixed), per connected component
  place(...)      one global (shift, gain) per component by heading-change agreement with the map
"""
import numpy as np, pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.sparse.csgraph import connected_components
from mapmatch import MAPS, integrate


def clip_series(m, n):
    """VO cum distance and heading per frame (n frames)."""
    P = integrate(m); d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
    th = P[:, 2]
    if len(d) < n:
        k = n - len(d); d = np.concatenate([d, d[-1] + np.arange(1, k + 1) * (d[-1] - d[-2])]); th = np.concatenate([th, np.full(k, th[-1])])
    return d[:n], th[:n]


def links(qcl, qfi, I, S, th=0.93, topk=5, minm=6, maxstd=2.5):
    A, B = [], []
    for j in range(topk):
        ok = (S[:, j] > th) & (qcl[I[:, j]] != qcl)
        A.append(np.where(ok)[0]); B.append(I[ok, j])
    A = np.concatenate(A); B = np.concatenate(B)
    df = pd.DataFrame(dict(ca=qcl[A], cb=qcl[B], fa=qfi[A], fb=qfi[B], s=S[A, 0])); df['off'] = df.fb - df.fa
    st = df.groupby(['ca', 'cb']).off.agg(['size', 'median', 'std'])
    good = st[(st['size'] >= minm) & (st['std'].fillna(0) < maxstd)]
    df = df.join(good[['median']].rename(columns={'median': 'moff'}), on=['ca', 'cb'], how='inner')
    return df[(df.off - df.moff).abs() <= 3]


def chain(clips, D, L, scale=1.012, iters=6, huber=5.0):
    """clips: list of clip indices; D: dict ci->(d) cum distance; L: link frame matches restricted to clips.
    returns dict ci->offset (component-relative), dict ci->component id"""
    idx = {c: i for i, c in enumerate(clips)}
    if len(L):
        rel = scale * (np.array([D[b][j] for b, j in zip(L.cb, L.fb)]) - np.array([D[a][i] for a, i in zip(L.ca, L.fa)]))
        P = pd.DataFrame(dict(a=L.ca.map(idx).values, b=L.cb.map(idx).values, r=rel)).groupby(['a', 'b']).r.agg(['median', 'size']).reset_index()
    else:
        P = pd.DataFrame(columns=['a', 'b', 'median', 'size'])
    n = len(clips)
    a, b, r, w0 = P.a.values.astype(int), P.b.values.astype(int), P['median'].values.astype(float), np.sqrt(P['size'].values.astype(float))
    G = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    ncomp, comp = connected_components(G, directed=False)
    off = np.zeros(n); w = w0.copy()
    for _ in range(iters):
        m = len(a)
        rows = np.concatenate([np.arange(m), np.arange(m), m + np.arange(ncomp)])
        # gauge: first clip of each component fixed at 0 (soft)
        first = np.array([np.where(comp == k)[0][0] for k in range(ncomp)])
        cols = np.concatenate([a, b, first]); vals = np.concatenate([w, -w, np.full(ncomp, 1e-3)])
        A = coo_matrix((vals, (rows, cols)), shape=(m + ncomp, n)).tocsr()
        y = np.concatenate([w * r, np.zeros(ncomp)])
        off = lsqr(A, y, atol=1e-10, btol=1e-10, iter_lim=5000)[0] if m else np.zeros(n)
        res = off[a] - off[b] - r
        w = w0 * np.minimum(1, huber / np.maximum(np.abs(res), 1e-6)) * (np.abs(res) < 40)
    return {c: off[idx[c]] for c in clips}, {c: comp[idx[c]] for c in clips}, P.assign(res=off[a] - off[b] - r if len(a) else [])


def chain2p(clips, D, L, prior=0.3, rounds=3, cut=12.0, pair_cut=0.5):
    """chain2 with link pruning: drop matches with |res|>cut and clip pairs whose matches are mostly outliers,
    then rebuild components from the surviving links."""
    for _ in range(rounds):
        s, a, comp, res = chain2(clips, D, L, prior=prior)
        r = np.abs(np.array([s[x] + a[x] * D[x][i] - s[y] - a[y] * D[y][j] for x, y, i, j in zip(L.ca, L.cb, L.fa, L.fb)]))
        bad = r > cut
        pb = pd.Series(bad).groupby([L.ca.values, L.cb.values]).transform('mean').values
        keep = (~bad) & (pb < pair_cut)
        if keep.all(): break
        L = L[keep]
    s, a, comp, res = chain2(clips, D, L, prior=prior)
    return s, a, comp, res, L


def chain2(clips, D, L, prior=0.3, iters=6, huber=5.0):
    """Per-clip offset s_c and scale a_c: s_a + a_a*d_a(i) = s_b + a_b*d_b(j) for every frame match.
    Prior a_c ~ 1 with weight `prior` (per clip, in metres-equivalent). Returns s, a, comp dict."""
    idx = {c: i for i, c in enumerate(clips)}; n = len(clips)
    ia = L.ca.map(idx).values.astype(int); ib = L.cb.map(idx).values.astype(int)
    da = np.array([D[a][i] for a, i in zip(L.ca, L.fa)]); db = np.array([D[b][j] for b, j in zip(L.cb, L.fb)])
    G = coo_matrix((np.ones(len(ia)), (ia, ib)), shape=(n, n))
    ncomp, comp = connected_components(G, directed=False)
    # weight each match so that a clip pair counts like sqrt(#matches)
    pair = ia * n + ib; _, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
    w0 = 1 / np.sqrt(cnt[inv]); w = w0.copy()
    first = np.array([np.where(comp == k)[0][0] for k in range(ncomp)])
    m = len(ia); dmean = np.array([D[c][-1] for c in clips]).mean()
    for _ in range(iters):
        rows = np.concatenate([np.arange(m)] * 4 + [m + np.arange(n), m + n + np.arange(ncomp)])
        cols = np.concatenate([ia, n + ia, ib, n + ib, n + np.arange(n), first])
        vals = np.concatenate([w, w * da, -w, -w * db, np.full(n, prior * dmean), np.full(ncomp, 1e-3)])
        A = coo_matrix((vals, (rows, cols)), shape=(m + n + ncomp, 2 * n)).tocsr()
        y = np.concatenate([np.zeros(m), np.full(n, prior * dmean), np.zeros(ncomp)])
        x = lsqr(A, y, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
        s, a = x[:n], x[n:]
        res = s[ia] + a[ia] * da - s[ib] - a[ib] * db
        w = w0 * np.minimum(1, huber / np.maximum(np.abs(res), 1e-6)) * (np.abs(res) < 40)
    return ({c: s[idx[c]] for c in clips}, {c: a[idx[c]] for c in clips}, {c: comp[idx[c]] for c in clips},
            np.abs(res[w > 0]) if m else np.array([]))


def place2(k, members, s, a, D, TH, gains, step=1.0, sub=3):
    """like place() but positions u = g*(s_c + a_c*d_c(i)) + S."""
    return place(k, members, {c: s[c] for c in members}, {c: a[c] * D[c] for c in members}, TH, gains=gains, step=step, sub=sub)


def place(k, members, off, D, TH, gains=np.linspace(0.97, 1.03, 13), step=1.0, sub=3, margin=0.0):
    """Fit one shift S and gain g for a component on map k by heading-change agreement.
    Positions u = g*(off_c + d_c(i)) + S. Per clip a free heading offset (removed by demeaning).
    returns S, g, cost, plus a list of candidate costs."""
    sg, mth, Lm, fr = MAPS[k]
    U, TT, C = [], [], []
    for ci, c in enumerate(members):
        d = D[c][::sub]; th = TH[c][::sub]
        U.append(off[c] + d); TT.append(th); C.append(np.full(len(d), ci))
    U = np.concatenate(U); TT = np.concatenate(TT); C = np.concatenate(C)
    nC = len(members); cnt = np.bincount(C, minlength=nC).astype(float)
    best = (np.inf, 0, 1)
    for g in gains:
        u = g * U; lo, hi = u.min(), u.max()
        span = hi - lo
        if span > Lm * 1.02: continue
        Ss = np.arange(-lo, Lm - hi + 1e-6, step)
        if len(Ss) == 0: continue
        # chunk over shifts
        for s0 in range(0, len(Ss), 256):
            Sb = Ss[s0:s0 + 256]
            idx = ((u[None] + Sb[:, None]) / 1.0).astype(int).clip(0, len(sg) - 1)
            r = mth[idx] - TT[None]
            # per-clip demean
            mu = np.stack([np.bincount(C, weights=rr, minlength=nC) for rr in r]) / cnt
            r = r - mu[:, C]
            cost = (r ** 2).mean(1)
            j = cost.argmin()
            if cost[j] < best[0]: best = (float(cost[j]), float(Sb[j]), float(g))
    return best
