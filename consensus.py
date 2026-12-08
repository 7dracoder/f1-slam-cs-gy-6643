"""Unseen placement by local consensus: each clip's heading-match cost curve over start position, plus its linked
neighbours' curves shifted by the link offset (capped, so a wrong link cannot dominate). Library + CHO eval."""
import numpy as np, pandas as pd
from mapmatch import MAPS

import os
STEP = float(os.environ.get('CSTEP', 2.0))
SUB = int(os.environ.get('CSUB', 2))


def cost_curve(k, d, th, g, sub=None):
    sub = sub or SUB
    sg, mth, Lm, fr = MAPS[k]
    d = d[::sub]; th = th[::sub]
    D = g * d[-1]
    s0 = np.arange(0, max(Lm - D - 1, 1), STEP)
    idx = (s0[:, None] + g * d[None]).astype(int).clip(0, len(sg) - 1)
    r = mth[idx] - th[None]; r = r - r.mean(1, keepdims=True)
    c = (r ** 2).mean(1)
    full = np.full(int(Lm / STEP) + 2, np.nan); full[:len(c)] = c
    return full


_VMAP = {}


def vmap(k, which):
    """map-geometry speed prior along circuit k at 1 m resolution (speedmap GBM; which = 'cho' or 'all')."""
    key = (k, which)
    if key not in _VMAP:
        import joblib, speedmap as SM
        m = joblib.load('/Volumes/T9/f1-work/cho/speedmap.joblib')[which]
        sg = MAPS[k][0]
        _VMAP[key] = m.predict(SM.feats(k, sg).astype(np.float32))
    return _VMAP[key]


def cost_curve_speed(k, d, th, v, g, lam, which, sub=None):
    """heading cost + lam * (1 - corr(map speed prior, measured speed)) over candidate starts."""
    sub = sub or SUB
    base = cost_curve(k, d, th, g, sub)
    sg = MAPS[k][0]; vm = vmap(k, which)
    d2 = d[::sub]; vv = v[::sub][:len(d2)]; d2 = d2[:len(vv)]
    s0 = np.arange(0, len(base)) * STEP
    idx = (s0[:, None] + g * d2[None]).astype(int).clip(0, len(sg) - 1)
    P = vm[idx]
    a = (vv - vv.mean()) / (vv.std() + 1e-6); b = (P - P.mean(1, keepdims=True)) / (P.std(1, keepdims=True) + 1e-6)
    corr = (b * a[None]).mean(1)
    return base + lam * (1 - corr)


def pair_offsets(L, D, g):
    """median start-offset s_b - s_a = g*(d_a(i) - d_b(j)) per clip pair, and match count"""
    rel = g * (np.array([D[a][i] for a, i in zip(L.ca, L.fa)]) - np.array([D[b][j] for b, j in zip(L.cb, L.fb)]))
    P = pd.DataFrame(dict(a=L.ca.values, b=L.cb.values, r=rel)).groupby(['a', 'b']).r.agg(['median', 'size']).reset_index()
    return P


def consensus(C, P, tau=0.02, cap=4.0, w=1.0, rounds=2):
    """C: dict clip -> cost curve (nan = infeasible). Returns dict clip -> best start (m) and the combined score curve."""
    LL = {c: np.where(np.isfinite(v), -v / tau, -1e9) for c, v in C.items()}
    nb = {}
    for a, b, r, n in P[['a', 'b', 'median', 'size']].itertuples(index=False):
        nb.setdefault(a, []).append((b, r)); nb.setdefault(b, []).append((a, -r))
    cur = {c: v - v.max() for c, v in LL.items()}
    for _ in range(rounds):
        new = {}
        for c, base in LL.items():
            tot = base - base.max()
            nbrs = {}
            for b, r in nb.get(c, []):
                if b in nbrs: continue
                nbrs[b] = r
            for b, r in nbrs.items():
                src = cur[b]; sh = int(round(r / STEP))
                # neighbour start = my start + r  -> my curve index i corresponds to neighbour index i + sh
                v = np.full(len(tot), -cap)
                i0 = max(0, -sh); i1 = min(len(tot), len(src) - sh)
                if i1 > i0: v[i0:i1] = np.maximum(src[i0 + sh:i1 + sh], -cap)
                tot = tot + w * v
            new[c] = tot - tot.max()
        cur = new
    return {c: float(np.argmax(v) * STEP) for c, v in cur.items()}, cur


def fix_gross(s, a, L, D, thr=25.0, mad=8.0, minn=3, iters=2):
    """Re-place clips whose linked neighbours agree with each other but not with the clip (gross error repair).
    implied start of clip x from a link (x,i)~(y,j): s_y + a_y*d_y(j) - a_x*d_x(i)."""
    s = dict(s); nfix = 0
    A = np.concatenate([L.ca.values, L.cb.values]); B = np.concatenate([L.cb.values, L.ca.values])
    FA = np.concatenate([L.fa.values, L.fb.values]); FB = np.concatenate([L.fb.values, L.fa.values])
    for _ in range(iters):
        imp = np.array([s[y] + a[y] * D[y][j] - a[x] * D[x][i] for x, y, i, j in zip(A, B, FA, FB)])
        df = pd.DataFrame(dict(x=A, y=B, v=imp))
        per = df.groupby(['x', 'y']).v.median().reset_index()   # one vote per neighbour clip
        new = {}
        for x, g in per.groupby('x'):
            if len(g) < minn: continue
            med = g.v.median(); spread = (g.v - med).abs().median()
            if spread < mad and abs(med - s[x]) > thr: new[x] = med
        nfix += len(new); s.update(new)
        if not new: break
    return s, nfix


def refine(s, a, L, D, g, iters=4, prior=1.0, huber=6.0, gate=30.0, keep_own=0.3):
    """lfit-style refinement on pseudo labels: neighbour frames' current positions are measurements of my frames.
    Each clip: x = s0 + a*d, robust LS with prior a~g. Simultaneous (Jacobi) updates."""
    A = np.concatenate([L.ca.values, L.cb.values]); B = np.concatenate([L.cb.values, L.ca.values])
    FA = np.concatenate([L.fa.values, L.fb.values]); FB = np.concatenate([L.fb.values, L.fa.values])
    order = np.argsort(A, kind='stable'); A, B, FA, FB = A[order], B[order], FA[order], FB[order]
    bounds = np.searchsorted(A, np.unique(A)); keys = np.unique(A); bounds = np.append(bounds, len(A))
    dA = np.array([D[x][i] for x, i in zip(A, FA)]); dB = np.array([D[x][i] for x, i in zip(B, FB)])
    s = dict(s); a = dict(a)
    for _ in range(iters):
        sv = np.array([s[x] for x in B]); av = np.array([a[x] for x in B])
        xB = sv + av * dB
        ns, na = dict(s), dict(a)
        for ci, c in enumerate(keys):
            lo, hi = bounds[ci], bounds[ci + 1]
            x = xB[lo:hi]; d = dA[lo:hi]
            pred = s[c] + a[c] * d
            ok = np.abs(x - pred) < gate
            if ok.sum() < 6: continue
            x, d = x[ok], d[ok]
            w = np.ones(len(x))
            s0, a0 = s[c], a[c]
            for _ in range(3):
                r = x - s0 - a0 * d; w = np.minimum(1, huber / np.maximum(np.abs(r), 1e-6))
                M = np.array([[w.sum(), (w * d).sum()], [(w * d).sum(), (w * d * d).sum() + prior * len(d) * d.mean() ** 2]])
                bvec = np.array([(w * x).sum(), (w * d * x).sum() + prior * len(d) * d.mean() ** 2 * g])
                s0, a0 = np.linalg.solve(M, bvec)
            ns[c] = keep_own * s[c] + (1 - keep_own) * s0; na[c] = keep_own * a[c] + (1 - keep_own) * a0
        s, a = ns, na
    return s, a
