"""Multi-hypothesis placement for clips on unseen tracks.
Each clip: top-H local minima of the VO heading-match cost along its track.
Links (offset-consistent val-val frame matches) couple clips; ICM picks hypotheses."""
from fuse import *

H = 6; NMS = 40.0; LAM = 1.0; SIG = 0.003; TAU = 15.0


def cost_curve(m, k, alphas=np.linspace(0.94, 1.06, 7), step=2.0):
    sg, mth, L, fr = MAPS[k]
    P = integrate(m); d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); th = P[:, 2]
    d, th = d[::2], th[::2]
    s0 = np.arange(0, L - d[-1] * 1.06 - 1, step)
    best = np.full(len(s0), 1e9); ba = np.ones(len(s0))
    for a in alphas:
        idx = ((s0[:, None] + a * d[None]) / DS).astype(int).clip(0, len(sg) - 1)
        r = mth[idx] - th[None]; c = ((r - r.mean(1, keepdims=True)) ** 2).mean(1)
        b = c < best; best[b] = c[b]; ba[b] = a
    return s0, best, ba


def hyps(m, k):
    s0, c, a = cost_curve(m, k)
    if len(s0) == 0: return np.zeros((1, 3))
    o = np.argsort(c); out = []
    for j in o:
        if all(abs(s0[j] - h[0]) > NMS for h in out): out.append((s0[j], c[j], a[j]))
        if len(out) == H: break
    return np.array(out)


def links(vid, vc, VI, VS, vo, sel, th=0.93, minl=3):
    fclip = np.repeat(np.arange(len(vid)), vc)
    fD = np.concatenate([np.concatenate([[0], np.cumsum(np.hypot(vo[c][:, 0], vo[c][:, 1]))])[:n] for c, n in zip(vid, vc)])
    I, S = VI[:, :10], VS[:, :10].astype(np.float32)
    fa = np.repeat(np.arange(len(fclip)), 10); fb = I.ravel(); m = (S.ravel() > th)
    fa, fb = fa[m], fb[m]; ca, cb = fclip[fa], fclip[fb]
    k = sel[ca] & sel[cb] & (ca != cb)
    df = pd.DataFrame(dict(a=ca[k], b=cb[k], o=fD[fb[k]] - fD[fa[k]]))
    df['ob'] = np.round(df.o / 5)
    cnt = df.groupby(['a', 'b', 'ob']).o.agg(['size', 'median']).reset_index()
    tot = df.groupby(['a', 'b']).size().rename('t')
    best = cnt.sort_values('size').groupby(['a', 'b']).tail(1).set_index(['a', 'b']).join(tot).reset_index()
    return best[(best['size'] >= minl) & (best['size'] / best.t >= 0.5)]


def solve(vid, vc, VI, VS, vo, track, Tdur, unseen, iters=10, verbose=True):
    """track, Tdur: arrays aligned with vid. returns dict clip -> (track, fs, fe, fts)"""
    sel = np.isin(track, unseen)
    LK = links(vid, vc, VI, VS, vo, sel)
    LK = LK[track[LK.a.values] == track[LK.b.values]]
    idxs = np.where(sel)[0]
    Hs = {i: hyps(vo[vid[i]], track[i]) for i in idxs}
    choice = {i: 0 for i in idxs}
    nb = {}
    for a, b, o, w in zip(LK.a, LK.b, LK['median'], LK['size']):
        nb.setdefault(a, []).append((b, o, min(w, 10))); nb.setdefault(b, []).append((a, -o, min(w, 10)))
    for it in range(iters):
        ch = 0
        for i in idxs:
            h = Hs[i]; e = h[:, 1] / SIG
            for b, o, w in nb.get(i, []):
                sb = Hs[b][choice[b], 0]
                r = np.abs(h[:, 0] - sb - o)  # s0_i - s0_b should equal o
                e = e + LAM * w / 10 * np.minimum(r, TAU * 4) / TAU
            j = int(np.argmin(e))
            if j != choice[i]: ch += 1; choice[i] = j
        if verbose: print('icm', it, 'changes', ch, flush=True)
        if ch == 0: break
    out = {}
    for i in idxs:
        c = vid[i]; k = track[i]; s0, _, a = Hs[i][choice[i]]
        m = vo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1; T = Tdur[i]
        dend = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
        out[c] = (k, s_to_frac(k, s0), s_to_frac(k, s0 + a * dend),
                  np.array([s_to_frac(k, s0 + a * x) for x in np.interp(TS * T, tk, d)]))
    if verbose: print('links', len(LK), 'clips', len(idxs), 'with links', len(nb))
    return out
