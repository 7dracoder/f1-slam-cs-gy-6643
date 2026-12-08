from metric import *

DS = 1.0  # metres per map sample
MAPS = {}
for k, (f, xy, L) in TR.items():
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1); s = np.concatenate([[0], np.cumsum(seg)])
    sg = np.arange(0, s[-1], DS)
    x = np.interp(sg, s, xy[:, 0]); y = np.interp(sg, s, xy[:, 1])
    th = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
    # smooth heading a little (racing line noise)
    ker = np.ones(9) / 9; th = np.convolve(np.pad(th, 4, mode='edge'), ker, 'valid')
    MAPS[k] = (sg, th, s[-1], np.interp(sg, s, f))


def integrate(m):
    """m: (n,3) per-step dx,dy,dth -> poses (n+1,3) x,y,th"""
    P = np.zeros((len(m) + 1, 3))
    for i, (dx, dy, dt) in enumerate(m):
        x, y, th = P[i]; c, s = np.cos(th), np.sin(th)
        P[i + 1] = (x + c * dx - s * dy, y + s * dx + c * dy, th + dt)
    return P


def match(m, tracks, alphas=np.linspace(0.92, 1.08, 9), step=2, topn=1, win=None):
    """returns list of (cost, track, s0, alpha) best per track"""
    P = integrate(m)
    d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); th = P[:, 2]
    sub = np.arange(0, len(d), 2)
    d, th = d[sub], th[sub]
    out = []
    for k in tracks:
        sg, mth, L, fr = MAPS[k]
        best = (1e9, k, 0, 1)
        for a in alphas:
            D = a * d[-1]
            s0 = np.arange(0, L - D - 1, step)
            if win is not None: s0 = s0[(s0 >= win[0]) & (s0 <= win[1])]
            if len(s0) == 0: continue
            idx = ((s0[:, None] + a * d[None]) / DS).astype(int).clip(0, len(sg) - 1)
            r = mth[idx] - th[None]
            r = r - r.mean(1, keepdims=True)
            c = (r ** 2).mean(1)
            j = c.argmin()
            if c[j] < best[0]: best = (float(c[j]), k, float(s0[j]), float(a))
        out.append(best)
    return sorted(out)


def s_to_frac(k, s):
    sg, mth, L, fr = MAPS[k]
    return float(np.interp(s, sg, fr))
