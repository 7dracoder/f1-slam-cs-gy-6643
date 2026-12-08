"""Fuse kNN localisation with learned-VO heading/map matching.
usage: fuse.py eval|val"""
import sys, json
from mapmatch import *

TS = np.array([.25, .35, .45, .55, .65, .75])
UNSEEN = ['2025_dutch', '2025_miami', '2025_são_paulo']
SEEN = sorted(set(TR) - set(UNSEEN) - {k for k in TR if k not in set(pd.read_csv('train.csv').track.map(lambda s: unicodedata.normalize('NFC', s)))})


def vo_solve(m, T, tracks=None, k=None, fs=None, win=60):
    """returns dict(track, fs, fe, fts, cost)"""
    if k is not None:
        L = MAPS[k][2]
        res = match(m, [k], step=1, win=(fs * L - win, fs * L + win))
        if res[0][0] >= 1e9: res = match(m, [k])
    else:
        res = match(m, tracks)
    c, k, s0, a = res[0]
    L = MAPS[k][2]
    d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
    v_end = np.hypot(*m[-1, :2]) / 0.1 if len(m) else 0
    dT = a * (d[-1] + v_end * max(T - tk[-1], 0))
    s_t = s0 + a * np.interp(TS * T, tk, d)
    return dict(track=k, fs=s_to_frac(k, s0), fe=s_to_frac(k, s0 + dT), fts=np.array([s_to_frac(k, x) for x in s_t]),
                cost=c, alpha=a, res=res)


def vo_path(m, T):
    P = integrate(m); tk = np.arange(len(P)) * 0.1
    return np.stack([np.interp(TS * T, tk, P[:, 0]), np.interp(TS * T, tk, P[:, 1])], 1)
