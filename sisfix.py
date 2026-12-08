"""Same-lap sister transfer. A query clip whose engine audio matches a train clip (corr > RTH) shares that clip's
position stream: query time t <-> train time t + lag*0.02 s. Where a sister covers the query's time, take the
sister's track fraction (and x,y for the path); elsewhere shift our own fraction track to agree with it.
usage: sisfix.py sim  |  sisfix.py val base.csv motion.npy out.csv"""
import sys, os, json, numpy as np, pandas as pd, unicodedata
from metric import TR, map_xy, s_path
mode = sys.argv[1]; RTH = float(os.environ.get('RTH', 0.9))
tel = np.load('tel10.npy', allow_pickle=True).item()
TS = np.array([.25, .35, .45, .55, .65, .75])
A = pd.DataFrame(list(np.load(os.environ.get('AM', f'/Volumes/T9/f1-work/ls/amatch_{mode}.npy'), allow_pickle=True)), columns=['q', 't', 'off', 'r', 'lag', 'n'])
A['r'] = A.r.astype(float); A = A[A.r > RTH]
SIS = {q: list(zip(g.t, g.lag.astype(int))) for q, g in A.groupby('q')}
if os.environ.get('LAPG'):
    # chain through the lap: every train clip of a sister's lap shares the stream (offsets from telemetry)
    LG = np.load(os.environ['LAPG'], allow_pickle=True).item(); members = {}
    for c, (lid, o) in LG.items(): members.setdefault(lid, []).append((c, o))
    SIS2 = {}
    for q, lst in SIS.items():
        seen_ = {}
        for tc_, lag in lst:
            if tc_ not in LG: seen_.setdefault(tc_, lag); continue
            lid, o1 = LG[tc_]
            for c2, o2 in members[lid]:
                if c2 == q: continue
                seen_.setdefault(c2, int(round(lag + (o1 - o2) / 0.02)))
        SIS2[q] = list(seen_.items())
    print('sisters per query: direct %.2f -> chained %.2f' % (np.mean([len(v) for v in SIS.values()]), np.mean([len(v) for v in SIS2.values()])))
    DIRECT = {q: {tc_ for tc_, _ in lst} for q, lst in SIS.items()}
    SIS = SIS2
else:
    DIRECT = None
_t = pd.read_csv('train.csv'); TRK_ = dict(zip(_t.clip_id, _t.track.map(lambda s: unicodedata.normalize('NFC', s))))


def _cover(tq, T, sis):
    acc = np.zeros(len(tq)); n = np.zeros(len(tq)); xy = None
    for tclip, lag in sis:
        Tt = tel[tclip]; tg = np.arange(len(Tt)) * 0.1; tt = tq + lag * 0.02
        ok = (tt >= 0) & (tt <= tg[-1])
        if not ok.any(): continue
        acc[ok] += np.interp(tt[ok], tg, Tt[:, 4]); n[ok] += 1
        tp = TS * T + lag * 0.02
        if xy is None and (tp >= 0).all() and (tp <= tg[-1]).all():
            xy = np.stack([np.interp(tp, tg, Tt[:, j]) for j in (0, 1)], 1)
    return np.where(n > 0, acc / np.maximum(n, 1), np.nan), xy


def transfer(T, f_own_fn, sis, k, direct=None):
    """T: query duration (s, last frame time). f_own_fn(t) -> own fraction estimate. Returns fs, fe, path(6x2|None), cover.
    direct: set of directly audio-matched clips; chained (lap-graph) clips only fill times no direct sister covers."""
    tq = np.arange(0, T + 1e-6, 0.02); tq = np.append(tq[tq < T], T)
    d1 = [x for x in sis if direct is None or x[0] in direct]; d2 = [x for x in sis if direct is not None and x[0] not in direct]
    f1, xy1 = _cover(tq, T, d1) if d1 else (np.full(len(tq), np.nan), None)
    f2, xy2 = _cover(tq, T, d2) if d2 else (np.full(len(tq), np.nan), None)
    f_sis = np.where(np.isfinite(f1), f1, f2); xy_full = xy1 if xy1 is not None else xy2
    cov = np.isfinite(f_sis)
    if not cov.any(): return None
    f_own = f_own_fn(tq)
    fs_glob = float((np.where(cov, f_sis, f_own + np.median(f_sis[cov] - f_own[cov])))[0])
    if os.environ.get('EDGE') and cov.sum() > 2:
        # extend from the nearest covered edge with our own motion (local anchor) instead of one global offset
        i0, i1 = np.where(cov)[0][[0, -1]]
        f = f_sis.copy()
        f[:i0] = f_sis[i0] + (f_own[:i0] - f_own[i0]); f[i1 + 1:] = f_sis[i1] + (f_own[i1 + 1:] - f_own[i1])
        inner = ~cov & (np.arange(len(tq)) > i0) & (np.arange(len(tq)) < i1)
        f[inner] = np.interp(tq[inner], tq[cov], f_sis[cov])
    else:
        b = np.median(f_sis[cov] - f_own[cov])
        f = np.where(cov, f_sis, f_own + b)
    fs, fe = float(f[0]), float(f[-1])
    if os.environ.get('EDGE') == '2': fe = fs_glob + (fe - fs); fs = fs_glob
    if xy_full is not None: P = xy_full
    else: P = map_xy(k, np.clip(np.interp(TS * T, tq, f), 0, 1))
    return fs, fe, P, cov.mean()


if mode == 'sim':
    t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
    R = pd.read_pickle(os.environ.get('IN', '/Volumes/T9/f1-work/cho/lfit_sim2_same.pkl')).set_index('clip_id')
    mo = np.load('/Volumes/T9/f1-work/cho/hyb_lap_0.85.npy', allow_pickle=True).item()
    rows = []
    for c, r in R.iterrows():
        if c not in SIS: continue
        k = r.k; L = TR[k][2]; T10 = tel[c]; T = (len(T10) - 1) * 0.1
        Q = np.stack([np.interp(TS * T, np.arange(len(T10)) * 0.1, T10[:, j]) for j in (0, 1)], 1)
        m = mo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
        dT = np.interp(T, tk, d, right=d[-1] + (d[-1] - d[-2]) / 0.1 * (T - tk[-1]))
        own = lambda tq: r.fs + (r.fe - r.fs) * np.minimum(np.interp(tq, tk, d), dT) / max(dT, 1e-6)
        res = transfer(T, own, SIS[c], k, DIRECT[c] if DIRECT else None)
        if res is None: continue
        fs, fe, P, cov = res
        P0 = map_xy(k, np.clip(own(TS * T), 0, 1))
        span_t = (r.tfe - r.tfs) * L
        for nm, a, b_, pp in (('base', r.fs, r.fe, P0), ('sis', fs, fe, P)):
            es = L * abs(a - r.tfs); ep = abs((b_ - a) * L - span_t); sp = s_path(pp, Q)
            rows.append(dict(v=nm, cov=cov, ss=max(0, 1 - es / 100), sn=max(0, 1 - ep / 60), sp=sp, score=0.1 + 0.25 * max(0, 1 - es / 100) + 0.15 * max(0, 1 - ep / 60) + 0.5 * sp))
    O = pd.DataFrame(rows)
    print('sim clips with sisters', len(O) // 2); print(O.groupby('v')[['ss', 'sn', 'sp', 'score']].mean().round(4).to_string())
    O['full'] = O['cov'] > 0.999; O.to_pickle('/Volumes/T9/f1-work/ls/sisfix_sim.pkl')
    print(O.groupby(['v', 'full'])[['score']].agg(['mean', 'size']).round(4).to_string())
else:
    base = pd.read_csv(sys.argv[2]).set_index('clip_id'); mo = np.load(sys.argv[3], allow_pickle=True).item(); out = sys.argv[4]
    dur = json.load(open('durations.json')); n = 0; covs = []
    for c in base.index:
        if c not in SIS: continue
        r = base.loc[c]; k = r.track; T = dur[c] - 0.02
        if k not in TR: continue
        m = mo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
        own = lambda tq: r.fraction_start + (r.fraction_end - r.fraction_start) * np.minimum(np.interp(tq, tk, d), dT) / max(dT, 1e-6)
        # the sister's circuit is the truth: skip if it disagrees with our label
        if any(TRK_[tc] != k for tc, _ in SIS[c]): continue
        res = transfer(T, own, SIS[c], k, DIRECT[c] if DIRECT else None)
        if res is None: continue
        fs, fe, P, cov = res
        base.at[c, 'fraction_start'] = float(np.clip(fs, 0, 1)); base.at[c, 'fraction_end'] = float(np.clip(max(fe, fs), 0, 1))
        for i in range(6): base.at[c, f'x{i+1}'] = P[i, 0]; base.at[c, f'y{i+1}'] = P[i, 1]
        n += 1; covs.append(cov)
    np.save('/Volumes/T9/f1-work/ls/val_covs.npy', np.array(covs)); print('val clips transferred', n, 'mean coverage %.3f, fully covered %.3f' % (np.mean(covs), np.mean(np.array(covs) > 0.999)))
    base.reset_index()[pd.read_csv('sample_submission.csv').columns].to_csv(out, index=False); print('wrote', out)
