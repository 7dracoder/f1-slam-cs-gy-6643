"""Clip-level line fit: neighbour positions (metres along map) vs VO cumulative distance.
x_ij = s0 + a*d_i + e, robust IRLS with prior a~1. Gives fs, fe and per-time fractions.
Library + sim evaluation (python lfit.py sim)."""
import numpy as np, pandas as pd, sys, os
from metric import TR

TS = np.array([.25, .35, .45, .55, .65, .75])
meta = np.load('pairmeta.npy', allow_pickle=True).item(); F, TRK, LL = meta['F'], meta['trk'], meta['L']


def vo_dist(m, n):
    d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
    if len(d) < n: d = np.concatenate([d, d[-1] + (np.arange(1, n - len(d) + 1)) * (d[-1] - d[-2])])
    return d


def fit(X, W, d, k, T, scale=1.0, huber=6.0, prior=30.0, iters=8, a0=None):
    """X,W: (n,K) candidate positions (m) / weights (0 = unusable); d: VO cum distance per frame."""
    n = X.shape[0]; dd = np.repeat(d[:n, None], X.shape[1], 1)
    ok = W > 0
    if ok.sum() < 3: return None
    x, w, dv = X[ok], W[ok], dd[ok]
    # init: weighted median offset with a=1
    a = a0 if a0 is not None else scale
    r = x - a * dv; o = np.argsort(r); cw = np.cumsum(w[o]); s0 = r[o][np.searchsorted(cw, cw[-1] / 2)]
    for _ in range(iters):
        res = x - s0 - a * dv
        rw = w * np.minimum(1, huber / np.maximum(np.abs(res), 1e-6))
        rw = rw * (np.abs(res) < 40)
        # weighted LS with prior on a: minimise sum rw*(x-s0-a d)^2 + prior*sum(rw)/n*(a-scale)^2 * dmean^2
        A = np.stack([np.ones_like(dv), dv], 1)
        lam = prior * (rw.sum() / max(len(rw), 1)) * (dv.mean() ** 2 + 1)
        M = (A * rw[:, None]).T @ A + np.diag([0, lam]); b = (A * rw[:, None]).T @ x + np.array([0, lam * scale])
        s0, a = np.linalg.solve(M, b)
    v_end = (d[-1] - d[-2]) / 0.1 if len(d) > 1 else 0
    tk = np.arange(len(d)) * 0.1
    D_T = d[-1] + v_end * max(T - tk[-1], 0)
    L = TR[k][2]
    dts = np.interp(TS * T, tk, d)
    return dict(fs=s0 / L, fe=(s0 + a * D_T) / L, fts=(s0 + a * dts) / L, a=a, s0=s0)


def candidates(qrows, nclip, nk, S, D, k, temp=20, K=8):
    """build candidate matrix for one clip"""
    L = TR[k][2]
    nf = np.array([[F[c][j] if TRK[c] == k else np.nan for c, j in zip(nclip[r, :K], nk[r, :K])] for r in qrows])
    X = nf * L + (D[qrows, :K] if D is not None else 0)
    W = np.exp((S[qrows, :K].astype(np.float64) - 1) * temp) * np.isfinite(X)
    return np.nan_to_num(X), W


if __name__ == '__main__':
    import unicodedata
    t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
    J = np.load('job_sim.npz', allow_pickle=True); z = np.load('knn_sim2.npz')
    S = z['hS'][:, :8]
    D = np.zeros(J['nk'].shape, np.float32)
    for i in range(4):
        o = np.load(f'/Volumes/T9/f1-work/pair/pairout_job_sim_{i}.npy', allow_pickle=True).item(); D[o['rows']] = o['d']
    usepair = os.environ.get('PAIR', '1') == '1'
    vo = np.load(os.environ.get('VO', 'vo_train.npy'), allow_pickle=True).item()
    R3 = pd.read_pickle('sim_R3.pkl').set_index('clip_id')
    qc = J['qclip']; rows_of = {}
    for r, c in enumerate(qc): rows_of.setdefault(c, []).append(r)
    HID = {'2025_british', '2025_hungarian', '2025_spanish'}
    tel = pd.read_csv('train_telemetry.csv'); g = {c: d for c, d in tel.groupby('clip_id') if c in rows_of}
    from metric import s_path, map_xy
    prior = float(os.environ.get('PRIOR', 30)); hub = float(os.environ.get('HUB', 6)); temp = float(os.environ.get('KTEMP', 20))
    EXTRA = [(s.split(':')[0], int(s.split(':')[1])) for s in os.environ.get('EXTRA', '').split(',') if s]
    tid, tc = z['tid'], z['tc']; cl = np.repeat(np.arange(len(tid)), tc)
    Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
    ZZ = {nm: np.load(nm + '.npz') for nm, _ in EXTRA}
    ZZ = {nm: (v['hI'], v['hS']) for nm, v in ZZ.items()}

    def gcand(nm, rr, k, KK, temp):
        I, Sx = ZZ[nm]; I = I[rr, :KK]; Sx = Sx[rr, :KK].astype(np.float64)
        ok = Tg[I] == k
        X = np.where(ok, Fg[I] * TR[k][2], 0); W = np.exp((Sx - 1) * temp) * ok
        return X, W * float(os.environ.get('EW', 1.0))
    J3 = None
    if os.environ.get('JOB3'):
        J3 = np.load('job3_sim.npz', allow_pickle=True); S3 = np.load('knn3_sim.npz')['hS'][:, :8]
        assert (J3['qclip'] == J['qclip']).all()
        D3 = np.zeros(J3['nk'].shape, np.float32)
        if os.environ.get('JOB3') == 'pair':
            for i in range(4):
                o = np.load(f'/Volumes/T9/f1-work/pair/pairout_job3_sim_{i}.npy', allow_pickle=True).item(); D3[o['rows']] = o['d']
    out = []
    for c, rr in rows_of.items():
        tr = t.loc[c]; k = tr.track
        if k in HID or R3.loc[c].track != k: continue
        rr = np.array(rr); rr = rr[np.argsort(J['qk'][rr])]
        X, W = candidates(rr, J['nclip'], J['nk'], S, D if usepair else None, k, temp)
        if J3 is not None:
            Xe, We = candidates(rr, J3['nclip'], J3['nk'], S3, D3, k, temp); X = np.concatenate([X, Xe], 1); W = np.concatenate([W, We], 1)
        for nm, KK in EXTRA:
            Xe, We = gcand(nm, rr, k, KK, temp); X = np.concatenate([X, Xe], 1); W = np.concatenate([W, We], 1)
        d = vo_dist(vo[c], len(rr)); T = tr.duration_s
        res = fit(X, W, d, k, T, huber=hub, prior=prior, scale=float(os.environ.get('SCALE', 1.0)))
        LOC = float(os.environ.get('LOCAL', 0))
        if LOC:
            n_ = len(rr); w0 = np.arange(n_) < max(5, LOC * n_); w1 = np.arange(n_) >= min(n_ - 5, (1 - LOC) * n_)
            PL = float(os.environ.get('PLOC', 30))
            r0 = fit(X, W * w0[:, None], d, k, T, huber=hub, prior=PL, scale=res['a'])
            r1 = fit(X, W * w1[:, None], d, k, T, huber=hub, prior=PL, scale=res['a'])
            BL = float(os.environ.get('BLOC', 0.5))
            if r0 is not None and r1 is not None:
                fs_ = (1 - BL) * res['fs'] + BL * r0['fs']; fe_ = (1 - BL) * res['fe'] + BL * r1['fe']
                res = dict(res, fs=fs_, fe=fe_)
        L = TR[k][2]; r3 = R3.loc[c]
        dd = g[c]; Q = np.stack([np.interp(TS * T, dd.t_s, dd.x_m), np.interp(TS * T, dd.t_s, dd.y_m)], 1)
        span_t = tr.fraction_end - tr.fraction_start
        row = dict(es_new=L * abs(res['fs'] - tr.fraction_start), ep_new=L * abs(res['fe'] - res['fs'] - span_t),
                   es_old=L * abs(r3.fs - tr.fraction_start), ep_old=L * abs(r3.fe - r3.fs - span_t),
                   sp_new=s_path(map_xy(k, np.clip(res['fts'], 0, 1)), Q), sp_old=s_path(map_xy(k, np.clip(r3.fts, 0, 1)), Q))
        row.update(clip_id=c, track=k, fs=res['fs'], fe=res['fe'], fs_old=r3.fs, fe_old=r3.fe)
        row['d_s'] = L * abs(res['fs'] - r3.fs); row['d_p'] = L * abs((res['fe'] - res['fs']) - (r3.fe - r3.fs))
        from fuse import vo_path
        from metric import umeyama
        Pm = map_xy(k, np.clip(res['fts'], 0, 1)); Pv = umeyama(vo_path(vo[c], T), Pm)
        for w in (0.3, 0.5, 0.7): row[f'sp_b{w}'] = s_path((1 - w) * Pm + w * Pv, Q)
        out.append(row)
    O = pd.DataFrame(out)
    for v in ('old', 'new'):
        print(v, 'n', len(O), 'ss %.4f sn %.4f sp %.4f | es med %.2f ep med %.2f' % (
            np.maximum(0, 1 - O['es_' + v] / 100).mean(), np.maximum(0, 1 - O['ep_' + v] / 60).mean(), O['sp_' + v].mean(),
            O['es_' + v].median(), O['ep_' + v].median()))
    print('path blends', O.filter(like='sp_b').mean().round(4).to_dict())
    if os.environ.get('SAVE'): O.to_pickle(os.environ['SAVE'])
