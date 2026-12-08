"""Label propagation over val-val + val-train frame neighbours.
usage: propagate.py init.pkl out.pkl iters"""
import sys
from metric import *

TS = np.array([.25, .35, .45, .55, .65, .75])
import os
TOPV, TOPT = int(os.environ.get("TOPV", 10)), int(os.environ.get("TOPT", 10))
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = np.load('tel10.npy', allow_pickle=True).item(); trk_of = dict(zip(t.clip_id, t.track))
TRACKS = sorted(TR); tix = {k: i for i, k in enumerate(TRACKS)}; LEN = np.array([TR[k][2] for k in TRACKS])


def train_labels(tid, tc):
    TF, TT = [], []
    for c, n in zip(tid, tc):
        TF.append(tel[c][:n, 4]); TT += [tix[trk_of[c]]] * n
    return np.concatenate(TF), np.array(TT)


def run(init, vid, vc, VI, VS, TI, TSIM, TF, TT, vo, ITERS, WT=1.0, verbose=True, lock=False):
    VI, VS = VI[:, :TOPV], VS[:, :TOPV].astype(np.float32); TI, TSIM = TI[:, :TOPT], TSIM[:, :TOPT].astype(np.float32)
    starts = np.concatenate([[0], np.cumsum(vc)]); fclip = np.repeat(np.arange(len(vid)), vc)
    init = init.set_index('clip_id').loc[vid].reset_index()
    # per clip VO distance at each frame
    D = []
    for c, n in zip(vid, vc):
        m = vo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
        D.append(d[:n] if len(d) >= n else np.pad(d, (0, n - len(d)), mode='edge'))
    Tdur = init['T'].values
    # state
    ktr = np.array([tix[k] for k in init.track]); s0 = init.fs.values * LEN[ktr]
    alpha = np.ones(len(vid))
    for i in range(len(vid)):
        span = (init.fe[i] - init.fs[i]) * LEN[ktr[i]]; dd = D[i][-1] + (Tdur[i] - 0.1 * (vc[i] - 1)) * (D[i][-1] - D[i][-2]) / 0.1
        alpha[i] = np.clip(span / max(dd, 1), 0.85, 1.15)
    conf = np.where(init.get('src', pd.Series(['D'] * len(vid))).values == 'D', 1.0, 0.5)


    def frame_frac():
        p = np.empty(len(fclip)); 
        for i in range(len(vid)):
            a, b = starts[i], starts[i + 1]
            p[a:b] = (s0[i] + alpha[i] * D[i]) / LEN[ktr[i]]
        return p


    rng = np.random.RandomState(0)
    for it in range(ITERS):
        P = frame_frac(); Kf = ktr[fclip]; Cf = conf[fclip]
        ns0, nal, nk, ncf = s0.copy(), alpha.copy(), ktr.copy(), conf.copy()
        for i in range(len(vid)):
            a, b = starts[i], starts[i + 1]
            vi = VI[a:b]; wv = np.exp((VS[a:b] - 1) * 20) * Cf[vi]
            ti = TI[a:b]; wt = np.exp((TSIM[a:b] - 1) * 20) * WT
            votes = np.bincount(Kf[vi].ravel(), wv.ravel(), len(TRACKS)) + np.bincount(TT[ti].ravel(), wt.ravel(), len(TRACKS))
            k = ktr[i] if lock else int(votes.argmax()); L = LEN[k]
            xs, ys, ws = [], [], []
            for j in range(b - a):
                f = np.concatenate([P[vi[j]][Kf[vi[j]] == k], TF[ti[j]][TT[ti[j]] == k]])
                w = np.concatenate([wv[j][Kf[vi[j]] == k], wt[j][TT[ti[j]] == k]])
                if len(f) == 0 or w.sum() <= 0: continue
                o = np.argsort(f); cw = np.cumsum(w[o]); fm = f[o][np.searchsorted(cw, cw[-1] / 2)]
                xs.append(D[i][j]); ys.append(fm * L); ws.append(w.sum())
            if len(xs) < 3: continue
            xs, ys, ws = map(np.array, (xs, ys, ws))
            best = None
            for _ in range(100):
                p, q = rng.choice(len(xs), 2, replace=False)
                if abs(xs[p] - xs[q]) < 30: continue
                al = (ys[q] - ys[p]) / (xs[q] - xs[p])
                if not 0.85 < al < 1.15: continue
                inl = np.abs(ys - ys[p] - al * (xs - xs[p])) < 8
                sc = ws[inl].sum()
                if best is None or sc > best[0]: best = (sc, inl)
            if best is None:
                inl = np.abs(ys - xs - np.median(ys - xs)) < 8; al = 1.0
                ns0[i] = np.median((ys - xs)[inl]) if inl.any() else np.median(ys - xs)
            else:
                inl = best[1]; W = ws[inl]
                A = np.stack([np.ones(inl.sum()), xs[inl]], 1)
                c0, al = np.linalg.lstsq(A * W[:, None] ** .5, ys[inl] * W ** .5, rcond=None)[0]
                if not 0.85 < al < 1.15:
                    al = alpha[i]; c0 = np.average(ys[inl] - al * xs[inl], weights=W)
                ns0[i] = c0
            nal[i] = al; nk[i] = k; ncf[i] = ws[inl].sum() / ws.sum()
        if verbose: print(it, 'track changes', (nk != ktr).sum(), 'mean |ds0|', np.abs(ns0 - s0)[nk == ktr].mean().round(2), 'conf', ncf.mean().round(3), flush=True)
        s0, alpha, ktr, conf = ns0, nal, nk, ncf

    rows = []
    for i, c in enumerate(vid):
        k = TRACKS[ktr[i]]; L = LEN[ktr[i]]; d = D[i]; tk = np.arange(len(d)) * 0.1; T = Tdur[i]
        v_end = (d[-1] - d[-2]) / 0.1 if len(d) > 1 else 0
        dend = d[-1] + v_end * max(T - tk[-1], 0)
        fs = s0[i] / L; fe = (s0[i] + alpha[i] * dend) / L
        fts = (s0[i] + alpha[i] * np.interp(TS * T, tk, d)) / L
        rows.append(dict(clip_id=c, track=k, fs=fs, fe=fe, fts=fts, conf=conf[i], T=T))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    init = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; ITERS = int(sys.argv[3]); WT = 1.0; LOCK = len(sys.argv) > 4 and sys.argv[4] == 'lock'
    zv = np.load('knn_vv.npz'); zt = np.load('knn_v1.npz')
    TF, TT = train_labels(zt['tid'], zt['tc'])
    vo = np.load('vo_validation.npy', allow_pickle=True).item()
    O = run(init, zv['vid'], zv['vc'], zv['I'], zv['S'], zt['vI'], zt['vS'], TF, TT, vo, ITERS, WT, lock=LOCK)
    O.to_pickle(out); print(O.track.value_counts().to_dict())
