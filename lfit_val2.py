"""lfit on validation seen clips + transductive pseudo-label rounds (validated in carsim.py: car-held-out sim
ss .934 -> .942, sn .868 -> .884 after one round). Confident clips (lowest median candidate residual, quantile Q)
lend their per-frame line positions as extra retrieval candidates through val-val kNN.
usage: lfit_val2.py base.csv out.csv pathblend   env: VOV, KNNS (train-DB sets), VVS (val-val sets), R, Q, WP, KP"""
import sys, os, json, numpy as np, pandas as pd
from metric import TR, map_xy, umeyama
from lfit import fit, vo_dist, F, TRK
from fuse import vo_path, UNSEEN
base = pd.read_csv(sys.argv[1]).set_index('clip_id'); out = sys.argv[2]; PB = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
vo = np.load(os.environ['VOV'], allow_pickle=True).item(); dur = json.load(open('durations.json'))
SC = float(os.environ.get('SCALE', 1.012)); R = int(os.environ.get('R', 1)); Q = float(os.environ.get('Q', 0.5))
WP = float(os.environ.get('WP', 1.0)); KP = int(os.environ.get('KP', 8))
sets = []
for f in os.environ.get('KNNS', '/Volumes/T9/f1-work/knn3_v1,/Volumes/T9/f1-work/knn4_v1,/Volumes/T9/f1-work/knn5_v1').split(','):
    z = np.load(f + '.npz', mmap_mode='r'); sets.append((np.asarray(z['vI'][:, :8]), np.asarray(z['vS'][:, :8]).astype(np.float32)))
    if len(sets) == 1: tid, tc, vid, vc = z['tid'], z['tc'], z['vid'], z['vc']
vvs = []
for f in os.environ.get('VVS', 'knn_vv,/Volumes/T9/f1-work/knn3_vv').split(','):
    z = np.load(f + '.npz', mmap_mode='r'); assert (z['vid'] == vid).all()
    vvs.append((np.asarray(z['I'][:, :KP]), np.asarray(z['S'][:, :KP]).astype(np.float32)))
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.repeat(np.array([TRK[c] for c in tid]), tc)
vst = np.concatenate([[0], np.cumsum(vc)]); vcl = np.repeat(np.arange(len(vid)), vc)
# same-lap sister clips share one audio track: identical audio-speed traces at matched frames. Their errors are
# shared, so they must not vote for each other (the car-held-out sim gain was measured with sisters excluded).
AUD = np.load(os.environ.get('AUD', '/Volumes/T9/f1-work/cho/aud_all_val.npy'), allow_pickle=True).item()
fidx = np.arange(vst[-1]) - vst[vcl]
spd = np.concatenate([np.interp(np.arange(n), np.arange(len(AUD[c])), AUD[c]) for c, n in zip(vid, vc)])
SIS = set()
for I, S in vvs:
    a = np.repeat(np.arange(vst[-1]), I.shape[1]); b = I.ravel(); ok = (vcl[b] != vcl[a]) & (S.ravel() > 0.9)
    a, b = a[ok], b[ok]
    dv = np.abs(spd[a] - spd[b])
    df = pd.DataFrame(dict(ca=vcl[a], cb=vcl[b], dv=dv)).groupby(['ca', 'cb']).dv.agg(['median', 'size'])
    df = df[(df['size'] >= 5) & (df['median'] < float(os.environ.get('SISDV', 0.3)))]
    SIS |= set(zip(df.index.get_level_values(0), df.index.get_level_values(1)))
print('sister pairs', len(SIS), flush=True)
sis_of = {}
for x, y in SIS: sis_of.setdefault(x, set()).add(y); sis_of.setdefault(y, set()).add(x)
trk = base.loc[vid].track.to_numpy(dtype=object); seen = ~np.isin(trk, list(UNSEEN)); rowtrk = trk[vcl]
pos = np.full(vst[-1], np.nan); conf = {}; res = {}
for rnd in range(R + 1):
    if rnd > 0:
        QQ = [float(x) for x in os.environ.get('QS', str(Q)).split(',')]; thr = np.quantile(list(conf.values()), QQ[min(rnd, len(QQ)) - 1]); good = np.zeros(len(vid), bool)
        for ci, v in conf.items(): good[ci] = v <= thr
        goodrow = good[vcl]
    newpos = np.full(vst[-1], np.nan)
    for ci in np.where(seen)[0]:
        c = vid[ci]; k = trk[ci]; L = TR[k][2]; rr = np.arange(vst[ci], vst[ci + 1])
        Xs, Ws = [], []
        for I, S in sets:
            Ii = I[rr]; ok = Tg[Ii] == k
            Xs.append(np.where(ok, Fg[Ii] * L, 0)); Ws.append(np.exp((S[rr] - 1) * 20) * ok)
        if rnd > 0:
            for I, S in vvs:
                Ii = I[rr]; ok = (vcl[Ii] != ci) & goodrow[Ii] & (rowtrk[Ii] == k) & np.isfinite(pos[Ii])
                if ci in sis_of: ok &= ~np.isin(vcl[Ii], list(sis_of[ci]))
                Xs.append(np.where(ok, pos[Ii], 0)); Ws.append(np.exp((S[rr] - 1) * 20) * ok * WP)
        X = np.concatenate(Xs, 1); W = np.concatenate(Ws, 1)
        T = dur[c] - 0.02; d = vo_dist(vo[c], len(rr))
        r = fit(X, W, d, k, T, scale=SC, prior=float(os.environ.get('PRIOR', 30)))
        if r is None: continue
        n_ = len(rr); w0 = np.arange(n_) < max(5, 0.3 * n_); w1 = np.arange(n_) >= min(n_ - 5, 0.7 * n_)
        r0 = fit(X, W * w0[:, None], d, k, T, prior=30, scale=r['a']); r1 = fit(X, W * w1[:, None], d, k, T, prior=30, scale=r['a'])
        fs, fe = r['fs'], r['fe']
        if r0 is not None and r1 is not None: fs = 0.5 * fs + 0.5 * r0['fs']; fe = 0.5 * fe + 0.5 * r1['fe']
        line = r['s0'] + r['a'] * d[:n_]; newpos[rr] = line
        e = np.abs(X - line[:, None]); m_ = (W > 0) & (e < 40)
        conf[ci] = np.median(e[m_]) if m_.sum() > 10 else 99
        res[ci] = (fs, fe, r['fts'], T)
    pos = newpos
    print('round', rnd, 'fitted', len(res), 'median conf %.2f' % np.median(list(conf.values())), flush=True)
O = base.copy(); n = 0
for ci, (fs, fe, fts, T) in res.items():
    c = vid[ci]; k = trk[ci]; L = TR[k][2]
    if abs(fs - base.fraction_start[c]) * L > float(os.environ.get('GATE', 40)): continue
    fs, fe = float(np.clip(fs, 0, 1)), float(np.clip(fe, 0, 1))
    O.at[c, 'fraction_start'] = fs; O.at[c, 'fraction_end'] = max(fe, fs)
    P = map_xy(k, np.clip(fts, 0, 1)); P = (1 - PB) * P + PB * umeyama(vo_path(vo[c], T), P)
    for i in range(6): O.at[c, f'x{i+1}'] = P[i, 0]; O.at[c, f'y{i+1}'] = P[i, 1]
    n += 1
print('written seen rows', n)
O = O.reset_index()[pd.read_csv('sample_submission.csv').columns]
assert len(O) == 10440 and not O.isna().any().any()
O.to_csv(out, index=False); print('wrote', out)
