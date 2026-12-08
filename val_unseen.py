"""Validation unseen circuits: consensus placement with audio-speed hybrid motion (validated on the CHO sim).
usage: val_unseen.py base.csv motion.npy out.csv   env SHIFT (default 6), BLEND (VO-path weight, default 0.2)"""
import os, sys, json, numpy as np, pandas as pd
from metric import TR, map_xy, umeyama
from mapmatch import s_to_frac
from fuse import vo_path, UNSEEN
import unseen_graph as UG, consensus as CS
TS = np.array([.25, .35, .45, .55, .65, .75])
base = pd.read_csv(sys.argv[1]).set_index('clip_id'); mo = np.load(sys.argv[2], allow_pickle=True).item(); out = sys.argv[3]
SHIFT = float(os.environ.get('SHIFT', 6)); BL = float(os.environ.get('BLEND', 0.2))
dur = json.load(open('durations.json'))
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
qcl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); qfi = np.arange(len(qcl)) - st[qcl]
trk = base.loc[vid].track.values
uns_clip = np.isin(trk, list(UNSEEN))
fm = uns_clip[qcl]
# restrict link search to unseen-track frames (keeps memory small)
I = zv['I'][:, :5]; S = zv['S'][:, :5].astype(np.float32)
S[~fm] = 0
L = UG.links(qcl, qfi, I, S, th=0.93)
if os.environ.get('RELABEL'):
    # circuit id by component vote of per-clip heading costs (CHO: 98.7% vs 87.8% per clip)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    cz = np.load('/Volumes/T9/f1-work/cho/val_unseen_costs.npy', allow_pickle=True).item()
    cidx, Cc = cz['idx'], cz['C']
    assert set(cidx) == set(np.where(uns_clip)[0])
    pos = {c: i for i, c in enumerate(cidx)}
    L = L[uns_clip[L.ca.values] & uns_clip[L.cb.values]]
    P0 = L.groupby(['ca', 'cb']).size().reset_index()
    a = P0.ca.map(pos).values; b = P0.cb.map(pos).values
    G = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(cidx), len(cidx)))
    nc, comp = connected_components(G, directed=False)
    newlab = trk.copy()
    for kk in range(nc):
        m = comp == kk; newlab[cidx[m]] = np.array(UNSEEN)[np.log(Cc[m]).mean(0).argmin()]
    print('relabelled', (newlab != trk).sum(), 'of', len(cidx))
    for ci in cidx: base.at[vid[ci], 'track'] = newlab[ci]
    trk = newlab
L = L[(trk[L.ca.values] == trk[L.cb.values])]
print('unseen clips', uns_clip.sum(), 'links pairs', L.groupby(['ca', 'cb']).ngroups)
D, TH = {}, {}
for ci in np.where(uns_clip)[0]:
    D[ci], TH[ci] = UG.clip_series(mo[vid[ci]], int(vc[ci]))
O = base.copy(); PL = {}
for k in UNSEEN:
    mem = [ci for ci in np.where(uns_clip)[0] if trk[ci] == k]
    if not mem: continue
    LAM = float(os.environ.get('LAM', 0))
    if LAM:  # map-geometry speed prior term (speedmap 'all' model: trained on every train circuit)
        C = {c: CS.cost_curve_speed(k, D[c], TH[c], np.diff(np.r_[D[c], 2 * D[c][-1] - D[c][-2]]) / 0.1, 1.0, LAM, 'all') for c in mem}
    else:
        C = {c: CS.cost_curve(k, D[c], TH[c], 1.0) for c in mem}
    if os.environ.get('LMC'):  # learned map matcher (modal/learnmatch.py; CHO +0.003): cost - LMB * logp, grid shifted by LMS m
        LMD = np.load(os.environ['LMC'], allow_pickle=True).item()
        b_ = float(os.environ.get('LMB', 0.005)); sh = int(round(float(os.environ.get('LMS', -6)) / CS.STEP))
        for c in mem:
            lp = LMD[vid[c]]; cc = C[c]; n = min(len(lp), len(cc)); lp2 = np.full(len(cc), np.nan); src = lp[:n]
            if sh > 0: lp2[sh:n] = src[:n - sh]
            elif sh < 0: lp2[:n + sh] = src[-sh:n]
            else: lp2[:n] = src
            C[c] = cc - b_ * np.nan_to_num(lp2, nan=-50)
    Lk = L[L.ca.isin(mem) & L.cb.isin(mem)]
    P = CS.pair_offsets(Lk, D, 1.0)
    best, _ = CS.consensus(C, P, tau=float(os.environ.get('TAU', 0.02)), cap=float(os.environ.get('CAP', 4.0)), rounds=int(os.environ.get('ROUNDS', 2)))
    best, aa = CS.refine(best, {c: 1.0 for c in mem}, Lk, D, 1.0, iters=int(os.environ.get('REF', 3)))
    if os.environ.get('FIX'):
        best, nf = CS.fix_gross(best, aa, Lk, D, thr=float(os.environ['FIX'])); print('   fixed', nf)
    print(k, 'clips', len(mem), 'pairs', len(P))
    SV = [float(x) for x in os.environ.get('SHIFTV', '').split(',') if x]  # speed-dependent heading lag (CHO fit)
    for c in mem: PL[c] = (k, best[c] + (SV[0] + SV[1] * (D[c][5] - D[c][0]) / 0.5 if SV else SHIFT), aa[c])
if os.environ.get('PSEUDO', '1') == '1':
    # pseudo-label round (CHO: start .880 -> .888, span .820 -> .838): refit each clip on frame neighbours of the
    # other unseen clips (val-val kNN, emb2), using their current line positions; own line kept as a weak candidate.
    from lfit import fit
    zz = np.load('knn_vv.npz', mmap_mode='r'); VI = np.asarray(zz['I'][:, :8]); VS = np.asarray(zz['S'][:, :8]).astype(np.float32)
    AUD = np.load(os.environ.get('AUD', '/Volumes/T9/f1-work/cho/aud_all_val.npy'), allow_pickle=True).item()
    st_ = np.concatenate([[0], np.cumsum(vc)])
    pos = np.full(st_[-1], np.nan); spd = np.full(st_[-1], np.nan)
    for c, (k, s0, a) in PL.items():
        pos[st_[c]:st_[c + 1]] = s0 + a * D[c]
        spd[st_[c]:st_[c + 1]] = np.interp(np.arange(vc[c]), np.arange(len(AUD[vid[c]])), AUD[vid[c]])
    rowk = np.array([PL[c][0] if c in PL else '' for c in range(len(vid))], dtype=object)[qcl]
    conf = {}
    for c, (k, s0, a) in PL.items():
        rr = np.arange(st_[c], st_[c + 1]); I = VI[rr]
        ok = (qcl[I] != c) & (rowk[I] == k) & np.isfinite(pos[I]) & (np.abs(spd[I] - spd[rr][:, None]) > 0.3)  # drop sister frames
        e = np.abs(pos[I] - pos[rr][:, None]); m = ok & (e < 40)
        conf[c] = np.median(e[m]) if m.sum() > 10 else 99
    thr = np.quantile(list(conf.values()), 0.9); good = np.zeros(len(vid), bool)
    for c, v in conf.items(): good[c] = v <= thr
    PL2 = {}
    for c, (k, s0, a) in PL.items():
        rr = np.arange(st_[c], st_[c + 1]); I = VI[rr]
        ok = (qcl[I] != c) & good[qcl[I]] & (rowk[I] == k) & np.isfinite(pos[I]) & (np.abs(spd[I] - spd[rr][:, None]) > 0.3)
        X = np.concatenate([np.where(ok, pos[I], 0), pos[rr][:, None]], 1)
        W = np.concatenate([np.exp((VS[rr] - 1) * 20) * ok, np.full((len(rr), 1), 0.3)], 1)
        r = fit(X, W, D[c], k, dur[vid[c]] - 0.02, scale=1.0, prior=30)
        PL2[c] = (k, r['s0'], r['a']) if r is not None else (k, s0, a)
    print('pseudo round refitted', len(PL2), flush=True); PL = PL2
for c, (k, s0, a) in PL.items():
    if True:
        cid = vid[c]; T = dur[cid] - 0.02; d = D[c]; tk = np.arange(len(d)) * 0.1
        dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
        fs = s_to_frac(k, s0); fe = s_to_frac(k, s0 + a * dT)
        fts = np.array([s_to_frac(k, s0 + a * x) for x in np.interp(TS * T, tk, d)])
        Pm = map_xy(k, np.clip(fts, 0, 1)); Pv = umeyama(vo_path(mo[cid], T), Pm)
        Pp = (1 - BL) * Pm + BL * Pv
        fs = float(np.clip(fs, 0, 1)); fe = float(np.clip(fe, fs, 1))
        O.at[cid, 'fraction_start'] = fs; O.at[cid, 'fraction_end'] = fe
        for i in range(6): O.at[cid, f'x{i+1}'] = Pp[i, 0]; O.at[cid, f'y{i+1}'] = Pp[i, 1]
O = O.reset_index()[pd.read_csv('sample_submission.csv').columns]
assert len(O) == 10440 and not O.isna().any().any() and O.clip_id.is_unique
O.to_csv(out, index=False); print('wrote', out)
