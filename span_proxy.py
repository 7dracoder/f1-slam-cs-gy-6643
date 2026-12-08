"""Which distance source is better on val seen clips? Proxy: agreement with the retrieval-only span
(kNN positions of the first 25% and last 25% frames, local line fits). Checked on the lap-honest sim where the
truth is known. usage: span_proxy.py"""
import glob, json, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit, vo_dist, F, TRK
from fuse import UNSEEN
C = '/Volumes/T9/f1-work/cho/'
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
SL = np.load(C + 'samelap.npy', allow_pickle=True).item()
import os
A = [np.load(f + '.npz', mmap_mode='r') for f in os.environ.get('KNNS', 'knn_v1,/Volumes/T9/f1-work/knn3_v1').split(',')]
tid, tc = A[0]['tid'], A[0]['tc']; cl = np.repeat(np.arange(len(tid)), tc)
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
tix = {c: i for i, c in enumerate(tid)}


def knn_span(rows, key, k, d, T, bad=()):
    L = TR[k][2]; Xs, Ws = [], []
    badidx = np.array([tix[b] for b in bad], int)
    for z in A:
        I = np.asarray(z[key + 'I'][rows, :32]); S = np.asarray(z[key + 'S'][rows, :32]).astype(np.float32)
        ok = (Tg[I] == k) & ~np.isin(cl[I], badidx); W = np.exp((S - 1) * 20) * ok
        o = np.argsort(-W, 1)[:, :8]
        Xs.append(np.take_along_axis(np.where(ok, Fg[I] * L, 0), o, 1)); Ws.append(np.take_along_axis(W, o, 1))
    X = np.concatenate(Xs, 1); W = np.concatenate(Ws, 1); n = len(rows)
    w0 = np.arange(n) < 0.25 * n; w1 = np.arange(n) >= 0.75 * n
    r0 = fit(X, W * w0[:, None], d, k, T); r1 = fit(X, W * w1[:, None], d, k, T)
    if r0 is None or r1 is None: return np.nan
    p0 = r0['s0']; p1 = r1['s0'] + r1['a'] * d[n - 1]
    return p1 - p0  # retrieval distance from first to last frame


def dist_to_last(m, n):
    d = vo_dist(m, n); return d[n - 1]


def run(nm, clips, rows_of, trk, key, sources, Tof, truth=None, bad_of=None):
    rec = []
    for c in clips:
        k = trk[c]; rr = rows_of[c]; n = len(rr)
        dref = vo_dist(sources[0][1][c], n)
        ks = knn_span(rr, key, k, dref, Tof(c), bad_of(c) if bad_of else ())
        if not np.isfinite(ks): continue
        row = dict(ks=ks, k=k, clip=c)
        for sn, src in sources: row[sn] = dist_to_last(src[c], n)
        if truth: row['true'] = truth(c, n)
        rec.append(row)
    R = pd.DataFrame(rec)
    out = {sn: np.median(np.abs(R[sn] - R.ks)) for sn, _ in sources}
    print(nm, 'n', len(R), 'median |src - knn span|:', {a: round(b, 2) for a, b in out.items()})
    if os.environ.get('SPREAD') and not truth:
        As = [np.load(f, allow_pickle=True).item() for f in sorted(glob.glob(C + 'aud_full_e80_s?_val.npy')) + sorted(glob.glob(C + 'aud_all_tm_s?_val.npy'))]
        sp = []
        for c in [c for c in clips][:len(R)]:
            pass
        cl_ = [c for c in clips]
        spd = {}
        for c in cl_:
            n = min(len(A[c]) for A in As); tot = np.array([A[c][:n].sum() for A in As]); spd[c] = tot.std() / tot.mean()
        R['spread'] = [spd[c] for c in R['clip']]
        for lo, hi in ((0, .01), (.01, .02), (.02, .03), (.03, .06), (.06, 9)):
            m = (R.spread >= lo) & (R.spread < hi)
            print('   spread %.2f-%.2f n %4d  |vo-knn| %.1f  |audio-knn| %.1f' % (lo, hi, m.sum(), np.median(np.abs(R.vo[m] - R.ks[m])), np.median(np.abs(R.audio[m] - R.ks[m]))))
    if os.environ.get('CARS') and not truth:
        cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); lab = dict(zip(cz['ids'], cz['lab']))
        V = pd.Series(cz['lab'][np.array([s == 'validation' for s in np.load('/Volumes/T9/f1-work/clipemb.npz')['split']])]).value_counts()
        Tn = pd.Series(cz['lab'][np.array([s == 'train' for s in np.load('/Volumes/T9/f1-work/clipemb.npz')['split']])]).value_counts()
        share = (V / (V + Tn.reindex(V.index).fillna(0))).to_dict()
        R['vshare'] = [share[lab[c]] for c in R['clip']]
        for nm_, m in (('train-like cars', R.vshare < 0.5), ('val-only cars', R.vshare >= 0.5)):
            print('   %s n %d ' % (nm_, m.sum()) + ' '.join('%s %.2f' % (sn, np.median(np.abs(R[sn][m] - R.ks[m]))) for sn, _ in sources))
    if os.environ.get('PERK'):
        print(pd.DataFrame({sn: (R[sn] - R.ks).abs().groupby(R.k).median() for sn, _ in sources}).round(1).to_string())
    if truth: print('   median |src - true|:', {sn: round(np.median(np.abs(R[sn] - R.true)), 2) for sn, _ in sources}, 'knn vs true %.2f' % np.median(np.abs(R.ks - R.true)))


tel = np.load('tel10.npy', allow_pickle=True).item()
hq = np.asarray(A[0]['hq']); qcl = cl[hq]; rows = {}
for r, ci in enumerate(qcl): rows.setdefault(tid[ci], []).append(r)
rows = {c: np.array(v) for c, v in rows.items()}
vl = {}
for f in glob.glob(C + 'vo_train_lap*.npy'): vl.update(np.load(f, allow_pickle=True).item())
hl = np.load(C + 'hyb_lap_1.0.npy', allow_pickle=True).item()
HID = {'2025_british', '2025_hungarian', '2025_spanish'}
cs = [c for c in rows if t.track[c] not in HID]


def truth(c, n):
    T = tel[c]; m = min(n, len(T)); return np.hypot(np.diff(T[:m, 0]), np.diff(T[:m, 1])).sum()
run('sim lap-honest', cs, rows, t.track.to_dict(), 'h', [('vo', vl), ('audio', hl)], lambda c: t.duration_s[c], truth, lambda c: SL.get(c, set()))
dur = json.load(open('durations.json'))
vid, vc = A[0]['vid'], A[0]['vc']; st = np.concatenate([[0], np.cumsum(vc)])
vrows = {c: np.arange(st[i], st[i + 1]) for i, c in enumerate(vid)}
sub = pd.read_csv('sub_A1.csv').set_index('clip_id')
vv = np.load('vo_validation.npy', allow_pickle=True).item(); hv = np.load(C + 'hyb_val_ens10.npy', allow_pickle=True).item()
seen = [c for c in vid if sub.track[c] not in UNSEEN and (not os.environ.get("HALF") or int(c[:6], 16) % 2 == 0)]
seen = list(np.random.RandomState(0).choice(seen, 1500, replace=False))
srcs = [('vo', vv), ('audio', hv)]
for i, f in enumerate([x for x in os.environ.get('MIX', '').split(',') if x]):
    srcs.append((f'mix{i}', np.load(f, allow_pickle=True).item()))
run('val seen', seen, vrows, sub.track.to_dict(), 'v', srcs, lambda c: dur[c] - 0.02)
