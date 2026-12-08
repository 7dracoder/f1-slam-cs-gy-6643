"""Transductive per-car audio check/calibration. On seen val clips the retrieval span (kNN positions of the first
and last 25% of frames) is an independent distance measurement. Per car cluster: median(knn_span / audio_dist).
If clusters differ (team gearing/engine), scale that car's audio speed for all its clips (seen and unseen).
usage: aud_carcal.py aud_in.npy aud_out.npy   (also prints the same statistic on the lap-honest sim with truth)"""
import os, sys, json, glob, numpy as np, pandas as pd, unicodedata
from metric import TR
from lfit import fit, vo_dist, F, TRK
from fuse import UNSEEN
A_in, A_out = sys.argv[1], sys.argv[2]
KN = ['/Volumes/T9/f1-work/knn3_v1', '/Volumes/T9/f1-work/knn4_v1', '/Volumes/T9/f1-work/knn5_v1']
Z = [np.load(f + '.npz', mmap_mode='r') for f in KN]
tid, tc, vid, vc = Z[0]['tid'], Z[0]['tc'], Z[0]['vid'], Z[0]['vc']
cl = np.repeat(np.arange(len(tid)), tc)
Fg = np.concatenate([F[c][:n] for c, n in zip(tid, tc)]); Tg = np.array([TRK[c] for c in tid])[cl]
VI = [np.asarray(z['vI'][:, :8]) for z in Z]; VS = [np.asarray(z['vS'][:, :8]).astype(np.float32) for z in Z]
st = np.concatenate([[0], np.cumsum(vc)])
dur = json.load(open('durations.json')); sub = pd.read_csv('sub_A6.csv').set_index('clip_id')
AUD = np.load(A_in, allow_pickle=True).item()
cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
rows = []
for ci, c in enumerate(vid):
    k = sub.track[c]
    if k in UNSEEN or (os.environ.get("HALF") and int(c[:6], 16) % 2 == 0): continue
    rr = np.arange(st[ci], st[ci + 1]); n = len(rr); L = TR[k][2]
    p = AUD[c]; d = np.concatenate([[0], np.cumsum(0.05 * (p[:-1] + p[1:]))])[:n]
    if len(d) < n: continue
    X = np.concatenate([np.where(Tg[I[rr]] == k, Fg[I[rr]] * L, 0) for I in VI], 1)
    W = np.concatenate([np.exp((S[rr] - 1) * 20) * (Tg[I[rr]] == k) for I, S in zip(VI, VS)], 1)
    T = dur[c] - 0.02; w0 = np.arange(n) < 0.25 * n; w1 = np.arange(n) >= 0.75 * n
    r0 = fit(X, W * w0[:, None], d, k, T); r1 = fit(X, W * w1[:, None], d, k, T)
    if r0 is None or r1 is None: continue
    ks = (r1['s0'] + r1['a'] * d[n - 1]) - r0['s0']
    if d[n - 1] > 50: rows.append((c, CAR[c], ks / d[n - 1]))
R = pd.DataFrame(rows, columns=['c', 'lab', 'r'])
g = R.groupby('lab').r.agg(['median', 'size', lambda x: x.std() / np.sqrt(len(x))])
g.columns = ['factor', 'n', 'se']
print(g.round(4).to_string())
print('spread of cluster factors (n>=30): %.4f' % g[g.n >= 30].factor.std())
glob_med = R.r.median(); print('global median knn/audio %.4f' % glob_med)
KB = 0.9975  # retrieval span bias vs truth, measured on the lap-honest sim (knnspan_bias.py)
MINN = int(os.environ.get('MINN', 30))
spl = np.load('/Volumes/T9/f1-work/clipemb.npz')['split']
Vn = pd.Series(cz['lab'][spl == 'validation']).value_counts(); Tn = pd.Series(cz['lab'][spl == 'train']).value_counts()
share = (Vn / (Vn + Tn.reindex(Vn.index).fillna(0))).to_dict()
# only cars that are rare in train: the audio model has not learned their engine/gearing
fac = {lab: row.factor / KB for lab, row in g.iterrows() if row.n >= MINN and share.get(lab, 0) >= float(os.environ.get('VSH', 0.5))}
print('calibrated clusters', {k: round(v, 4) for k, v in fac.items()})
out = {c: (p * fac.get(CAR[c], 1.0)).astype(np.float32) for c, p in AUD.items()}
np.save(A_out, out, allow_pickle=True); print('wrote', A_out)
