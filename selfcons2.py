"""Clip-pair self-consistency. Keep val-val clip pairs with >=6 frame matches whose index offset is stable
(a real shared location), then compare the predicted positions of the matched frames.
usage: selfcons2.py sub.csv ..."""
import sys, numpy as np, pandas as pd, json
from metric import TR
from fuse import UNSEEN
zv = np.load('knn_vv.npz'); vid, vc = zv['vid'], zv['vc']
I, S = zv['I'][:, :5], zv['S'][:, :5].astype(np.float32)
cl = np.repeat(np.arange(len(vid)), vc); st = np.concatenate([[0], np.cumsum(vc)]); fi = np.arange(len(cl)) - st[cl]
dur = json.load(open('durations.json'))
A, B = [], []
for j in range(5):
    ok = (S[:, j] > 0.93) & (cl[I[:, j]] != cl)
    A.append(np.where(ok)[0]); B.append(I[ok, j])
A = np.concatenate(A); B = np.concatenate(B)
df = pd.DataFrame(dict(ca=cl[A], cb=cl[B], fa=fi[A], fb=fi[B])); df['off'] = df.fb - df.fa
g = df.groupby(['ca', 'cb'])
stat = g.off.agg(['size', 'median', 'std'])
good = stat[(stat['size'] >= 6) & (stat['std'] < 2.5)]
df = df.join(good[['median']].rename(columns={'median': 'moff'}), on=['ca', 'cb'], how='inner')
df = df[(df.off - df.moff).abs() <= 3]
vo = np.load('vo_validation.npy', allow_pickle=True).item()
DN = np.zeros(len(cl))
for ci, c in enumerate(vid):
    m = vo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
    Tc = dur[c] - 0.02; dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(Tc - tk[-1], 0)
    DN[st[ci]:st[ci] + vc[ci]] = np.interp(np.arange(vc[ci]) * 0.1, tk, d) / dT
print('pairs kept', len(good), 'matches', len(df))
for f in sys.argv[1:]:
    s = pd.read_csv(f).set_index('clip_id').loc[vid]
    trk = s.track.values; fs, fe = s.fraction_start.values, s.fraction_end.values
    T = np.array([dur[c] - 0.02 for c in vid])
    pos = lambda c, i: fs[c] + (fe - fs)[c] * DN[st[c] + i]
    same = trk[df.ca] == trk[df.cb]
    d = df[same]; L = np.array([TR[k][2] for k in trk[d.ca]])
    e = np.abs(pos(d.ca.values, d.fa.values) - pos(d.cb.values, d.fb.values)) * L
    pe = pd.DataFrame(dict(ca=d.ca.values, cb=d.cb.values, e=e)).groupby(['ca', 'cb']).e.median()
    uns = np.isin(trk[pe.index.get_level_values(0)], list(UNSEEN))
    for nm, m in (('seen', ~uns), ('unseen', uns)):
        x = pe.values[m]
        print(f.split('/')[-1], nm, 'clip-pairs', len(x), 'track-agree %.3f' % same.mean(), 'median %.2f mean(cap60) %.2f frac>25 %.3f' % (np.median(x), np.minimum(x, 60).mean(), (x > 25).mean()))
