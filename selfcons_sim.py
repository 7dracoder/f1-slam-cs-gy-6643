"""Same clip-pair self-consistency as selfcons2.py, on the 1500 sim holdout clips, to map consistency to true error."""
import numpy as np, pandas as pd
from metric import TR
z = np.load('knn_sim2.npz'); tid, tc, hq = z['tid'], z['tc'], z['hq']
I, S = z['vvI'][:, :5], z['vvS'][:, :5].astype(np.float32)
st_all = np.concatenate([[0], np.cumsum(tc)]); clg = np.repeat(np.arange(len(tid)), tc)
qcl = clg[hq]; qfi = hq - st_all[qcl]
print('vvI index range', I.max(), len(hq))
A, B = [], []
for j in range(5):
    ok = (S[:, j] > 0.93) & (qcl[I[:, j]] != qcl)
    A.append(np.where(ok)[0]); B.append(I[ok, j])
A = np.concatenate(A); B = np.concatenate(B)
df = pd.DataFrame(dict(ca=qcl[A], cb=qcl[B], fa=qfi[A], fb=qfi[B])); df['off'] = df.fb - df.fa
stat = df.groupby(['ca', 'cb']).off.agg(['size', 'median', 'std'])
good = stat[(stat['size'] >= 6) & (stat['std'] < 2.5)]
df = df.join(good[['median']].rename(columns={'median': 'moff'}), on=['ca', 'cb'], how='inner')
df = df[(df.off - df.moff).abs() <= 3]
vo = np.load('vo_train.npy', allow_pickle=True).item()
t = pd.read_csv('train.csv').set_index('clip_id')
O = pd.read_pickle('sim_lfit.pkl').set_index('clip_id')
DN = {}
for c in O.index:
    m = vo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
    T = t.duration_s[c]; dT = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - tk[-1], 0)
    DN[c] = (tk, d / dT)
names = tid
df['a'] = names[df.ca]; df['b'] = names[df.cb]
df = df[df.a.isin(O.index) & df.b.isin(O.index)]
print('sim pairs', df.groupby(['a', 'b']).ngroups)
for v in ('old', 'new'):
    fs = O['fs_old'] if v == 'old' else O['fs']; fe = O['fe_old'] if v == 'old' else O['fe']
    def pos(c, i):
        tk, dn = DN[c]; return fs[c] + (fe[c] - fs[c]) * np.interp(i * 0.1, tk, dn)
    e = np.array([abs(pos(a, i) - pos(b, j)) * TR[O.track[a]][2] for a, b, i, j in zip(df.a, df.b, df.fa, df.fb)])
    pe = pd.Series(e).groupby([df.a.values, df.b.values]).median()
    print(v, 'median %.2f mean(cap60) %.2f' % (pe.median(), np.minimum(pe, 60).mean()),
          '| true es mean(cap100) %.2f ep %.2f' % (np.minimum(O['es_' + v], 100).mean(), np.minimum(O['ep_' + v], 60).mean()))
