"""Distribution of per-clip VO/true distance ratio on held-out circuits; how it relates to speed."""
import sys, glob, numpy as np, pandas as pd, unicodedata
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); trk = dict(zip(t.clip_id, t.track))
tel = np.load('tel10.npy', allow_pickle=True).item()
vo = {}
for f in sorted(glob.glob(sys.argv[1])): vo.update(np.load(f, allow_pickle=True).item())
rows = []
for c, m in vo.items():
    T = tel[c]; n = min(len(m), len(T) - 1)
    st = np.hypot(np.diff(T[:n + 1, 0]), np.diff(T[:n + 1, 1])); sv = np.hypot(m[:n, 0], m[:n, 1])
    rows.append(dict(k=trk[c], r=sv.sum() / st.sum(), v=st.mean() / 0.1, frac=T[0, 4],
                     r_slow=sv[st < 4].sum() / max(st[st < 4].sum(), 1e-6) if (st < 4).sum() > 3 else np.nan,
                     r_fast=sv[st > 7].sum() / max(st[st > 7].sum(), 1e-6) if (st > 7).sum() > 3 else np.nan))
R = pd.DataFrame(rows)
for k, X in R.groupby('k'):
    print(k, 'ratio q', X.r.quantile([.05, .25, .5, .75, .95]).round(3).tolist(), 'slow %.3f fast %.3f' % (X.r_slow.median(), X.r_fast.median()))
    X = X.copy(); X['fb'] = (X.frac * 10).astype(int)
    print('   by lap tenth', X.groupby('fb').r.median().round(3).tolist())
