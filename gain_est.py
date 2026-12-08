"""Per-circuit VO gain from the map: per-clip heading-profile match with a wide alpha scan; robust centre over
clips; compare with the true gain (true dist / VO dist). Light: uses tel10.npy (0.1 s poses), 4 workers.
env VO=glob of VO dicts, OUT=pickle path"""
import glob, os, numpy as np, pandas as pd, unicodedata
from mapmatch import match
from joblib import Parallel, delayed
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item()
vo = {}
for f in sorted(glob.glob(os.environ.get('VO', '/Volumes/T9/f1-work/cho/vo_train_cho*.npy'))): vo.update(np.load(f, allow_pickle=True).item())
vo = {c: (m[0] if isinstance(m, list) else m) for c, m in vo.items()}
AL = np.arange(0.75, 1.30, 0.025)


def one(c, m, k, T10):
    r = match(m, [k], alphas=AL)[0]
    n = min(len(m), len(T10) - 1)
    arc = np.hypot(np.diff(T10[:n + 1, 0]), np.diff(T10[:n + 1, 1])).sum(); dv = np.hypot(m[:n, 0], m[:n, 1]).sum()
    return dict(c=c, k=k, cost=r[0], a=r[3], true=arc / dv, turn=abs(np.sum(m[:, 2])))


R = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(c, vo[c], t.track[c], tel[c]) for c in vo))
R.to_pickle(os.environ.get('OUT', '/Volumes/T9/f1-work/cho/gain_est.pkl'))
for k, X in R.groupby('k'):
    q = X[(X.turn > 0.5)]
    w = 1 / (q.cost + 1e-3)
    print(k, 'true gain med %.3f | est med %.3f wmean(turny) %.3f  n %d  est/true %.3f' % (
        X.true.median(), X.a.median(), np.average(q.a, weights=w) if len(q) else np.nan, len(X), X.a.median() / X.true.median()))
