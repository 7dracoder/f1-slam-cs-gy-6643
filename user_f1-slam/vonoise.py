"""make noisy copies of held-out VO and report window-min heading cost at true start
(to match the val level). usage: vonoise.py sigma_th sigma_scale"""
import sys
from fuse import *
st, ss = float(sys.argv[1]), float(sys.argv[2])
vo = np.load('vo_train_b.npy', allow_pickle=True).item()
rng = np.random.RandomState(0); out = {}
for c, m in vo.items():
    m = m.copy()
    m[:, 2] += rng.randn(len(m)) * st
    m[:, :2] *= 1 + rng.randn() * ss
    out[c] = m
np.save(f'vo_train_n{st}_{ss}.npy', out, allow_pickle=True)
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
cs = []
for c in list(out)[:400]:
    r = t.loc[c]; D = vo_solve(out[c], r.duration_s, k=r.track, fs=r.fraction_start, win=60); cs.append(D['cost'])
print(st, ss, 'window-min cost median', np.median(cs).round(5))
