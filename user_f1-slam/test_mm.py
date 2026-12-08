import sys
from mapmatch import *

tel = np.load('tel10.npy', allow_pickle=True).item()
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
ho = t[t.clip_id.isin(set(t.clip_id.sample(1500, random_state=1)))].sample(300, random_state=0)
noise = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
rng = np.random.RandomState(0)


def rel(a, b):
    th = np.deg2rad(a[2]); c, s = np.cos(th), np.sin(th)
    dx, dy = b[0] - a[0], b[1] - a[1]
    return [c * dx + s * dy, -s * dx + c * dy, np.deg2rad(b[2] - a[2])]


E = []; ok = []
for _, r in ho.iterrows():
    d = tel[r.clip_id]
    m = np.array([rel(d[i], d[i + 1]) for i in range(len(d) - 1)])
    m[:, 2] += rng.randn(len(m)) * noise
    res = match(m, [r.track])
    c, k, s0, a = res[0]
    L = MAPS[k][2]
    E.append(abs(s0 - r.fraction_start * L))
    res3 = match(m, sorted(TR))
    ok.append(res3[0][1] == r.track)
E = np.array(E)
print('start err median', np.median(E), 'p<20m', (E < 20).mean(), 'p<100', (E < 100).mean(), 'trackID among all', np.mean(ok))
