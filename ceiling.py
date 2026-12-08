"""Physical-oracle ceiling: span and path predicted from the car's own speed channel with exact fs.
Shows how much of the score is lost to position-label noise that no video model can see."""
import pandas as pd, numpy as np, unicodedata, warnings
warnings.filterwarnings('ignore')
from metric import *
tel = pd.read_csv('train_telemetry.csv'); t = pd.read_csv('train.csv')
t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
g = {k: d for k, d in tel.groupby('clip_id')}
TS = np.array([.25, .35, .45, .55, .65, .75]); out = []
for _, r in t.sample(1500, random_state=2).iterrows():
    d = g[r.clip_id]; tt = d.t_s.values; T = tt[-1]; k = r.track; L = TR[k][2]
    Q = np.stack([np.interp(TS * T, tt, d.x_m), np.interp(TS * T, tt, d.y_m)], 1)
    sp = np.concatenate([[0], np.cumsum((d.speed_mps.values[1:] + d.speed_mps.values[:-1]) / 2 * np.diff(tt))])
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_m), np.diff(d.y_m)))])
    for sc in (1.0, arc[-1] / sp[-1]):
        pass
    span_p = sp[-1] / L; span_t = r.fraction_end - r.fraction_start
    ep = abs(span_p - span_t) * L
    # path: exact fs, speed shape, predicted span
    fr = r.fraction_start + np.interp(TS * T, tt, sp) / L
    # robust: also scale speed to median ratio
    out.append(dict(ep=ep, sn=max(0, 1 - ep / 60), sp=s_path(map_xy(k, fr), Q), ratio=arc[-1] / sp[-1]))
O = pd.DataFrame(out)
print(O.describe().round(4))
c = O.ratio.median()
print('median arc/speed ratio', c)
