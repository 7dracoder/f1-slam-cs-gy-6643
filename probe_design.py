"""Expected s_path on train for two probe paths under metric variants.
A: len = 6-point polyline, RMSE over points (current metric.py)
B: len = full clip arc length
C: A but RMSE over coordinates (/sqrt2)
D: B and per-coordinate RMSE"""
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from metric import umeyama, path_len
tel = pd.read_csv('train_telemetry.csv')
TS = np.array([.25, .35, .45, .55, .65, .75])
const = np.stack([np.zeros(6), np.zeros(6)], 1) + np.array([[0, 0]]) + 1e-9 * np.arange(6)[:, None]
line = np.stack([np.arange(6.), np.zeros(6)], 1)
res = []
for c, d in list(tel.groupby('clip_id'))[::5]:
    tt = d.t_s.values; T = tt[-1]
    Q = np.stack([np.interp(TS * T, tt, d.x_m), np.interp(TS * T, tt, d.y_m)], 1)
    full = np.hypot(np.diff(d.x_m), np.diff(d.y_m)).sum(); six = path_len(Q)
    row = []
    for P in (const, line):
        F = umeyama(P, Q); se = ((F - Q) ** 2).sum(1).mean()
        for ln, div in ((six, 1), (full, 1), (six, 2), (full, 2)):
            row.append(max(0, 1 - np.sqrt(se / div) / max(ln, 5) / 0.2))
    res.append(row)
R = np.array(res).mean(0)
for i, v in enumerate('ABCD'):
    print(v, 'E_const %.4f E_line %.4f  diff*0.5 = %.4f' % (R[i], R[4 + i], 0.5 * (R[4 + i] - R[i])))
