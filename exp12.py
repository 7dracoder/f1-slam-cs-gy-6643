import pandas as pd, numpy as np, warnings, sys
warnings.filterwarnings('ignore')
tel = pd.read_csv('train_telemetry.csv')
g = {k: d for k, d in tel.groupby('clip_id')}
vo = np.load(sys.argv[1], allow_pickle=True).item()
R = []; RT = []
for c, m in vo.items():
    if isinstance(m, list): m = m[0]
    d = g[c]; tt = d.t_s.values
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_m), np.diff(d.y_m)))])
    tk = np.arange(len(m) + 1) * .1; tr = np.diff(np.interp(tk, tt, arc))
    st = np.hypot(m[:, 0], m[:, 1])
    if len(st) < 40: continue
    R.append(st[:40] - tr[:40]); RT.append(tr[:40])
R = np.array(R); RT = np.array(RT)
print('signed mean step err first 12', R.mean(0)[:12].round(3))
print('abs mean step err first 12', np.abs(R).mean(0)[:12].round(3))
print('true step mean', RT.mean(0)[:12].round(2))
print('steps 20-40 signed', R.mean(0)[20:40].mean().round(3), 'abs', np.abs(R[:, 20:40]).mean().round(3))
# autocorrelation of step error
e = R[:, 5:40]; e = e - e.mean(1, keepdims=True)
for lag in (1, 2, 3, 5):
    print('autocorr lag', lag, np.mean([np.corrcoef(x[:-lag], x[lag:])[0, 1] for x in e]).round(3))
