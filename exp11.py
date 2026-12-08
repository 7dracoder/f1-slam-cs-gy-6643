import pandas as pd, numpy as np, warnings, sys
warnings.filterwarnings('ignore')
tel = pd.read_csv('train_telemetry.csv')
g = {k: d for k, d in tel.groupby('clip_id')}
vo = np.load(sys.argv[1], allow_pickle=True).item()
E = []; Esc = []
for c, m in vo.items():
    if isinstance(m, list): m = m[0]
    d = g[c]; tt = d.t_s.values
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(d.x_m), np.diff(d.y_m)))])
    tk = np.arange(len(m) + 1) * .1; tr = np.interp(tk, tt, arc)
    dv = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))])
    if len(tr) < 51: continue
    E.append(dv[:51] - tr[:51])
    s = tr[50] / dv[50]; Esc.append(dv[:51] * s - tr[:51])
E = np.abs(np.array(E)); Esc = np.abs(np.array(Esc))
for i in (1, 2, 5, 10, 20, 30, 40, 50):
    print(i, 'abs cum err', E[:, i].mean().round(2), ' after scale-fit at 5s', Esc[:, i].mean().round(2))
