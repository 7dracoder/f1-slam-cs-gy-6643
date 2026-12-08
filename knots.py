import pandas as pd, numpy as np
tel = pd.read_csv('train_telemetry.csv', nrows=200000)
for c, d in list(tel.groupby('clip_id'))[:3]:
    x, y, s, h = d.x_m.values, d.y_m.values, d.speed_mps.values, d.heading_deg.values
    st = np.hypot(np.diff(x), np.diff(y))
    print(c, 'steps', np.round(st[:60], 3))
    print('speed', np.round(s[:60], 2))
    print('heading', np.round(h[:40], 2))
    acc = np.abs(np.diff(st)); print('knots (|dstep|>2mm) idx', np.where(acc > 0.002)[0][:40])
