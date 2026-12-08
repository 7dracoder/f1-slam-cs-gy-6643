from fuse import *
t = pd.read_csv('train.csv').set_index('clip_id'); tel = pd.read_csv('train_telemetry.csv'); g = {k: d for k, d in tel.groupby('clip_id')}
vo = np.load('vo_train.npy', allow_pickle=True).item()
R = pd.read_pickle('sim_R3.pkl')
res = {w: [] for w in [0, .5, .65, .75, .85, 1]}
for _, r in R.iterrows():
    d = g[r.clip_id]; Tt = d.t_s.values[-1]
    Q = np.stack([np.interp(TS * Tt, d.t_s, d.x_m), np.interp(TS * Tt, d.t_s, d.y_m)], 1)
    Pm = map_xy(r.track, np.clip(r.fts, 0, 1)); Pv = umeyama(vo_path(vo[r.clip_id], r['T']), Pm)
    for w in res: res[w].append(s_path((1 - w) * Pm + w * Pv, Q))
print({w: round(np.mean(v), 4) for w, v in res.items()})
