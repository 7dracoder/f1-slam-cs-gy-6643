"""path blend weight per group (seen / hidden) on the sim, using fuse+refine output and noisy VO."""
from fuse import *
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
tel = pd.read_csv('train_telemetry.csv'); g = {k: d for k, d in tel.groupby('clip_id')}
vo = np.load('vo_train_n0.01_0.02.npy', allow_pickle=True).item()
R = pd.read_pickle('sim_R3.pkl'); HID = ['2025_british', '2025_hungarian', '2025_spanish']
W = [0, .5, .75, .85, .95, 1]
res = {h: {w: [] for w in W} for h in (False, True)}
for _, r in R.iterrows():
    tr = t.loc[r.clip_id]
    if r.track != tr.track: continue
    d = g[r.clip_id]; Tt = d.t_s.values[-1]
    Q = np.stack([np.interp(TS * Tt, d.t_s, d.x_m), np.interp(TS * Tt, d.t_s, d.y_m)], 1)
    Pm = map_xy(r.track, np.clip(r.fts, 0, 1)); Pv = umeyama(vo_path(vo[r.clip_id], r['T']), Pm)
    for w in W: res[tr.track in HID][w].append(s_path((1 - w) * Pm + w * Pv, Q))
for h in res: print('hidden' if h else 'seen', {w: round(np.mean(v), 4) for w, v in res[h].items()})
