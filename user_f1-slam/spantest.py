from fuse import *
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
vo = np.load('vo_train.npy', allow_pickle=True).item()
R = pd.read_pickle('sim_R3.pkl')
E = {'prop': [], 'raw': [], 'mix': []}
for _, r in R.iterrows():
    tr = t.loc[r.clip_id]
    if r.track != tr.track: continue
    L = TR[tr.track][2]; true = (tr.fraction_end - tr.fraction_start) * L
    m = vo[r.clip_id]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); T = r['T']
    raw = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - 0.1 * (len(d) - 1), 0)
    prop = (r.fe - r.fs) * L
    E['prop'].append(abs(prop - true)); E['raw'].append(abs(raw - true)); E['mix'].append(abs((prop + raw) / 2 - true))
for k, v in E.items():
    v = np.array(v); print(k, 'median', np.median(v).round(2), 's_span', np.maximum(0, 1 - v / 60).mean().round(4))
