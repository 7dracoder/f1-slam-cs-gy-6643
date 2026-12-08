from metric import *
t = pd.read_csv('train.csv'); tel = pd.read_csv('train_telemetry.csv')
t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s))
tel = tel.merge(t[['clip_id', 'track']], on='clip_id')
ho = set(t.clip_id.sample(1500, random_state=1))
tr = tel[~tel.clip_id.isin(ho)]
B = 2000; PROF = {}
for k, d in tr.groupby('track'):
    b = (d.track_fraction.values * B).astype(int).clip(0, B - 1)
    s = np.bincount(b, d.speed_mps.values, B); c = np.bincount(b, None, B)
    idx = np.arange(B)
    PROF[k] = np.interp(idx, idx[c > 0], (s / np.maximum(c, 1))[c > 0])
np.save('prof.npy', PROF, allow_pickle=True)
TS = np.array([.25, .35, .45, .55, .65, .75]); g = tel.groupby('clip_id')


def fr_of_t(track, fs, T, n=400):
    L = TR[track][2]; v = PROF[track]; f = fs; out = [f]; dt = T / n
    for i in range(n):
        f = f + v[min(int(f * B), B - 1)] * dt / L; out.append(f)
    return np.linspace(0, T, n + 1), np.array(out)


E1 = []; SP = []; SC = []
for _, row in t[t.clip_id.isin(ho)].iterrows():
    d = g.get_group(row.clip_id); T = d.t_s.values[-1]; L = TR[row.track][2]
    tt, ff = fr_of_t(row.track, row.fraction_start, T)
    E1.append(L * abs(ff[-1] - row.fraction_end))
    Q = np.stack([np.interp(TS * T, d.t_s, d.x_m), np.interp(TS * T, d.t_s, d.y_m)], 1)
    fr = row.fraction_start + (np.interp(TS * T, tt, ff) - row.fraction_start) * (row.fraction_end - row.fraction_start) / (ff[-1] - row.fraction_start)
    SP.append(s_path(map_xy(row.track, fr), Q))
    SC.append(s_path(map_xy(row.track, np.interp(TS * T, tt, ff)), Q))
E1 = np.array(E1)
print('span err m median', np.median(E1), 'mean', E1.mean(), 's_span', np.mean(np.maximum(0, 1 - E1 / 60)))
print('path w/ profile+true end', np.mean(SP), ' profile only', np.mean(SC))
