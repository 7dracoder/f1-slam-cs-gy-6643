from fuse import *
t = pd.read_csv('train.csv'); t['track'] = t.track.map(lambda s: unicodedata.normalize('NFC', s)); t = t.set_index('clip_id')
vo = np.load('vo_train.npy', allow_pickle=True).item()
R3 = pd.read_pickle('sim_R3.pkl'); R2 = pd.read_pickle('sim_R2.pkl').set_index('clip_id')
X, Y = [], []
for _, r in R3.iterrows():
    tr = t.loc[r.clip_id]
    if r.track != tr.track or tr.track in ['2025_british', '2025_hungarian', '2025_spanish']: continue
    L = TR[tr.track][2]
    m = vo[r.clip_id]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); T = r['T']
    raw = d[-1] + (d[-1] - d[-2]) / 0.1 * max(T - 0.1 * (len(d) - 1), 0)
    r2 = R2.loc[r.clip_id]
    X.append([(r.fe - r.fs) * L, raw, (r2.fe - r2.fs) * L]); Y.append((tr.fraction_end - tr.fraction_start) * L)
X, Y = np.array(X), np.array(Y)
n = len(Y); idx = np.random.RandomState(0).permutation(n); h = n // 2
sc = lambda p: np.maximum(0, 1 - np.abs(p - Y[te]) / 60).mean()
for name, cols in [('prop', [0]), ('raw', [1]), ('fuse', [2]), ('prop+raw', [0, 1]), ('all', [0, 1, 2])]:
    res = []
    for tr_, te in [(idx[:h], idx[h:]), (idx[h:], idx[:h])]:
        A = X[tr_][:, cols]; w = np.linalg.lstsq(A, Y[tr_], rcond=None)[0]
        res.append(sc(X[te][:, cols] @ w))
    print(name, np.round(np.mean(res), 4), 'w', np.round(w, 3))
