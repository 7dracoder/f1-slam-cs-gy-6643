"""Is VO heading scaled wrong on unseen clips? best heading gain per clip at its placement window."""
from fuse import *
R = pd.read_pickle('val_t3.pkl'); vo = np.load('vo_validation_t.npy', allow_pickle=True).item()
G = np.linspace(0.6, 1.6, 21)
for nm, S in [('seen', R[~R.track.isin(UNSEEN)].sample(300, random_state=0)), ('unseen', R[R.track.isin(UNSEEN)].sample(300, random_state=0))]:
    best_g, c1, cb = [], [], []
    for r in S.itertuples():
        m = vo[r.clip_id]; sg, mth, L, fr = MAPS[r.track]
        d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); th = integrate(m)[:, 2]
        s0s = np.arange(max(0, r.fs * L - 100), min(L - d[-1] - 1, r.fs * L + 100), 2)
        if len(s0s) == 0: continue
        idx = ((s0s[:, None] + d[None]) / DS).astype(int).clip(0, len(sg) - 1)
        mt = mth[idx]
        cs = []
        for g in G:
            rr = mt - g * th[None]; cs.append(((rr - rr.mean(1, keepdims=True)) ** 2).mean(1).min())
        cs = np.array(cs); best_g.append(G[cs.argmin()]); c1.append(cs[np.argmin(np.abs(G - 1))]); cb.append(cs.min())
    print(nm, 'best gain median', np.median(best_g).round(3), 'IQR', np.percentile(best_g, [25, 75]).round(3), 'cost g=1', np.median(c1).round(5), 'cost best g', np.median(cb).round(5))
