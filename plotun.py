import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fuse import *
R = pd.read_pickle('val_t3.pkl'); vo = np.load('vo_validation_t.npy', allow_pickle=True).item()
U = R[R.track.isin(UNSEEN)].sample(12, random_state=3)
fig, ax = plt.subplots(3, 4, figsize=(16, 12))
for a, r in zip(ax.ravel(), U.itertuples()):
    m = vo[r.clip_id]; P = integrate(m)[:, :2]
    f, xy, L = TR[r.track]
    s = np.linspace(r.fs, r.fe, 50); Q = map_xy(r.track, s)
    Pf = umeyama(P[::5], map_xy(r.track, np.linspace(r.fs, r.fe, len(P[::5]))))
    w = np.linspace(max(0, r.fs - 0.05), min(1, r.fe + 0.05), 200); W = map_xy(r.track, w)
    a.plot(W[:, 0], W[:, 1], 'lightgray', lw=6); a.plot(Q[:, 0], Q[:, 1], 'b-', lw=2); a.plot(Pf[:, 0], Pf[:, 1], 'r.-')
    c = vo_solve(m, r.T, k=r.track, fs=r.fs, win=60)['cost']
    a.set_title(f"{r.track[5:]} fs={r.fs:.3f} cost={c:.4f}"); a.axis('equal')
plt.tight_layout(); plt.savefig('unseen_plot.png', dpi=60)
