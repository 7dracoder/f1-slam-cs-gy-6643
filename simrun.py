"""Honest-ish offline sim: 1500 held-out train clips as 'val', 3 tracks hidden from DB."""
import sys
import os; sys.argv = [sys.argv[0], os.environ.get('SIMTAG', 'sim')] + sys.argv[1:]
import solve
from solve import *
import fuse
from fuse import vo_solve, vo_path
import propagate as PR

HIDDEN = ['2025_british', '2025_hungarian', '2025_spanish']
fuse.UNSEEN = HIDDEN
QT = float(os.environ.get("QT", 0.6))
WIN = 60
ITERS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
vo = np.load('vo_train.npy', allow_pickle=True).item()
hq, hI, hS = z['hq'], z['hI'], z['hS']
clip_of = np.repeat(np.arange(len(tid)), tc)
order = []; rows_of = {}
for r, gi in enumerate(hq):
    ci = clip_of[gi]
    if ci not in rows_of: rows_of[ci] = []; order.append(ci)
    rows_of[ci].append(r)
vid = np.array([tid[ci] for ci in order]); vc = np.array([len(rows_of[ci]) for ci in order])
assert all(np.diff(rows_of[ci]).max(initial=1) == 1 for ci in order)

# stage 1: kNN vs train DB (hidden tracks removed)
R1 = []
for ci, c in zip(order, vid):
    rr = rows_of[ci]; T = dur_of[c]
    k, fs, fe, fts, q = solve_clip(hI[rr], hS[rr], len(rr), T)
    R1.append(dict(clip_id=c, track=k, fs=fs, fe=fe, fts=fts, q=q, T=T))
R1 = pd.DataFrame(R1)
# stage 2: fuse (f2 rule)
R2 = []
for _, r in R1.iterrows():
    m = vo[r.clip_id]; T = r['T']
    if r.q >= QT:
        D = vo_solve(m, T, k=r.track, fs=r.fs)
        R2.append(dict(clip_id=r.clip_id, track=r.track, fs=D['fs'], fe=D['fs'] + (r.fe - r.fs), fts=D['fts'], src='D', q=r.q, T=T))
    else:
        G = vo_solve(m, T, tracks=[r.track] + HIDDEN)
        R2.append(dict(clip_id=r.clip_id, track=G['track'], fs=G['fs'], fe=G['fe'], fts=G['fts'], src='G', q=r.q, T=T))
R2 = pd.DataFrame(R2)
# stage 3: propagate
TF, TT = PR.train_labels(tid, tc)
LOCK = len(sys.argv) > 3 and sys.argv[3] == 'lock'
R3 = PR.run(R2, vid, vc, z['vvI'], z['vvS'], hI, hS, TF, TT, vo, ITERS, verbose=False, lock=LOCK)

row_of = t.set_index('clip_id')


def score(R, name):
    out = []
    for _, r in R.iterrows():
        tr = row_of.loc[r.clip_id]; d = g[r.clip_id]; Tt = d.t_s.values[-1]
        Q = np.stack([np.interp(TS * Tt, d.t_s, d.x_m), np.interp(TS * Tt, d.t_s, d.y_m)], 1)
        fs, fe = np.clip(r.fs, 0, 1), np.clip(r.fe, 0, 1)
        L = TR[tr.track][2]; ok = r.track == tr.track
        es = L * abs(fs - tr.fraction_start); ep = L * abs((fe - fs) - (tr.fraction_end - tr.fraction_start))
        sp = s_path(map_xy(r.track, np.clip(r.fts, 0, 1)), Q)
        out.append(dict(ss=ok * max(0, 1 - es / 100), sn=ok * max(0, 1 - ep / 60), sp=ok * sp, es=es, ep=ep, hid=tr.track in HIDDEN, s=clip_score(r.track, fs, fe, map_xy(r.track, np.clip(r.fts, 0, 1)), tr.track, tr.fraction_start, tr.fraction_end, Q),
                        ok=r.track == tr.track))
    O = pd.DataFrame(out)
    print(f'{name}: all {O.s.mean():.4f}  seen {O.s[~O.hid].mean():.4f}  hidden {O.s[O.hid].mean():.4f} (n={O.hid.sum()})  track acc seen {O.ok[~O.hid].mean():.3f} hidden {O.ok[O.hid].mean():.3f}', flush=True)
    print(O.groupby('hid')[['ss', 'sn', 'sp']].mean().round(4).to_string(), O.groupby('hid')[['es', 'ep']].median().round(1).to_string())
    return O


R4 = R3.copy()
for i, r in R4.iterrows():
    if r.track in HIDDEN:
        Dd = vo_solve(vo[r.clip_id], r['T'], k=r.track, fs=r.fs, win=WIN)
        R4.at[i, 'fts'] = Dd['fts']; R4.at[i, 'fe'] = Dd['fe']; R4.at[i, 'fs'] = Dd['fs']
import mrf
R2i = R2.set_index('clip_id').loc[vid]
sol = mrf.solve(vid, vc, z['vvI'], z['vvS'], vo, R2i.track.values, R2i['T'].values, HIDDEN, verbose=False)
R5 = R2.copy()
for i, r in R5.iterrows():
    if r.clip_id in sol:
        k, fs, fe, fts = sol[r.clip_id]; R5.at[i, 'fs'] = fs; R5.at[i, 'fe'] = fe; R5.at[i, 'fts'] = fts
score(R1, 'knn'); score(R2, 'fuse'); score(R3, f'prop{ITERS}'); score(R4, 'prop+refine unseen'); score(R5, 'fuse+mrf')
R3.to_pickle('sim_R3.pkl'); R2.to_pickle('sim_R2.pkl')
