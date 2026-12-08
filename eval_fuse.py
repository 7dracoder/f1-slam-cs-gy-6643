import sys
import solve
from solve import *
from fuse import *

vo = np.load('vo_train.npy', allow_pickle=True).item()
hq, hI, hS = z['hq'], z['hI'], z['hS']
clip_of = np.repeat(np.arange(len(tid)), tc)
qpos = {}
for r, gi in enumerate(hq): qpos.setdefault(clip_of[gi], []).append(r)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 400
rng = np.random.RandomState(0)
rows = []
for ci, rr in list(qpos.items())[:N]:
    c = tid[ci]; n = len(rr); T = dur_of[c]
    row = t[t.clip_id == c].iloc[0]; tr = row.track
    d = g[c]; Tt = d.t_s.values[-1]
    Q = np.stack([np.interp(TS * Tt, d.t_s, d.x_m), np.interp(TS * Tt, d.t_s, d.y_m)], 1)
    sc = lambda k, fs, fe, P: clip_score(k, fs, fe, P, tr, row.fraction_start, row.fraction_end, Q)
    k, fs, fe, fts, q = solve_clip(hI[rr], hS[rr], n, T)
    m = vo[c]
    out = dict(clip=c, q=q, A=sc(k, fs, fe, map_xy(k, fts)))
    D = vo_solve(m, T, k=k, fs=fs)
    out['D'] = sc(D['track'], D['fs'], D['fe'], map_xy(D['track'], D['fts']))
    out['D_kspan'] = sc(D['track'], D['fs'], D['fs'] + (fe - fs), map_xy(D['track'], D['fts']))
    out['E_vopath'] = sc(k, fs, fe, vo_path(m, T))
    others = [x for x in SEEN if x != tr]
    cand = [tr] + list(rng.choice(others, 2, replace=False))
    B = vo_solve(m, T, tracks=cand)
    out['B3'] = sc(B['track'], B['fs'], B['fe'], map_xy(B['track'], B['fts']))
    out['B3_vopath'] = sc(B['track'], B['fs'], B['fe'], vo_path(m, T))
    L = TR[tr][2]
    out['D_es'] = L * abs(D['fs'] - row.fraction_start); out['A_es'] = L * abs(fs - row.fraction_start)
    out['D_ep'] = L * abs(D['fe'] - D['fs'] - row.fraction_end + row.fraction_start); out['A_ep'] = L * abs(fe - fs - row.fraction_end + row.fraction_start)
    out['B3_ok'] = B['track'] == tr; out['B3_es'] = L * abs(B['fs'] - row.fraction_start) if B['track'] == tr else np.nan
    rows.append(out)
R = pd.DataFrame(rows)
print(R.drop(columns='clip').mean().round(4).to_string())
print(R[['A_es', 'D_es', 'A_ep', 'D_ep', 'B3_es']].median().round(2).to_string())
R.to_csv('eval_fuse.csv', index=False)
