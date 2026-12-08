"""holdout: cost of VO match at kNN location vs best match among unseen maps"""
import solve
from solve import *
from fuse import *

vo = np.load('vo_train.npy', allow_pickle=True).item()
hq, hI, hS = z['hq'], z['hI'], z['hS']
clip_of = np.repeat(np.arange(len(tid)), tc)
qpos = {}
for r, gi in enumerate(hq): qpos.setdefault(clip_of[gi], []).append(r)
rows = []
for ci, rr in list(qpos.items())[:600]:
    c = tid[ci]; T = dur_of[c]
    k, fs, fe, fts, q = solve_clip(hI[rr], hS[rr], len(rr), T)
    D = vo_solve(vo[c], T, k=k, fs=fs); U = vo_solve(vo[c], T, tracks=UNSEEN)
    rows.append(dict(q=q, cs=D['cost'], cu=U['cost'], sim=float(np.median(hS[rr][:, 0]))))
R = pd.DataFrame(rows)
R['r'] = np.log(R.cu / R.cs)
print(R.describe().round(4).to_string())
print('frac unseen beats seen', (R.cu < R.cs).mean())
R.to_csv('calib_ho.csv', index=False)
