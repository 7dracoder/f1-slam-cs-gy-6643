import sys, json
import solve
from solve import *

dur = json.load(open('durations.json'))
vid, vc, vI, vS = z['vid'], z['vc'], z['vI'], z['vS']
starts = np.concatenate([[0], np.cumsum(vc)])
hq, hS = z['hq'], z['hS']
clip_of = np.repeat(np.arange(len(tid)), tc)


def clip_sim(S, n_rows):
    return float(np.median(S[:, 0].astype(np.float32)))


# holdout clip median top1 sim distribution
ho_s = pd.Series(hS[:, 0].astype(np.float32)).groupby(clip_of[hq]).median()
rows = []
for i, c in enumerate(vid):
    a, b = starts[i], starts[i + 1]
    T = dur[c] - 0.017
    k, fs, fe, fts, q = solve_clip(vI[a:b], vS[a:b], b - a, T)
    rows.append(dict(clip_id=c, track=k, fs=fs, fe=fe, fts=fts, q=q, sim=clip_sim(vS[a:b], b - a), T=T))
R = pd.DataFrame(rows)
print('holdout sim quantiles', ho_s.quantile([.001, .01, .05, .5]).round(3).to_dict())
print('val sim quantiles', R.sim.quantile([.01, .05, .1, .15, .2, .3, .5]).round(3).to_dict())
print(np.histogram(R.sim, bins=20))
R.to_pickle(f'val_{TAG}.pkl')
