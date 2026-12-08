"""VO yaw quality on validation seen clips by car group: VO heading change over the clip vs the map heading
change between the placed start and end (seen placements are good to a few metres). Per car cluster fit of a
yaw scale factor (robust slope through origin) to see whether cars differ."""
import json, numpy as np, pandas as pd
from mapmatch import MAPS
from fuse import UNSEEN
from metric import TR
sub = pd.read_csv('sub_A3.csv').set_index('clip_id')
vo = np.load('vo_validation.npy', allow_pickle=True).item()
cz = np.load('/Volumes/T9/f1-work/carclust.npy', allow_pickle=True).item(); CAR = dict(zip(cz['ids'], cz['lab']))
spl = np.load('/Volumes/T9/f1-work/clipemb.npz')['split']
V = pd.Series(cz['lab'][spl == 'validation']).value_counts(); Tn = pd.Series(cz['lab'][spl == 'train']).value_counts()
share = (V / (V + Tn.reindex(V.index).fillna(0))).to_dict()
rows = []
for c, r in sub.iterrows():
    if r.track in UNSEEN: continue
    sg, th, L, fr = MAPS[r.track]
    s0 = np.interp(r.fraction_start, fr, sg); s1 = np.interp(r.fraction_end, fr, sg)
    dmap = np.interp(s1, sg, th) - np.interp(s0, sg, th)
    dvo = vo[c][:, 2].sum()
    rows.append(dict(c=c, lab=CAR[c], vs=share.get(CAR[c], 0), dmap=dmap, dvo=dvo))
R = pd.DataFrame(rows); R = R[np.abs(R.dmap) > 0.5]
R['grp'] = np.where(R.vs >= 0.5, 'val-only cars', 'train-like cars')
R['err'] = (R.dvo - R.dmap).abs(); R['ratio'] = R.dvo / R.dmap
print(R.groupby('grp').agg(n=('err', 'size'), err_med=('err', 'median'), ratio_med=('ratio', 'median'), ratio_iqr=('ratio', lambda x: np.subtract(*np.quantile(x, [.75, .25])))).round(3))
g = R.groupby('lab').agg(n=('ratio', 'size'), ratio=('ratio', 'median'), vs=('vs', 'first'))
print(g[g.n >= 20].round(3).sort_values('ratio').to_string())
