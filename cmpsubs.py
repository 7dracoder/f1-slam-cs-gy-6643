import pandas as pd, numpy as np, sys
from metric import TR
E = '/Volumes/T9/f1-work/experiments/'
S = {n: pd.read_csv(p).set_index('clip_id') for n, p in [
    ('flow', E + 'sub_optical_flow_fusion.csv'), ('cal', E + 'sub_calibrated_fusion.csv'),
    ('tel', E + 'sub_place_telemetry.csv'), ('h3w', 'sub_h3w.csv'), ('u3w', 'sub_u3w.csv')]}
base = S['flow']; idx = base.index
for n, s in S.items():
    s = s.loc[idx]; same = (s.track == base.track)
    L = base.track.map(lambda k: TR[k][2])
    ds = ((s.fraction_start - base.fraction_start).abs() * L)[same]
    dp = np.hypot(s.filter(like='x').values - base.filter(like='x').values, s.filter(like='y').values - base.filter(like='y').values).mean(1)[same.values]
    print(n, 'track agree', same.mean().round(4), 'start diff med', ds.median().round(2), 'mean', ds.clip(0, 200).mean().round(2), 'path diff med', np.median(dp).round(2))
U = {'2025_dutch', '2025_miami', '2025_são_paulo'}
print('unseen frac in flow', base.track.isin(U).mean().round(3))
