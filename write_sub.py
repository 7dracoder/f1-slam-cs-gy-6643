import sys
from metric import *

R = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; BW = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if BW:
    from fuse import vo_path
    VO = np.load(sys.argv[4] if len(sys.argv) > 4 else 'vo_validation.npy', allow_pickle=True).item()
import os
BWU = float(os.environ.get('BWU', BW)); UNSEEN_T = {'2025_dutch', '2025_miami', '2025_são_paulo'}
s = pd.read_csv('sample_submission.csv')
R = R.set_index('clip_id').loc[s.clip_id]
rows = []
for c, r in R.iterrows():
    fs, fe = float(np.clip(r.fs, 0, 1)), float(np.clip(r.fe, 0, 1))
    if fe < fs: fe = fs
    P = map_xy(r.track, np.clip(r.fts, 0, 1))
    if BW:
        w = BWU if r.track in UNSEEN_T else BW
        P = (1 - w) * P + w * umeyama(vo_path(VO[c], r['T']), P)
    if np.ptp(P[:, 0]) + np.ptp(P[:, 1]) < 1e-6: P = np.stack([np.arange(6.), np.zeros(6)], 1)
    d = dict(clip_id=c, track=r.track, fraction_start=fs, fraction_end=fe)
    for i in range(6): d[f'x{i+1}'] = P[i, 0]; d[f'y{i+1}'] = P[i, 1]
    rows.append(d)
S = pd.DataFrame(rows)[s.columns]
assert len(S) == 10440 and S.clip_id.is_unique and not S.isna().any().any()
assert set(S.track) <= set(TR)
S.to_csv(out, index=False); print('wrote', out, S.track.nunique())
