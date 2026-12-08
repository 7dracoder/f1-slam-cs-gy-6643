"""Leave-one-circuit-out span model on CHO clips: true span from VO distance, duration, map-speed integral at the
placed start, per-clip map alpha. Reports sn before/after."""
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import speedmap as SM
R = pd.read_pickle('/Volumes/T9/f1-work/cho/cho3.pkl')
GE = pd.read_pickle('/Volumes/T9/f1-work/cho/gain_est.pkl').set_index('c')
R['a_clip'] = R.clip_id.map(GE.a); R['cost'] = R.clip_id.map(GE.cost)
sm = joblib.load('/Volumes/T9/f1-work/cho/speedmap.joblib')['cho']
msp = np.zeros(len(R))
for k in R.k.unique():
    ix = np.where(R.k == k)[0]; s = R.s0.values[ix].copy(); tot = np.zeros(len(ix)); n = np.round(R['T'].values[ix] / 0.1).astype(int)
    for i in range(n.max()):
        a = i < n
        v = sm.predict(SM.feats(k, s[a] + tot[a]).astype(np.float32)); tot[a] += v * 0.1
    msp[ix] = tot
R['msp'] = msp
R['vo_g'] = R.dv * R.g
print('raw  sn %.4f' % np.maximum(0, 1 - (R.vo_g - R.true_span).abs() / 60).mean(),
      'mapspeed sn %.4f' % np.maximum(0, 1 - (R.msp - R.true_span).abs() / 60).mean(),
      'avg sn %.4f' % np.maximum(0, 1 - ((R.msp + R.vo_g) / 2 - R.true_span).abs() / 60).mean())
F = ['vo_g', 'msp', 'dv', 'T', 'yaw', 'a_clip', 'g']
R['va'] = R.dv * R.a_clip
F2 = ['vo_g', 'msp', 'va']
for nm, cols, mk in (('lin3', F2, lambda: HuberRegressor(max_iter=500)), ('gbm', F + ['va'], lambda: HGB(max_iter=300, learning_rate=0.05))):
    P = np.zeros(len(R))
    for k in R.k.unique():
        tr, te = R.k != k, R.k == k
        P[te.values] = mk().fit(R.loc[tr, cols], R.true_span[tr]).predict(R.loc[te, cols])
    e = np.abs(P - R.true_span)
    print(nm, 'LOCO sn %.4f' % np.maximum(0, 1 - e / 60).mean(), R.assign(e=e).groupby('k').e.median().round(1).to_dict())
