"""Sim: do same-lap sister pairs among QUERY clips help (no labels on either)? Each clip's start is replaced by
the average of its own line fit and each sister's line, evaluated at the matching time (time offset known exactly,
as from audio). Span likewise from the end. Lap-honest lfit output (IN)."""
import os, numpy as np, pandas as pd
from metric import TR
C = '/Volumes/T9/f1-work/cho/'
R = pd.read_pickle(os.environ.get('IN', C + 'lfit_sim2.pkl')).set_index('clip_id')
tel = np.load('tel10.npy', allow_pickle=True).item(); SL = np.load(C + 'samelap.npy', allow_pickle=True).item()
mo = np.load(C + 'hyb_lap_0.85.npy', allow_pickle=True).item()
def line(c):  # own estimate: position (m) at query time t
    r = R.loc[c]; L = TR[r.k][2]; m = mo[c]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); tk = np.arange(len(d)) * 0.1
    dT = np.interp(r['T'], tk, d, right=d[-1] + (d[-1] - d[-2]) / 0.1 * (r['T'] - tk[-1])); a = (r.fe - r.fs) * L / max(dT, 1e-6)
    v_end = (d[-1] - d[-2]) / 0.1
    return lambda t: r.fs * L + a * np.where(t <= tk[-1], np.interp(t, tk, d), d[-1] + v_end * (t - tk[-1]))
def offset(a, b):  # query time t in a  <->  time t + off in b (from telemetry, as audio would give)
    Ta, Tb = tel[a], tel[b]; f0 = max(Ta[0, 4], Tb[0, 4])
    ta = np.interp(f0, Ta[:, 4], np.arange(len(Ta)) * 0.1); tb = np.interp(f0, Tb[:, 4], np.arange(len(Tb)) * 0.1)
    return tb - ta
rows = []
W = float(os.environ.get('W', 1.0))
for c, r in R.iterrows():
    sis = [b for b in SL.get(c, ()) if b in R.index and R.k[b] == r.k]
    L = TR[r.k][2]; own = line(c); s_own = own(0.0); e_own = own(r['T'])
    ests_s, ests_e = [s_own], [e_own]
    for b in sis:
        off = offset(c, b); lb = line(b)
        ests_s.append(lb(0.0 + off) if 0.0 + off >= -1 else np.nan); ests_e.append(lb(r['T'] + off))
    ests_s = np.array([x for x in ests_s if np.isfinite(x)]); ests_e = np.array(ests_e)
    w = np.r_[1.0, np.full(len(ests_s) - 1, W)]; s_new = np.average(ests_s, weights=w)
    w2 = np.r_[1.0, np.full(len(ests_e) - 1, W)]; e_new = np.average(ests_e, weights=w2)
    ts, te = r.tfs * L, r.tfe * L
    rows.append(dict(n=len(sis), ss0=max(0, 1 - abs(s_own - ts) / 100), ss1=max(0, 1 - abs(s_new - ts) / 100),
                     sn0=max(0, 1 - abs((e_own - s_own) - (te - ts)) / 60), sn1=max(0, 1 - abs((e_new - s_new) - (te - ts)) / 60)))
O = pd.DataFrame(rows); h = O[O.n > 0]
print('clips', len(O), 'with query-set sisters', len(h)); print(h[['ss0', 'ss1', 'sn0', 'sn1']].mean().round(4).to_dict())
