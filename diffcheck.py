"""Seen-clip disagreement: val (sub_L1 vs flow best) compared with sim (lfit vs R3, lfit vs truth)."""
import pandas as pd, numpy as np
from metric import TR
from fuse import UNSEEN
a = pd.read_csv('/Volumes/T9/f1-work/experiments/sub_optical_flow_fusion.csv'); b = pd.read_csv('sub_L1.csv')
m = ~a.track.isin(UNSEEN); a, b = a[m], b[m]
L = a.track.map(lambda k: TR[k][2])
ds = (a.fraction_start - b.fraction_start).abs() * L
dp = ((a.fraction_end - a.fraction_start) - (b.fraction_end - b.fraction_start)).abs() * L
q = [.25, .5, .75, .9]
print('VAL  L1 vs flow: start', ds.quantile(q).round(2).tolist(), 'span', dp.quantile(q).round(2).tolist())
O = pd.read_pickle('sim_lfit.pkl')
print('SIM lfit vs truth: start', O.es_new.quantile(q).round(2).tolist(), 'span', O.ep_new.quantile(q).round(2).tolist())
print('SIM R3 vs truth  : start', O.es_old.quantile(q).round(2).tolist(), 'span', O.ep_old.quantile(q).round(2).tolist())
print('SIM lfit vs R3   : start', O.d_s.quantile(q).round(2).tolist(), 'span', O.d_p.quantile(q).round(2).tolist())
