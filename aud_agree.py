"""Disagreement between two audio models (clip distance ratio), as a label-free noise gauge."""
import sys, numpy as np, pandas as pd
from fuse import UNSEEN
a = np.load(sys.argv[1], allow_pickle=True).item(); b = np.load(sys.argv[2], allow_pickle=True).item()
cs = [c for c in a if c in b]
r = np.array([a[c][:min(len(a[c]), len(b[c]))].sum() / b[c][:min(len(a[c]), len(b[c]))].sum() for c in cs])
print('n', len(r), 'ratio median %.4f std %.4f IQR %.4f frac>5%% %.3f' % (np.median(r), r.std(), np.subtract(*np.quantile(r, [.75, .25])), (np.abs(r - 1) > .05).mean()))
if len(sys.argv) > 3:
    sub = pd.read_csv(sys.argv[3]).set_index('clip_id'); u = np.array([sub.track[c] in UNSEEN for c in cs])
    for nm, m in (('seen', ~u), ('unseen', u)):
        print('  ', nm, 'IQR %.4f frac>5%% %.3f' % (np.subtract(*np.quantile(r[m], [.75, .25])), (np.abs(r[m] - 1) > .05).mean()))
