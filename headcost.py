"""per-clip heading-fit cost of a placement (no labels needed)"""
import sys
from fuse import *

import os
vo = np.load(os.environ.get('VO', 'vo_validation.npy'), allow_pickle=True).item()


def cost(r):
    k = r['track']; sg, mth, L, fr = MAPS[k]
    m = vo[r['clip_id']]; d = np.concatenate([[0], np.cumsum(np.hypot(m[:, 0], m[:, 1]))]); th = integrate(m)[:, 2]
    s0 = r['fs'] * L; span = (r['fe'] - r['fs']) * L
    a = span / max(d[-1], 1)
    idx = ((s0 + a * d) / DS).astype(int).clip(0, len(sg) - 1)
    rr = mth[idx] - th
    return float(((rr - rr.mean()) ** 2).mean())


if __name__ == '__main__':
    for f in sys.argv[1:]:
        R = pd.read_pickle(f)
        R['hc'] = [cost(r) for r in R.to_dict('records')]
        u = R.track.isin(os.environ['UNS'].split(',') if 'UNS' in os.environ else UNSEEN)
        print(f, 'unseen median', R.hc[u].median().round(5), 'p>0.01', (R.hc[u] > 0.01).mean().round(3),
              'seen median', R.hc[~u].median().round(5), 'p>0.01', (R.hc[~u] > 0.01).mean().round(3))
