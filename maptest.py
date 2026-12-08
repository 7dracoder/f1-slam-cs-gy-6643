"""Do unseen-circuit maps fit VO better reversed or mirrored? Compare best global cost."""
import fuse
from fuse import *
R = pd.read_pickle('val_h3.pkl'); vo = np.load('vo_validation.npy', allow_pickle=True).item()
U = R[R.track.isin(UNSEEN)].sample(150, random_state=0); Sn = R[~R.track.isin(UNSEEN)].sample(60, random_state=0)
orig = {k: MAPS[k] for k in TR}


def variant(k, how):
    sg, th, L, fr = orig[k]
    if how == 'rev': th = (th[::-1] + np.pi)
    if how == 'mir': th = -th
    if how == 'revmir': th = -(th[::-1] + np.pi)
    return (sg, th, L, fr)


for how in ['orig', 'rev', 'mir', 'revmir']:
    for k in TR: MAPS[k] = variant(k, how)
    cu = [match(vo[r.clip_id], UNSEEN)[0][0] for r in U.itertuples()]
    cs = [match(vo[r.clip_id], [r.track])[0][0] for r in Sn.itertuples()]
    print(how, 'unseen best cost median', np.median(cu).round(5), 'seen own-track', np.median(cs).round(5), flush=True)
