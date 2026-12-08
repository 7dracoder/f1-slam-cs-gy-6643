"""circuit choice for unseen clips: VO cost evidence + look classifier trained on confident clips.
usage: unseen_lr.py base.pkl out.pkl"""
import sys, glob
from fuse import *
from sklearn.linear_model import LogisticRegression
R = pd.read_pickle(sys.argv[1]).copy(); vo = np.load('vo_validation.npy', allow_pickle=True).item()
ui = np.where(R.track.isin(UNSEEN))[0]; cids = list(R.clip_id.values[ui])
feat = {}
for f in sorted(glob.glob('emb2_val/*.npz')):
    z = np.load(f); st = np.concatenate([[0], np.cumsum(z['counts'])])
    for i, c in enumerate(z['ids']):
        e = z['emb'][st[i]:st[i + 1]].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True); feat[c] = e.mean(0)
X = np.array([feat[c] for c in cids]); X /= np.linalg.norm(X, axis=1, keepdims=True)
C = np.zeros((len(cids), 3)); S = {}
for j, i in enumerate(ui):
    r = R.iloc[i]
    for kk, k in enumerate(UNSEEN):
        s = vo_solve(vo[r.clip_id], r['T'], tracks=[k]); C[j, kk] = s['cost']; S[(j, kk)] = s
lc = np.log(C + 1e-5); cur = np.array([UNSEEN.index(t) for t in R.track.values[ui]])
srt = np.sort(lc, 1); margin = srt[:, 1] - srt[:, 0]
conf = (margin > 1.0) & (lc.argmin(1) == cur)
print('confident', conf.sum(), 'of', len(cids), np.bincount(cur[conf], minlength=3))
lr = LogisticRegression(C=2.0, max_iter=2000).fit(X[conf], cur[conf])
from sklearn.model_selection import cross_val_score
print('LR cv acc on confident', cross_val_score(LogisticRegression(C=2.0, max_iter=2000), X[conf], cur[conf], cv=5).mean().round(3))
lp = lr.predict_log_proba(X)
score = -lc * 1.0 + lp * 1.0  # VO evidence ~ -log cost, look evidence ~ log prob
new = score.argmax(1)
print('changes', (new != cur).sum(), pd.crosstab(cur, new).to_string())
for j, i in enumerate(ui):
    if new[j] != cur[j]:
        s = S[(j, new[j])]; R.iat[i, R.columns.get_loc('track')] = UNSEEN[new[j]]
        for col in ['fs', 'fe', 'fts']: R.iat[i, R.columns.get_loc(col)] = s[col]
R.to_pickle(sys.argv[2])
