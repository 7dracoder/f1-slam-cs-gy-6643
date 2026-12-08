"""Keep, per query, the TOPN candidate train clips with the most similar clip-mean embedding (same car look),
and report on sim how many true sisters survive. usage: sis_prefilter.py sim|val TOPN"""
import sys, numpy as np, pandas as pd
mode, TOPN = sys.argv[1], int(sys.argv[2])
P = np.load(f'/Volumes/T9/f1-work/ls/cands_{mode}.npy', allow_pickle=True)
z = np.load('/Volumes/T9/f1-work/clipemb.npz'); ids, E = z['ids'], z['emb'].astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True); ix = {c: i for i, c in enumerate(ids)}
q = np.array([ix[p[1]] for p in P]); t = np.array([ix[p[2]] for p in P])
cos = (E[q] * E[t]).sum(1)
df = pd.DataFrame(dict(i=np.arange(len(P)), q=q, cos=cos)).sort_values('cos', ascending=False)
keep = df.groupby('q').head(TOPN).i.values
K = P[np.sort(keep)]
np.save(f'/Volumes/T9/f1-work/ls/cands_{mode}_f.npy', K, allow_pickle=True)
print(mode, 'kept', len(K), 'of', len(P))
if mode == 'sim':
    SL = np.load('/Volumes/T9/f1-work/cho/samelap.npy', allow_pickle=True).item()
    allsis = sum(1 for p in P if p[2] in SL.get(p[1], set())); kept = sum(1 for p in K if p[2] in SL.get(p[1], set()))
    print('true sister pairs among candidates %d, kept %d' % (allsis, kept))
