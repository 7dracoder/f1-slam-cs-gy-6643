"""Per-circuit fraction of validation clips where the audio models disagree (>3% distance spread)."""
import sys, numpy as np, pandas as pd
sub = pd.read_csv(sys.argv[1]).set_index('clip_id')
As = [np.load(f, allow_pickle=True).item() for f in sys.argv[2:]]
rows = []
for c in As[0]:
    n = min(len(A[c]) for A in As); tot = np.array([A[c][:n].sum() for A in As])
    rows.append((sub.track[c], tot.std() / tot.mean()))
R = pd.DataFrame(rows, columns=['k', 's'])
print(R.groupby('k').s.agg(n='size', frac_gt3=lambda x: (x > .03).mean(), med='median').round(3).sort_values('frac_gt3').to_string())
