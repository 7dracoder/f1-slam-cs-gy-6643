"""Probe: copy a submission, replace the six path points with a straight evenly spaced line (or a point)."""
import pandas as pd, numpy as np, sys
src, out, kind = sys.argv[1], sys.argv[2], sys.argv[3]
S = pd.read_csv(src)
for i in range(6):
    S[f'x{i+1}'] = float(i) if kind == 'line' else 1e-6 * i
    S[f'y{i+1}'] = 0.0
S.to_csv(out, index=False); print('wrote', out, len(S))
