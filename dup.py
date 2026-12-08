import numpy as np, sys
a = np.fromfile(sys.argv[1], np.uint8).reshape(-1, 54, 96).astype(np.float32)
d = np.abs(np.diff(a, axis=0)).mean((1, 2))
print('n', len(a), 'diff quantiles', np.quantile(d, [0, .05, .1, .25, .5]).round(2))
dup = d < max(0.5, 0.15 * np.median(d))
print('dup frac', dup.mean().round(3))
print(''.join('D' if x else '.' for x in dup[:200]))
