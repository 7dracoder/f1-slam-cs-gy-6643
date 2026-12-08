"""Prepare high-agreement pseudo-labels from several independent localization methods."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from metric import TR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--refined", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    circuits = (["2025_british", "2025_hungarian", "2025_spanish"] if args.sim
                else ["2025_dutch", "2025_miami", "2025_são_paulo"])
    base = pd.read_pickle(args.base).set_index("clip_id")
    refined = pd.read_pickle(args.refined).set_index("clip_id")
    selected = refined[refined.track.isin(circuits)]
    rows = []
    for clip, row in selected.iterrows():
        first = base.loc[clip]
        if first.track != row.track:
            continue
        fraction, xy, length = TR[row.track]
        station = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        diff = length * abs(first.fs - row.fs)
        span_diff = length * abs((first.fe - first.fs) - (row.fe - row.fs))
        if diff > 33 or span_diff > 50:
            continue
        fractions = 0.25 * np.r_[first.fs, first.fts, first.fe] + 0.75 * np.r_[row.fs, row.fts, row.fe]
        points = np.interp(fractions, fraction, station)
        rows.append({"clip_id": clip, "track": row.track, "start": points[0],
                     "end": points[-1], "samples": points[1:-1].tolist(),
                     "weight": float(np.exp(-diff / 24 - span_diff / 70))})
    args.output.write_text(json.dumps({"anchors": rows, "clip_ids": selected.index.tolist(),
                                      "routes": {name: [TR[name][2]] for name in circuits}}))
    print(len(rows), "anchors out of", len(selected))
    print(pd.Series([r["track"] for r in rows]).value_counts().to_dict())


if __name__ == "__main__":
    main()
