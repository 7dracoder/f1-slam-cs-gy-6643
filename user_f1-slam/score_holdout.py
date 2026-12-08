"""Compare localization candidates on labeled clips, including entirely hidden circuits."""
import argparse
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

from metric import TR, clip_score, map_xy, s_path
from fuse import TS, vo_path


def evaluate(rows, labels, telemetry, motions):
    output = []
    for row in rows.itertuples(index=False):
        label = labels.loc[row.clip_id]
        truth = telemetry[row.clip_id]
        target = np.stack([np.interp(TS * label.duration_s, np.arange(len(truth)) * 0.1, v)
                           for v in truth[:, :2].T], axis=1)
        path = vo_path(motions[row.clip_id], row.T)
        mapped = map_xy(row.track, row.fts)
        length = TR[label.track][2]
        span = (row.fe - row.fs) - (label.fraction_end - label.fraction_start)
        output.append({
            "circuit": label.track,
            "correct": row.track == label.track,
            "start_m": length * abs(row.fs - label.fraction_start),
            "span_m": length * abs(span),
            "path_vo": s_path(path, target),
            "path_map": s_path(mapped, target),
            "score": clip_score(row.track, row.fs, row.fe, path, label.track,
                                label.fraction_start, label.fraction_end, target)
        })
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vo", type=Path, required=True)
    parser.add_argument("placements", type=Path, nargs="+")
    args = parser.parse_args()
    labels = pd.read_csv("train.csv").set_index("clip_id")
    labels["track"] = labels.track.map(lambda val: unicodedata.normalize("NFC", val))
    telemetry = np.load("tel10.npy", allow_pickle=True).item()
    motions = np.load(args.vo, allow_pickle=True).item()
    for path in args.placements:
        rows = evaluate(pd.read_pickle(path), labels, telemetry, motions)
        print(path.name, flush=True)
        print(rows[rows.circuit.isin(["2025_hungarian", "2025_british", "2025_spanish"])]
              .groupby("circuit").mean().round(4).to_string(), flush=True)
        print(rows.mean(numeric_only=True).round(5).to_dict(), flush=True)


if __name__ == "__main__":
    main()
