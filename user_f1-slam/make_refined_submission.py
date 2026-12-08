"""Combine evaluated localization variants into a Kaggle CSV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fuse import UNSEEN, vo_path
from metric import TR, map_xy, umeyama


def combine(base, retrieval, graph, unseen, graph_weight, alternate_retrieval=None):
    base = base.set_index("clip_id")
    retrieval = retrieval.set_index("clip_id").loc[base.index]
    graph = graph.set_index("clip_id").loc[base.index]
    if alternate_retrieval is not None:
        alternate_retrieval = alternate_retrieval.set_index("clip_id").loc[base.index]
    result = base.copy()
    for clip, row in base.iterrows():
        length = TR[row.track][2]
        if row.track in unseen:
            variant = graph.loc[clip]
            if variant.track != row.track:
                result.at[clip, "track"] = variant.track
                for column in ("fs", "fe", "fts"):
                    result.at[clip, column] = variant[column]
                continue
            drift = length * abs(variant.fs - row.fs)
            # Average variants within a single placement mode.
            weight = graph_weight if drift <= 35 else 1.0
        else:
            variant = retrieval.loc[clip]
            if variant.retrieval_confidence < 0.30:
                continue
            drift = length * abs(variant.fs - row.fs)
            if drift > 28 and variant.retrieval_confidence < 0.57:
                continue
            weight = 0.75 if drift < 28 else 1.0
        for column in ("fs", "fe", "fts"):
            result.at[clip, column] = ((1 - weight) * row[column] + weight * variant[column])
        if alternate_retrieval is not None and row.track not in unseen:
            alt = alternate_retrieval.loc[clip]
            start_delta = length * abs(alt.fs - result.at[clip, "fs"])
            if alt.retrieval_confidence > 0.38 and start_delta < 17:
                for column in ("fs", "fe", "fts"):
                    result.at[clip, column] = (0.72 * result.at[clip, column] + 0.28 * alt[column])
    return result


def to_submission(rows, sample, motions, transferred=None, temporal=None, span_priors=None):
    output = []
    for clip, row in rows.loc[sample.clip_id].iterrows():
        start = np.clip(row.fs, 0, 1)
        end = np.clip(row.fe, start, 1)
        if span_priors is not None:
            length = TR[row.track][2]
            predicted = span_priors[clip] / length
            delta = np.clip(predicted - (end - start), -24 / length, 24 / length)
            end = np.clip(end + (0.58 if row.track in UNSEEN else 0.32) * delta, start, 1)
        map_path = map_xy(row.track, np.clip(row.fts, 0, 1))
        motion = motions[clip]
        if temporal is not None:
            adjusted = temporal[clip]
            n = min(len(adjusted), len(motion))
            motion = 0.7 * motion[:n] + 0.3 * adjusted[:n]
        motion_path = vo_path(motion, row["T"])
        visual_weight = 0.95 if row.track in UNSEEN else 0.55
        path = (1 - visual_weight) * map_path + visual_weight * umeyama(motion_path, map_path)
        if transferred is not None and clip in transferred and row.track not in UNSEEN:
            fs, fe, telemetry_path, quality, overlap, _ = transferred[clip]
            length = TR[row.track][2]
            start_delta = length * abs(fs - start)
            distance_delta = length * abs((fe - fs) - (end - start))
            if start_delta <= 35 and distance_delta <= 40:
                weight = 0.60 if quality > 0.20 and overlap > 0.60 else 0.13
                start = (1 - weight) * start + weight * fs
                end = (1 - weight) * end + weight * fe
                path = (1 - weight) * path + weight * umeyama(telemetry_path, path)
        if np.linalg.norm(np.diff(path, axis=0), axis=1).sum() < 1e-6:
            path = motion_path
        output.append([clip, row.track, start, end, *path.ravel()])
    submission = pd.DataFrame(output, columns=sample.columns)
    if (len(submission) != 10440 or not submission.clip_id.is_unique
            or not submission.clip_id.equals(sample.clip_id)):
        raise ValueError("Submission clip IDs do not match the sample.")
    numeric = submission.iloc[:, 2:].to_numpy()
    if not np.isfinite(numeric).all() or not set(submission.track) <= set(TR):
        raise ValueError("Invalid track or number in submission.")
    return submission


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "retrieval", "graph", "motion", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--transferred", action="append", type=Path, default=[])
    parser.add_argument("--temporal", type=Path)
    parser.add_argument("--alternate-retrieval", type=Path)
    parser.add_argument("--span-priors", type=Path)
    parser.add_argument("--graph-weight", type=float, default=0.8)
    args = parser.parse_args()
    alternate = pd.read_pickle(args.alternate_retrieval) if args.alternate_retrieval else None
    rows = combine(pd.read_pickle(args.base), pd.read_pickle(args.retrieval),
                   pd.read_pickle(args.graph), UNSEEN, args.graph_weight, alternate)
    telemetry = {}
    for file in args.transferred:
        for clip, match in np.load(file, allow_pickle=True).item().items():
            if clip not in telemetry or match[3] * match[4] > telemetry[clip][3] * telemetry[clip][4]:
                telemetry[clip] = match
    temporal = np.load(args.temporal, allow_pickle=True).item() if args.temporal else None
    span_priors = json.loads(args.span_priors.read_text()) if args.span_priors else None
    submission = to_submission(rows, pd.read_csv("sample_submission.csv"),
                               np.load(args.motion, allow_pickle=True).item(), telemetry, temporal,
                               span_priors)
    submission.to_csv(args.output, index=False)
    print(f"{len(submission)} clips, {submission.track.nunique()} tracks, {args.output}")


if __name__ == "__main__":
    main()
