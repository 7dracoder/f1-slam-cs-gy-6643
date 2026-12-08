"""Combine cross-fitted appearance likelihoods with geometric poses."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from graph_localization import geometric_cost, maps, odometry


def fit_circuit(row, track, motion, appearance, track_data, bin_width):
    station, fraction, _, reference, length = track_data[track]
    distance, heading, end = odometry(motion, row.T)
    grid = np.arange(0, max(1.0, length - 0.89 * end), 3.0)
    scales = np.linspace(0.89, 1.11, 12)
    unary = geometric_cost(grid, scales, distance[::3], gaussian_filter1d(heading, 2)[::3],
                           reference, end, length)
    if track == row.track:
        prior = np.interp(row.fs, fraction, station)
        unary += 0.10 * np.minimum(1, np.abs(grid[:, None] - prior) / 70)
    else:
        unary += 0.23
    steps = min(len(distance[::2]), len(appearance))
    sample = np.arange(0, steps, 3)
    d = distance[::2][sample]
    p = gaussian_filter1d(appearance[sample].astype(np.float32), 1.4, axis=1)
    weights = np.log(p + 0.00016)
    likelihood = np.empty_like(unary)
    for j, scale in enumerate(scales):
        pos = np.clip(np.rint((grid[:, None] + scale * d[None, :]) / bin_width).astype(int),
                      0, appearance.shape[1] - 1)
        likelihood[:, j] = -weights[np.arange(len(sample))[None, :], pos].mean(axis=1)
    return unary, likelihood, grid, scales, distance, end


def run(base, motions, probabilities, classes, tracks):
    old = base.set_index("clip_id")
    names = classes["names"].tolist()
    masks = [classes["track"] == i for i in range(len(names))]
    bin_width = classes["position"][1] - classes["position"][0]
    variants = {w: old.copy() for w in (0.12, 0.23, 0.4)}
    moves = {w: [0, 0] for w in variants}
    for row in old[old.index.isin(probabilities)].itertuples():
        clip = row.Index
        app = probabilities[clip]
        candidate = [fit_circuit(row, name, motions[clip], app[:, mask], tracks, bin_width)
                     for name, mask in zip(names, masks)]
        for w, variant in variants.items():
            poses = []
            for name, (geometry, likelihood, grid, scales, distance, end) in zip(names, candidate):
                objective = geometry + w * likelihood
                i, j = np.unravel_index(np.argmin(objective), objective.shape)
                poses.append((objective[i, j], name, grid[i], scales[j], distance, end))
            _, track, start, scale, distance, end = min(poses)
            station, fraction, _, _, length = tracks[track]
            pos = np.interp(start, station, fraction)
            moves[w][0] += track != row.track
            moved = abs(pos - row.fs) * length
            moves[w][1] += track == row.track and moved > 35
            if track == row.track and moved < 30:
                prior = np.interp(row.fs, fraction, station)
                old_span = np.interp(row.fe, fraction, station) - prior
                start = 0.75 * start + 0.25 * prior
                scale = 0.75 * scale + 0.25 * old_span / max(end, 1)
            times = np.linspace(0.25, 0.75, 6) * row.T
            d = np.interp(times, np.arange(len(distance)) * 0.1, distance)
            variant.at[clip, "track"] = track
            variant.at[clip, "fs"] = np.interp(start, station, fraction)
            variant.at[clip, "fe"] = np.interp(start + scale * end, station, fraction)
            variant.at[clip, "fts"] = np.interp(start + scale * d, station, fraction)
    print("Circuit changes and relocations", moves, flush=True)
    return variants


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "motion", "scores", "classes", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    variants = run(pd.read_pickle(args.base), np.load(args.motion, allow_pickle=True).item(),
                   np.load(args.scores, allow_pickle=True).item(), np.load(args.classes),
                   maps("tracks"))
    for weight, frame in variants.items():
        path = args.output.with_name(f"{args.output.stem}-{weight:.2f}.pkl")
        frame.reset_index().to_pickle(path)
        print(path, flush=True)


if __name__ == "__main__":
    main()
