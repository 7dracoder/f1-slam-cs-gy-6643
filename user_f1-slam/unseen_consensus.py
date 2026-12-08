"""Use repeated visual matches to resolve ambiguous unseen-circuit predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.special import softmax

from graph_localization import graph_links, hypotheses, maps, odometry


def select_circuits(base, motion, archive, tracks, circuit_names, simulate):
    if simulate:
        qids = np.repeat(archive["tid"], archive["tc"])[archive["hq"]]
        clips, first = np.unique(qids, return_index=True)
        clips = clips[np.argsort(first)]
        counts = np.diff(np.r_[np.sort(first), len(qids)])
        keys = ("vvI", "vvS")
        threshold = 0.88
    else:
        clips, counts = archive["vid"], archive["vc"]
        keys = ("I", "S")
        threshold = 0.90
    rows = base.set_index("clip_id").loc[clips].copy()
    lookup = pd.Series(np.arange(len(circuit_names)), index=circuit_names)
    original = rows.track.map(lookup).fillna(-1).to_numpy(dtype=int)
    selected = np.flatnonzero(original >= 0)
    dense = np.full(len(clips), -1)
    dense[selected] = np.arange(len(selected))
    odometers = [np.zeros(1)] * len(clips)
    placements, ends = [], []
    for i in selected:
        dt = rows.iloc[i]["T"]
        distance, heading, end = odometry(motion[clips[i]], dt)
        odometers[i] = distance
        ends.append(end)
        alternative = []
        for k in circuit_names:
            _, _, _, ref, length = tracks[k]
            alternative.append(hypotheses(distance, heading, end, ref, length, np.nan)[0])
        placements.append(alternative)
    placements = np.array(placements)
    raw_scores = -np.log(0.045 + placements[:, :, 2]) * 2.2
    current = original[selected]
    raw_scores[np.arange(len(current)), current] += 0.5
    probabilities = softmax(raw_scores, axis=1)
    left, right, info = graph_links(archive, clips, odometers, counts,
                                    np.where(original >= 0, 0, -1), keys, threshold)
    a, b, count, spread, sim, ratio = info.T
    left, right = dense[left], dense[right]
    weights = (np.minimum(1, count / 18) * np.minimum(1, spread / 20)
               * np.clip((sim - 0.86) / 0.11, 0.05, 1)**2 * ratio)
    adjacency = coo_matrix((np.r_[weights, weights], (np.r_[left, right], np.r_[right, left])),
                           shape=(len(selected), len(selected))).tocsr()
    normalizer = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 0.2)
    fixed = probabilities.max(axis=1) > 0.87
    prior = probabilities.copy()
    for _ in range(10):
        neighbors = adjacency @ probabilities / normalizer[:, None]
        probabilities = softmax(raw_scores + 4.5 * neighbors, axis=1)
        probabilities[fixed] = prior[fixed]
    top = probabilities.argmax(axis=1)
    swapped = np.flatnonzero((top != current) & (probabilities.max(axis=1) > 0.75))
    for j in swapped:
        i = selected[j]
        clip = clips[i]
        track = circuit_names[top[j]]
        start, scale, _ = placements[j, top[j]]
        station, fraction, *_ = tracks[track]
        distance = odometers[i]
        times = np.linspace(0.25, 0.75, 6) * rows.at[clip, "T"]
        local = np.interp(times, np.arange(len(distance)) * 0.1, distance)
        rows.at[clip, "track"] = track
        rows.at[clip, "fs"] = np.interp(start, station, fraction)
        rows.at[clip, "fe"] = np.interp(start + scale * ends[j], station, fraction)
        rows.at[clip, "fts"] = np.interp(start + scale * local, station, fraction)
    print(f"{len(left)} links, {len(swapped)} changes, {fixed.sum()} geometry anchors", flush=True)
    print(pd.crosstab(current[swapped], top[swapped]).to_string(), flush=True)
    return rows.reset_index()


def main():
    parser = argparse.ArgumentParser()
    for option in ("base", "motion", "neighbors", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    circuits = (["2025_british", "2025_hungarian", "2025_spanish"] if args.sim
                else ["2025_dutch", "2025_miami", "2025_são_paulo"])
    with np.load(args.neighbors) as archive:
        rows = select_circuits(pd.read_pickle(args.base),
                               np.load(args.motion, allow_pickle=True).item(),
                               archive, maps("tracks"), circuits, args.sim)
    rows.to_pickle(args.output)


if __name__ == "__main__":
    main()
