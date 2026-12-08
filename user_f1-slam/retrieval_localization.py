"""Fit a clip's position and distance to repeated visual retrieval matches."""
import argparse
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from graph_localization import maps, odometry


def frame_labels(archive, tracks):
    labels = pd.read_csv("train.csv").set_index("clip_id")
    labels["track"] = labels.track.map(lambda s: unicodedata.normalize("NFC", s))
    telemetry = pd.read_csv("train_telemetry.csv", usecols=["clip_id", "track_fraction"])
    grouped = telemetry.groupby("clip_id", sort=False).indices
    fractions = telemetry.track_fraction.to_numpy()
    per_frame, circuits = [], []
    for clip, count in zip(archive["tid"], archive["tc"]):
        circuit = labels.at[clip, "track"]
        station, fraction = tracks[circuit][:2]
        frame_fractions = fractions[grouped[clip][::5][:count]]
        if len(frame_fractions) != count:
            raise ValueError(f"Expected {count} frame labels for {clip}")
        per_frame.append(np.interp(frame_fractions, fraction, station))
        circuits.extend([circuit] * count)
    return np.concatenate(per_frame), np.asarray(circuits)


def robust_position(distance, end, station, same_track, scores, prior, length):
    frame = np.repeat(np.arange(len(distance)), same_track.shape[1])[same_track.ravel()]
    match_position = station[same_track]
    sim = scores[same_track]
    weights = np.exp(36 * (sim - 1.0))
    n_bins = int(length / 2) + 2
    if len(frame) < 8:
        return prior, end, 0.0
    relative = distance[frame]
    candidates = []
    for scale in np.linspace(0.9, 1.1, 21):
        starts = match_position - scale * relative
        bins = np.rint(starts / 2).astype(int)
        valid = (bins >= 0) & (bins * 2 + scale * end <= length)
        support = np.bincount(bins[valid], weights[valid], minlength=n_bins)
        support = gaussian_filter1d(support, 2.4)
        support *= np.exp(-0.16 * ((scale - 1) / 0.08)**2)
        support *= 0.88 + 0.12 * np.exp(-0.5 * ((np.arange(n_bins) * 2 - prior) / 30)**2)
        index = np.argmax(support)
        candidates.append((support[index], scale, index * 2))
    _, scale, start = max(candidates)
    start = float(start)
    work_relative = relative - end * 0.5
    intercept = start + scale * end * 0.5
    for _ in range(5):
        residual = match_position - intercept - scale * work_relative
        use = weights * np.exp(-0.5 * (residual / 6.0)**2)
        if use.sum() < 1e-6:
            break
        weighted_mean = np.average(work_relative, weights=use)
        center = work_relative - weighted_mean
        # Regularize the fitted span towards the independently estimated VO distance.
        precision = use.sum() * 27**2
        scale = np.clip((np.dot(use * center, match_position) + precision)
                        / (np.dot(use * center, center) + precision), 0.86, 1.14)
        intercept = np.average(match_position, weights=use) - scale * weighted_mean
    start = max(0.0, min(length - scale * end, intercept - scale * end * 0.5))
    agreement = np.abs(match_position - start - scale * relative) < 10
    support = np.bincount(frame[agreement], weights[agreement], minlength=len(distance))
    possible = weights.sum()
    reliability = float(use.sum() / max(possible, 1e-8)) if len(frame) else 0.0
    if (support > 0).mean() < 0.24:
        reliability *= 0.5
    return start, scale * end, reliability


def run(base, vo, archive, track_data, simulate):
    station, circuit = frame_labels(archive, track_data)
    if simulate:
        fids = np.repeat(archive["tid"], archive["tc"])[archive["hq"]]
        ids, first = np.unique(fids, return_index=True)
        ids = ids[np.argsort(first)]
        counts = np.diff(np.r_[np.sort(first), len(fids)])
        indexes, scores = archive["hI"], archive["hS"]
    else:
        ids, counts = archive["vid"], archive["vc"]
        indexes, scores = archive["vI"], archive["vS"]
    result = base.set_index("clip_id").loc[ids].copy()
    result["retrieval_confidence"] = 0.0
    unseen = ({"2025_british", "2025_spanish", "2025_hungarian"} if simulate
              else {"2025_dutch", "2025_miami", "2025_são_paulo"})
    offset = np.r_[0, np.cumsum(counts)]
    for i, clip in enumerate(ids):
        row = result.loc[clip]
        if row.track in unseen:
            continue
        map_station, map_fraction, _, _, length = track_data[row.track]
        local, _, end = odometry(vo[clip], row["T"])
        count = counts[i]
        local_at_frames = local[np.minimum(np.arange(count), len(local) - 1)]
        sl = slice(offset[i], offset[i + 1])
        ind, sim = indexes[sl, :18], scores[sl, :18].astype(np.float32)
        prior = np.interp(row.fs, map_fraction, map_station)
        start, span, confidence = robust_position(
            local_at_frames, end, station[ind], circuit[ind] == row.track, sim, prior, length)
        if confidence == 0:
            continue
        new_start = np.interp(start, map_station, map_fraction)
        new_end = np.interp(start + span, map_station, map_fraction)
        times = np.linspace(0.25, 0.75, 6) * row["T"]
        relative = np.interp(times, np.arange(len(local)) * 0.1, local)
        result.at[clip, "fs"] = new_start
        result.at[clip, "fe"] = new_end
        result.at[clip, "fts"] = np.interp(start + relative * span / max(end, 1),
                                           map_station, map_fraction)
        result.at[clip, "retrieval_confidence"] = confidence
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--vo", type=Path, required=True)
    parser.add_argument("--neighbors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    base = pd.read_pickle(args.base)
    vo = np.load(args.vo, allow_pickle=True).item()
    with np.load(args.neighbors) as archive:
        placements = run(base, vo, archive, maps("tracks"), args.sim)
    placements.to_pickle(args.output)
    print(placements.retrieval_confidence.describe(), flush=True)


if __name__ == "__main__":
    main()
