"""Infer circuit speed profiles from independent, high-confidence visual placements."""
import argparse
from pathlib import Path
import zlib

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from graph_localization import geometric_cost, maps, odometry


def fold(clip):
    return zlib.crc32(clip.encode()) % 5


def references(placements, tracks, motions, variant):
    profiles = {}
    for name, rows in placements.groupby("track"):
        station, fractions, _, heading, length = tracks[name]
        size = len(heading)
        total = np.zeros((5, size))
        dispersion = total.copy()
        counts = total.copy()
        for row in rows.itertuples():
            clip = row.Index
            baseline = variant.loc[clip]
            start = np.interp(row.fs, fractions, station)
            end_station = np.interp(row.fe, fractions, station)
            distance, yaw, end = odometry(motions[clip], row.T)
            if end < 25 or (end_station - start) / end < 0.75:
                continue
            if baseline.track != name or abs(baseline.fs - row.fs) * length > 33:
                continue
            scale = (end_station - start) / end
            cost = geometric_cost(np.array([start]), np.array([scale]), distance[::3],
                                  yaw[::3], heading, end, length)[0, 0]
            if cost > 0.9:
                continue
            pos = np.clip(np.rint(start + scale * distance[:-1]).astype(int), 0, size - 1)
            speed = gaussian_filter1d(np.diff(distance), 2) * 10
            bucket = fold(clip)
            weight = 1 / (0.15 + cost)
            np.add.at(total[bucket], pos, speed * weight)
            np.add.at(dispersion[bucket], pos, speed**2 * weight)
            np.add.at(counts[bucket], pos, weight)
        count, speed_sum, speed2 = [
            gaussian_filter1d(x.sum(axis=0) - x, 14, axis=1) for x in (counts, total, dispersion)]
        speed = speed_sum / np.maximum(count, 1e-8)
        deviation = np.sqrt(np.maximum(12.25, speed2 / np.maximum(count, 1e-8) - speed**2))
        support = np.clip(count / 2.4, 0, 1)
        profiles[name] = (speed, deviation, support)
        print(name, "speed coverage", np.round((support >= 0.5).mean(), 3), flush=True)
    return profiles


def run(base, refined, motion, tracks, circuits):
    result = refined.set_index("clip_id").copy()
    base = base.set_index("clip_id").loc[result.index]
    selected = result[result.track.isin(circuits)]
    profiles = references(selected, tracks, motion, base)
    different = []
    for row in selected.itertuples():
        i = row.Index
        station, frac, _, ref, length = tracks[row.track]
        old = np.interp(row.fs, frac, station)
        distance, yaw, end = odometry(motion[i], row.T)
        speeds, deviations, support = [data[fold(i)] for data in profiles[row.track]]
        span = np.interp(row.fe, frac, station) - old
        rows = np.arange(0, max(1, length - 0.91 * end), 3)
        factors = np.linspace(0.91, 1.09, 10)
        local_distance = distance[:-1:4]
        local_speed = gaussian_filter1d(np.diff(distance), 2)[::4] * 10
        objective = geometric_cost(rows, factors, distance[::3],
                                   gaussian_filter1d(yaw, 2)[::3], ref, end, length)
        for j, scale in enumerate(factors):
            sample = np.clip((rows[:, None] + scale * local_distance[None, :]).astype(int),
                             0, len(speeds) - 1)
            residual = (speeds[sample] - local_speed[None, :]) / (deviations[sample] + 2)
            residual = np.minimum(4, np.sqrt(1 + residual**2) - 1)
            coverage = support[sample]
            speed_cost = (residual * coverage).mean(axis=1) + 0.75 * (1 - coverage.mean(axis=1))
            objective[:, j] += 0.55 * speed_cost
        objective += 0.23 * np.minimum(1.0, np.abs(rows[:, None] - old) / 80)
        best = np.unravel_index(np.argmin(objective), objective.shape)
        proposed = rows[best[0]]
        scale = factors[best[1]]
        delta = abs(proposed - old)
        weight = 0.65 if delta < 35 else 1.0
        start = old + weight * (proposed - old)
        new_span = span + weight * (scale * end - span)
        timestamps = np.linspace(0.25, 0.75, 6) * row.T
        d = np.interp(timestamps, np.arange(len(distance)) * 0.1, distance)
        result.at[i, "fs"] = np.interp(start, station, frac)
        result.at[i, "fe"] = np.interp(start + new_span, station, frac)
        result.at[i, "fts"] = np.interp(start + d * new_span / max(1, end), station, frac)
        different.append(delta)
    print("Placement changes > 35 m:", np.count_nonzero(np.asarray(different) > 35), flush=True)
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "refined", "motion", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    circuits = (["2025_british", "2025_hungarian", "2025_spanish"] if args.sim
                else ["2025_dutch", "2025_miami", "2025_são_paulo"])
    result = run(pd.read_pickle(args.base), pd.read_pickle(args.refined),
                 np.load(args.motion, allow_pickle=True).item(), maps("tracks"), circuits)
    result.to_pickle(args.output)


if __name__ == "__main__":
    main()
