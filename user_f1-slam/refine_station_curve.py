"""Optimize start, span and the within-clip speed profile against circuit geometry."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from graph_localization import maps, odometry


def fit(row, motion, route):
    station, fraction, _, heading, length = route
    d, yaw, end = odometry(motion, row.T)
    sample = np.arange(1, len(d) - 1, 3)
    d = np.minimum(d, end)
    base = np.interp(row.fs, fraction, station)
    base_span = np.interp(row.fe, fraction, station) - base
    t = np.arange(len(d)) * 0.1
    yaw = gaussian_filter1d(yaw, 2)
    x = np.arange(len(heading))
    u = d[sample] / max(end, 1)
    knots = np.linspace(0, 1, 5)
    linear_interp = np.array([np.interp(u, knots, impulse) for impulse in np.eye(5)]).T
    span_initial = np.clip(base_span, end * 0.88, end * 1.12)
    scale_initial = np.clip(span_initial / max(end, 1), 0.88, 1.12)
    # Holding the endpoints explicit allows small, smooth timing corrections between them.
    def residual(par):
        start, span = par[:2]
        warp = linear_interp @ np.r_[0, par[2:], 0]
        place = start + span * u + warp
        err = np.interp(place, x, heading) - yaw[sample]
        centered = err - np.median(err)
        angle = centered / 0.070
        diff = np.diff(err) / 0.050
        angular_constraint = np.clip(angle, -5, 5) * 0.75
        change_constraint = np.clip(diff, -5, 5) * 0.50
        regularization = np.r_[(start - base) / 23,
                               (span - end) / 23,
                               par[2:] / 8,
                               np.diff(np.r_[0, par[2:], 0], n=2) / 12,
                               max(0, start + span - length) / 2]
        return np.r_[angular_constraint, change_constraint, regularization]
    lower = [max(0, base - 32), 0.84 * end, -25, -25, -25]
    upper = [min(length, base + 32), 1.16 * end, 25, 25, 25]
    fit = least_squares(residual, [base, end * scale_initial, 0, 0, 0],
                        bounds=(lower, upper), loss="soft_l1", max_nfev=24)
    start, span = fit.x[:2]
    speed = np.interp(np.linspace(0.25, 0.75, 6) * row.T, t, d) / max(end, 1)
    s = np.interp(speed, knots, np.r_[0, fit.x[2:], 0]) + start + span * speed
    return (np.interp(start, station, fraction),
            np.interp(start + span, station, fraction),
            np.interp(s, station, fraction))


def run(base, motions, map_data, circuits):
    result = base.set_index("clip_id").copy()
    for row in result[result.track.isin(circuits)].itertuples():
        start, end, points = fit(row, motions[row.Index], map_data[row.track])
        for key, val in zip(("fs", "fe", "fts"), (start, end, points)):
            result.at[row.Index, key] = 0.7 * val + 0.3 * getattr(row, key)
    return result.reset_index()


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "motion", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    circuits = (["2025_british", "2025_hungarian", "2025_spanish"] if args.sim
                else ["2025_dutch", "2025_miami", "2025_são_paulo"])
    output = run(pd.read_pickle(args.base), np.load(args.motion, allow_pickle=True).item(),
                 maps("tracks"), circuits)
    output.to_pickle(args.output)


if __name__ == "__main__":
    main()
