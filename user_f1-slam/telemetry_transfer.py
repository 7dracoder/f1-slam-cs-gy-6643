"""Recover short trajectories from time-consistent matches to labeled training clips."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fuse import TS
from graph_localization import maps
from metric import umeyama


def line_matches(ind, sim, references, reference_offsets, target_start,
                 target_length, target_track, metadata):
    clip_no = references[ind]
    target_time = np.arange(len(ind))[:, None] * 0.1
    reference_time = (ind - reference_offsets[clip_no]) * 0.1
    mask = metadata.track.to_numpy()[clip_no] == target_track
    mask &= np.abs(reference_time - target_time) < 16
    start_gap = (metadata.fraction_start.to_numpy()[clip_no] - target_start) * target_length
    mask &= np.abs(start_gap) < 800
    mask &= sim > 0.74
    clip_no, ref_time, weight = clip_no[mask], reference_time[mask], sim[mask]
    query = np.broadcast_to(target_time, ind.shape)[mask]
    order = np.argsort(clip_no, kind="stable")
    cut = np.r_[0, np.flatnonzero(np.diff(clip_no[order])) + 1, len(order)]
    proposals = []
    for low, high in zip(cut[:-1], cut[1:]):
        if high - low < 7:
            continue
        j = order[low:high]
        diff = ref_time[j] - query[j]
        bins = np.rint(diff * 10).astype(int)
        b, inv = np.unique(bins, return_inverse=True)
        w = np.exp(38 * (weight[j] - 1))
        hist = np.bincount(inv, w)
        # Nearby 10 Hz samples can be on opposite sides of the quantization boundary.
        score = hist.copy()
        for k, key in enumerate(b):
            score[k] += 0.65 * hist[(np.abs(b - key) == 1)].sum()
        i = score.argmax()
        use = np.abs(bins - b[i]) <= 1
        coverage = len(np.unique(query[j][use])) / len(ind)
        if coverage < 0.17:
            continue
        intercept = float(np.average(diff[use], weights=w[use]))
        quality = float(score[i] / max(len(ind), 1))
        median_sim = float(np.median(weight[j][use]))
        proposals.append((quality, int(clip_no[j[0]]), intercept, coverage, median_sim))
    return sorted(proposals, reverse=True)[:14]


def predict(base, archive, tracks, meta, telemetry, simulate):
    row_ids = archive["tid"]
    meta = meta.set_index("clip_id").loc[row_ids]
    references = np.repeat(np.arange(len(row_ids)), archive["tc"])
    ref_offsets = np.r_[0, np.cumsum(archive["tc"])]
    if simulate:
        query_clips = row_ids[references[archive["hq"]]]
        clips, starts = np.unique(query_clips, return_index=True)
        clips = clips[np.argsort(starts)]
        offsets = np.r_[np.sort(starts), len(query_clips)]
        I, S = archive["hI"], archive["hS"]
    else:
        clips, offsets = archive["vid"], np.r_[0, np.cumsum(archive["vc"])]
        I, S = archive["vI"], archive["vS"]
    out = {}
    base = base.set_index("clip_id").loc[clips]
    known = set(meta.track)
    for i, row in enumerate(base.itertuples()):
        if row.track not in known:
            continue
        clip = row.Index
        length = tracks[row.track][-1]
        sl = slice(offsets[i], offsets[i + 1])
        hits = line_matches(I[sl, :24], S[sl, :24].astype(np.float32), references, ref_offsets,
                            row.fs, length, row.track, meta)
        paths = []
        for quality, rid, dt, coverage, similarity in hits:
            if dt < -0.25 or dt + row.T > meta.iloc[rid].duration_s + 0.25:
                continue
            if coverage < 0.25:
                continue
            data = telemetry[row_ids[rid]]
            tt = np.arange(len(data)) * 0.1
            k = np.r_[0, row.T, TS * row.T] + dt
            fractions = np.interp(k, tt, data[:, 4])
            fs, fe = fractions[:2]
            start_delta = length * abs(fs - row.fs)
            span_delta = length * abs((fe - fs) - (row.fe - row.fs))
            if start_delta > 35 or span_delta > 40:
                continue
            coordinates = np.array([np.interp(k[2:], tt, axis) for axis in data[:, :2].T]).T
            paths.append((quality, fs, fe, coordinates, coverage, similarity))
        if not paths:
            continue
        template = paths[0][3]
        scores = np.asarray([p[0]**2 for p in paths])
        fs, fe = np.average(np.asarray([p[1:3] for p in paths]), axis=0, weights=scores)
        shape = np.average(np.asarray([umeyama(p[3], template) for p in paths]), axis=0, weights=scores)
        out[clip] = float(fs), float(fe), shape, paths[0][0], paths[0][4], paths[0][5]
    return out


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "neighbors", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    import unicodedata

    metadata = pd.read_csv("train.csv")
    metadata["track"] = metadata.track.map(lambda track: unicodedata.normalize("NFC", track))
    with np.load(args.neighbors) as archive:
        output = predict(pd.read_pickle(args.base), archive, maps("tracks"), metadata,
                         np.load("tel10.npy", allow_pickle=True).item(), args.sim)
    np.save(args.output, output, allow_pickle=True)
    print("Matching full telemetry segments", len(output), flush=True)


if __name__ == "__main__":
    main()
