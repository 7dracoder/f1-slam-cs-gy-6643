"""Average motion across video fragments with strong, time-consistent visual matches."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


@njit(cache=True)
def match_offsets(edge_ids, order, frames_a, frames_b, sims, nclips, threshold):
    output = np.empty((len(order), 6), np.float64)
    count = 0
    at = 0
    while at < len(order):
        end = at + 1
        while end < len(order) and edge_ids[order[end]] == edge_ids[order[at]]:
            end += 1
        if end - at >= 10:
            jj = order[at:end]
            shift_values = frames_b[jj] - frames_a[jj]
            centers = np.arange(shift_values.min(), shift_values.max() + 1)
            votes = np.zeros(len(centers), np.float64)
            for m in range(len(jj)):
                weight = 1.0 + 15 * max(0.0, sims[jj[m]] - threshold)
                index = shift_values[m] - centers[0]
                votes[index] += weight
                if index > 0:
                    votes[index - 1] += 0.4 * weight
                if index + 1 < len(votes):
                    votes[index + 1] += 0.4 * weight
            center = centers[np.argmax(votes)]
            select = np.abs(shift_values - center) <= 1
            good = jj[select]
            support = len(np.unique(frames_a[good]))
            spread = np.ptp(frames_a[good])
            if support >= 9 and spread >= 15 and len(good) >= 0.60 * len(jj):
                output[count] = np.array([edge_ids[jj[0]] // nclips, edge_ids[jj[0]] % nclips,
                                          shift_values[select].mean(), support, spread, sims[good].mean()])
                count += 1
        at = end
    return output[:count]


def synchronize(base, motions, archive, simulate, threshold):
    if simulate:
        fids = np.repeat(archive["tid"], archive["tc"])[archive["hq"]]
        ids, first = np.unique(fids, return_index=True)
        ids = ids[np.argsort(first)]
        counts = np.diff(np.r_[np.sort(first), len(fids)])
        I, S = archive["vvI"], archive["vvS"]
    else:
        ids, counts = archive["vid"], archive["vc"]
        I, S = archive["I"], archive["S"]
    rows = base.set_index("clip_id").loc[ids]
    tracks = rows.track.to_numpy()
    start_fracs = rows.fs.to_numpy()
    clip_index = np.repeat(np.arange(len(ids)), counts)
    offsets = np.r_[0, np.cumsum(counts)]
    in_clip = np.arange(len(clip_index)) - offsets[clip_index]
    query, kth = np.where(S[:, :10] >= threshold)
    target = I[query, kth]
    a, b = clip_index[query], clip_index[target]
    valid = (a != b) & (tracks[a] == tracks[b]) & (np.abs(start_fracs[a] - start_fracs[b]) < 0.19)
    a, b = a[valid], b[valid]
    query, target, kth = query[valid], target[valid], kth[valid]
    switch = a > b
    left = np.where(switch, target, query)
    right = np.where(switch, query, target)
    pair = np.minimum(a, b) * len(ids) + np.maximum(a, b)
    order = np.argsort(pair, kind="stable")
    links = match_offsets(pair, order, in_clip[left], in_clip[right], S[query, kth].astype(np.float32),
                          len(ids), threshold)
    m = [motions[clip] for clip in ids]
    sums = [np.zeros_like(x) for x in m]
    weights = [np.zeros((len(x), 1), np.float32) for x in m]

    def accumulate(a, b, offset, confidence):
        q = np.arange(len(m[a]))
        source = q + offset
        present = (source >= 0) & (source <= len(m[b]) - 1)
        if present.sum() < 12:
            return
        q, source = q[present], source[present]
        neighbor = np.column_stack([np.interp(source, np.arange(len(m[b])), v) for v in m[b].T])
        own = m[a][q]
        speed_delta = np.linalg.norm(neighbor[:, :2], axis=1) - np.linalg.norm(own[:, :2], axis=1)
        yaw_delta = np.cumsum(neighbor[:, 2] - own[:, 2])
        yaw_err = np.std(yaw_delta)
        if np.sqrt(np.mean(speed_delta**2)) > 0.75 or yaw_err > 0.11:
            return
        w = confidence / (1 + (speed_delta / 0.48)**2)
        sums[a][q] += w[:, None] * neighbor
        weights[a][q] += w[:, None]

    for left, right, offset, support, spread, similarity in links:
        confidence = (min(1, support / 35) * min(1, spread / 40)
                      * max(0.08, min(1, (similarity - threshold) / 0.024)))
        accumulate(int(left), int(right), offset, confidence)
        accumulate(int(right), int(left), -offset, confidence)
    output = {}
    count = 0
    for i, clip in enumerate(ids):
        count += (weights[i] > 0.1).sum() >= 15
        smoothed = sums[i] / np.maximum(weights[i], 1e-8)
        blend = 0.55 * np.minimum(1, weights[i] / 1.25)
        output[clip] = (m[i] * (1 - blend) + blend * smoothed).astype(np.float32)
    print(len(links), "edges,", count, "clips with material overlap", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    for key in ("base", "motion", "neighbors", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.955)
    parser.add_argument("--sim", action="store_true")
    args = parser.parse_args()
    with np.load(args.neighbors) as archive:
        output = synchronize(pd.read_pickle(args.base),
                             np.load(args.motion, allow_pickle=True).item(),
                             archive, args.sim, args.threshold)
    np.save(args.output, output)


if __name__ == "__main__":
    main()
