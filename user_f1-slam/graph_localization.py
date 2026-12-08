"""Refine unseen-circuit clip start and span using geometry and temporal image matches."""
import argparse
from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr


def maps(directory):
    result = {}
    for file in Path(directory).glob("*.csv"):
        data = pd.read_csv(file)
        circuit = unicodedata.normalize("NFC", data.track.iloc[0])
        xy = data[["x_m", "y_m"]].to_numpy()
        station = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        grid = np.arange(0, station[-1] + 1)
        x, y = (np.interp(grid, station, axis) for axis in xy.T)
        heading = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        result[circuit] = (station, data.fraction.to_numpy(), xy,
                           gaussian_filter1d(heading, 5), station[-1])
    return result


def odometry(motion, duration):
    distance = np.r_[0, np.cumsum(np.linalg.norm(motion[:, :2], axis=1))]
    heading = np.r_[0, np.cumsum(motion[:, 2])]
    dt = max(0, duration - (len(distance) - 1) * 0.1)
    end = distance[-1] + np.median(np.diff(distance)[-4:]) * dt / 0.1
    return distance, heading, end


@njit(cache=True, parallel=True)
def geometric_cost(starts, scales, distance, observed, expected, end, length):
    costs = np.empty((len(starts), len(scales)), np.float32)
    for i in prange(len(starts)):
        for j in range(len(scales)):
            start, scale = starts[i], scales[j]
            if start + scale * end > length + 1:
                costs[i, j] = 1e6
                continue
            residuals = np.empty(len(distance))
            mean = 0.0
            for k in range(len(distance)):
                pos = min(start + distance[k] * scale, len(expected) - 1.00001)
                lo = int(pos)
                angle = expected[lo] + (pos - lo) * (expected[lo + 1] - expected[lo])
                residuals[k] = angle - observed[k]
                mean += residuals[k]
            mean /= len(distance)
            loss = 0.0
            local = 0.0
            for k in range(len(distance)):
                residual = residuals[k] - mean
                loss += np.sqrt(1 + (residual / 0.055) ** 2) - 1
                if k >= 3:
                    change = residuals[k] - residuals[k - 3]
                    local += np.sqrt(1 + (change / 0.06) ** 2) - 1
            costs[i, j] = (loss + 0.4 * local) / len(distance) + 0.09 * ((scale - 1) / 0.055)**2
    return costs


@njit(cache=True)
def link_statistics(pair, order, ds, qs, similarity, time_a, time_b):
    size = len(pair)
    output = np.zeros((size, 7), np.float64)
    offset = 0
    i = 0
    while i < size:
        j = i + 1
        while j < size and pair[order[j]] == pair[order[i]]:
            j += 1
        if j - i >= 7:
            selected = order[i:j]
            values = ds[selected]
            sequence = np.argsort(values)
            best = 0
            best_lo, best_hi, hi = 0, 0, 0
            for lo in range(len(values)):
                while hi < len(values) and values[sequence[hi]] - values[sequence[lo]] < 13:
                    hi += 1
                if hi - lo > best:
                    best, best_lo, best_hi = hi - lo, lo, hi
            keep = selected[sequence[best_lo:best_hi]]
            times_a, times_b = time_a[keep], time_b[keep]
            spread = min(np.max(times_a) - np.min(times_a), np.max(times_b) - np.min(times_b))
            if best >= 6 and spread >= 7 and best >= 0.43 * (j - i):
                output[offset, 0] = pair[order[i]]
                output[offset, 1] = np.median(qs[keep])
                output[offset, 2] = np.median(qs[keep] - ds[keep])
                output[offset, 3] = best
                output[offset, 4] = spread
                output[offset, 5] = np.mean(similarity[keep])
                output[offset, 6] = best / (j - i)
                offset += 1
        i = j
    return output[:offset]


def graph_links(archive, clips, locations, counts, tracks, keys, threshold):
    """Select pairs supported by repeated frame matches at a consistent displacement."""
    clips_of_frame = np.repeat(np.arange(len(clips)), counts)
    starts = np.r_[0, np.cumsum(counts)]
    frames = np.arange(len(clips_of_frame))
    local = frames - starts[clips_of_frame]
    odometer = np.concatenate([locations[i][np.minimum(np.arange(n), len(locations[i]) - 1)]
                               for i, n in enumerate(counts)]).astype(np.float32)
    inds, scores = archive[keys[0]][:, :12], archive[keys[1]][:, :12]
    active_frames = frames[tracks[clips_of_frame] >= 0]
    a = np.repeat(active_frames, inds.shape[1])
    b = inds[active_frames].ravel()
    sim = scores[active_frames].ravel()
    ca, cb = clips_of_frame[a], clips_of_frame[b]
    keep = (sim > threshold) & (tracks[ca] == tracks[cb]) & (ca != cb)
    a, b, ca, cb, sim = a[keep], b[keep], ca[keep], cb[keep], sim[keep].astype("float32")
    swap = ca > cb
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    pair = np.minimum(ca, cb) * len(clips) + np.maximum(ca, cb)
    order = np.argsort(pair, kind="stable")
    results = link_statistics(pair, order, odometer[a] - odometer[b], odometer[a], sim,
                              local[a], local[b])
    left = results[:, 0].astype(int) // len(clips)
    right = results[:, 0].astype(int) % len(clips)
    return left, right, results[:, 1:]


def hypotheses(distance, heading, end, ref, length, prior, station_grid=3):
    starts = np.arange(0, max(1.0, length - 0.88 * end), station_grid)
    scales = np.linspace(0.88, 1.12, 13)
    # Consistent turn shape is strongest evidence; the clip's own VO provides a scale prior.
    smooth = gaussian_filter1d(heading, 2)
    cost = geometric_cost(starts, scales, distance[::3], smooth[::3], ref, end, length)
    if np.isfinite(prior):
        cost += 0.13 * np.minimum(1.0, np.abs(starts[:, None] - prior) / 60.0)
    idx = np.argsort(np.min(cost, axis=1))
    centers = []
    for i in idx:
        if all(abs(starts[i] - starts[j]) >= 32 for j in centers):
            centers.append(i)
            if len(centers) >= 14:
                break
    rows = []
    for i in centers:
        for ia in np.argsort(cost[i])[:2]:
            rows.append((starts[i], scales[ia], cost[i, ia]))
    return np.asarray(rows, np.float32)


def optimize(hyp, left, right, links, strength):
    """Damped min-sum inference over displacement-consistent pose hypotheses."""
    width = max(map(len, hyp))
    values = np.zeros((len(hyp), width, 3), np.float32)
    for i, h in enumerate(hyp):
        values[i, :, 2] = 1e5
        values[i, :len(h)] = h
    st, scale, unary = values.transpose(2, 0, 1)
    unary = unary - unary.min(axis=1, keepdims=True)
    left_deg = np.bincount(left, minlength=len(hyp)) + np.bincount(right, minlength=len(hyp))
    a, b, count, spread, similarity, ratio = links.T
    confidence = (np.minimum(1, count / 20) * np.minimum(1, spread / 24) * ratio
                  * np.clip((similarity - 0.86) / 0.105, 0.15, 1))
    weight = (strength * confidence / np.maximum(1, np.sqrt(
        (left_deg[left] + left_deg[right]) / 12))).astype(np.float32)
    left_position = st[left] + scale[left] * a[:, None]
    right_position = st[right] + scale[right] * b[:, None]
    disagree = np.abs(left_position[:, :, None] - right_position[:, None, :])
    penalty = (weight[:, None, None] * np.minimum(1.0, disagree / 38)).astype(np.float32)
    to_right = np.zeros((len(left), width), np.float32)
    to_left = to_right.copy()
    for _ in range(16):
        field = unary.copy()
        np.add.at(field, left, to_left)
        np.add.at(field, right, to_right)
        next_right = np.min(penalty + (field[left] - to_left)[:, :, None], axis=1)
        next_left = np.min(penalty + (field[right] - to_right)[:, None, :], axis=2)
        to_right = 0.55 * to_right + 0.45 * (next_right - next_right.min(axis=1, keepdims=True))
        to_left = 0.55 * to_left + 0.45 * (next_left - next_left.min(axis=1, keepdims=True))
    field = unary.copy()
    np.add.at(field, left, to_left)
    np.add.at(field, right, to_right)
    return values[np.arange(len(hyp)), field.argmin(axis=1)]


def refine_continuously(chosen, left, right, links, spans):
    """Adjust starts and spans using links that agree on the same placement mode."""
    n = len(chosen)
    starts, scales, _ = chosen.T.astype(np.float64)
    spans = np.asarray(spans)
    a, b, count, spread, similarity, ratio = links.T
    delta = starts[right] + scales[right] * b - starts[left] - scales[left] * a
    valid = (np.abs(delta) < 45) & (ratio >= 0.5)
    if not valid.any():
        return chosen
    left, right = left[valid], right[valid]
    a, b, delta = a[valid], b[valid], delta[valid]
    confidence = (np.minimum(1, count[valid] / 20)
                  * np.minimum(1, spread[valid] / 30)
                  * np.clip((similarity[valid] - 0.85) / 0.10, 0.2, 1)
                  * ratio[valid])
    i = np.arange(len(delta))
    regularization = len(delta) + np.arange(2 * n)
    row = np.r_[i, i, i, i, regularization]
    col = np.r_[left, right, n + left, n + right, np.arange(2 * n)]
    correction = np.zeros(2 * n)
    for _ in range(4):
        residual = delta - (correction[left] - correction[right]
                            + correction[n + left] * a / spans[left]
                            - correction[n + right] * b / spans[right])
        link_weight = np.sqrt(confidence / (1 + (residual / 9) ** 2))
        value = np.r_[link_weight, -link_weight, link_weight * a / spans[left],
                      -link_weight * b / spans[right], np.full(n, 0.4), np.full(n, 0.9)]
        system = coo_matrix((value, (row, col)), shape=(len(delta) + 2 * n, 2 * n)).tocsr()
        correction = lsqr(system, np.r_[link_weight * delta, np.zeros(2 * n)], iter_lim=130)[0]
    refined = chosen.copy()
    refined[:, 0] += np.clip(correction[:n], -25, 25)
    refined[:, 1] += np.clip(correction[n:], -20, 20) / spans
    return refined


def run(base, vo, archive, circuits, tracks, simulate=False, threshold=0.92):
    if simulate:
        frame_ids = np.repeat(archive["tid"], archive["tc"])[archive["hq"]]
        clips, indices = np.unique(frame_ids, return_index=True)
        clips = clips[np.argsort(indices)]
        counts = np.diff(np.r_[np.sort(indices), len(frame_ids)])
        keys = ("vvI", "vvS")
    else:
        clips, counts = archive["vid"], archive["vc"]
        keys = ("I", "S")
    base = base.set_index("clip_id").loc[clips]
    track_index = {circuit: i for i, circuit in enumerate(circuits)}
    clip_tracks = base.track.map(track_index).fillna(-1).to_numpy(dtype=int)
    selected = np.flatnonzero(clip_tracks >= 0)
    dense_index = np.full(len(clips), -1)
    dense_index[selected] = np.arange(len(selected))
    distances = [np.zeros(1)] * len(clips)
    all_hypotheses = []
    spans = []
    for i in selected:
        row = base.iloc[i]
        station, fraction, _, ref, length = tracks[row.track]
        distances[i], heading, end = odometry(vo[clips[i]], row["T"])
        spans.append(max(end, 1))
        prior = np.interp(row.fs, fraction, station)
        all_hypotheses.append(hypotheses(distances[i], heading, end, ref, length, prior))
    left, right, link_info = graph_links(archive, clips, distances, counts, clip_tracks, keys, threshold)
    print(f"Found {len(left)} links across {len(np.unique(np.r_[left, right]))} of {len(selected)} clips", flush=True)
    variants = {}
    left, right = dense_index[left], dense_index[right]
    solutions = {strength: optimize(all_hypotheses, left, right, link_info, strength)
                 for strength in (0.0, 0.7, 1.5)}
    solutions[2.0] = refine_continuously(solutions[0.7], left, right, link_info, spans)
    for strength, chosen in solutions.items():
        refined = base.copy()
        for i, (start, scale, _) in zip(selected, chosen):
            clip = clips[i]
            row = base.iloc[i]
            station, fraction, _, _, length = tracks[row.track]
            distance, _, end = odometry(vo[clip], row["T"])
            start = np.clip(start, 0, max(0, length - scale * end))
            refined.at[clip, "fs"] = np.interp(start, station, fraction)
            refined.at[clip, "fe"] = np.interp(start + scale * end, station, fraction)
            timestamps = np.linspace(0.25, 0.75, 6) * row["T"]
            local = np.interp(timestamps, np.arange(len(distance)) * 0.1, distance)
            refined.at[clip, "fts"] = np.interp(start + scale * local, station, fraction)
        variants[strength] = refined.reset_index()
    return variants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--vo", type=Path, required=True)
    parser.add_argument("--neighbors", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.92)
    args = parser.parse_args()
    circuits = ["2025_british", "2025_spanish", "2025_hungarian"] if args.sim else [
        "2025_dutch", "2025_miami", "2025_são_paulo"]
    archive = np.load(args.neighbors)
    vo = np.load(args.vo, allow_pickle=True).item()
    candidates = run(pd.read_pickle(args.base), vo, archive, circuits, maps("tracks"),
                     args.sim, args.threshold)
    for strength, prediction in candidates.items():
        destination = args.output.with_name(f"{args.output.stem}-{strength:.1f}.pkl")
        prediction.to_pickle(destination)
        print(destination, flush=True)


if __name__ == "__main__":
    main()
