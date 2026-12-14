"""ATG-Transformer. Statistical enrollment, joint learning and native point inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numba
import numpy as np
from scipy.special import ndtr
import torch
from torch import nn
from torch.nn import functional as F

import prepare as env

# A0 = 19 scores + 72 decoded channels + remission. Then 16 A and 16 G.
C, CENTER, SLOTS, WIDTH, K, MODES = 19, 92, 16, 64, 16, 4
A_END, CHANNELS = 108, 124
BANKS = 4 * C  # bank index = 4 * group + 2 * domain + fold
ADDRESS = np.arange(SLOTS)
MISSING = K
SHRINKAGE = 64.0
INIT = env.RUNS / "initial.pt"
POOL = env.RUNS / "points.npy"
# The bank bounds give domain, group and fold. Addresses keep the original slot.
POINT = np.dtype(
    [
        ("x", "u1", CHANNELS),
        ("range", "u1"),
        ("outer", "u1", 8),
        ("query", "?"),
        ("weight", "<f8"),
        ("id", "<i4", 3),
    ]
)
RAW = np.dtype([("center", "<f4", CENTER), ("patch", "<f8", (2, SLOTS))])


def log(*args):
    print(*args, flush=True)


def numpy_rows(names, sequence=206):
    """Load only the requested coordinates from one drive, in native order."""
    parts = {name: [] for name in names}
    for s, _, path in env.shards():
        if s == sequence:
            with np.load(path) as data:
                for name in names:
                    parts[name].append(data[name])
    return [np.concatenate(parts.pop(k)) for k in names]


def quantile(values, weights, levels):
    """Left inverse of the weighted empirical CDF."""
    if not len(values):
        raise ValueError("A quantile requires observations")
    order = np.argsort(values, kind="stable")
    mass = np.cumsum(weights[order], dtype=np.float64)
    where = np.searchsorted(mass, np.asarray(levels) * mass[-1])
    return values[order[where]].astype(np.float64)


def location(values, weights, unit):
    med = quantile(values, weights, 0.5)
    mad = quantile(np.abs(values.astype(np.float64) - med), weights, 0.5)
    return med, max(mad, unit)


def local_edges(patch, mask, weight, modality):
    magnitude = np.abs(patch[:, modality][mask])
    w = np.repeat(weight, mask.sum(1))
    levels = (
        quantile(magnitude, w, [0.25, 0.5, 0.75])
        if modality == 0
        else np.array([0.5, 2.0, 8.0])
    )
    edges = np.r_[0.0, np.unique(levels[levels > 0]), np.inf]
    cuts, coarse = [], []
    for j, (lo, hi) in enumerate(zip(edges, edges[1:])):
        use = (magnitude >= lo) & (magnitude < hi)
        if lo:
            cuts.append(lo)
        coarse.extend([j, j])
        if use.any():
            med = quantile(magnitude[use], w[use], 0.5)
            if lo < med < hi:
                cuts.append(med)
                coarse.extend([j, j])
    return np.asarray(cuts), np.asarray(coarse, dtype=np.int64)


def cauchy_bins(edges, med, scale):
    """Integrate in angle coordinates, including both infinite tails."""
    z = (np.asarray(edges, dtype=np.longdouble) - med) / scale
    mass = np.diff(np.arctan(z))
    if np.any(mass <= 0):
        raise ArithmeticError("Collapsed Cauchy interval")
    return np.asarray(mass / mass.sum(), dtype=np.float64)


def fit_alphabet():
    """All measurement and normalization statistics come from mapped 206 only."""
    weight, center = numpy_rows(("weight", "center"))
    if len(weight) != 2303261 or not np.isclose(weight.sum(), 53041430, rtol=1e-12):
        raise ValueError("Incomplete target enrollment sample")
    levels = ndtr(4 * (2 * np.arange(1, K) - K) / (K - 2))
    nu = np.zeros((CHANNELS, K))
    stats = np.zeros((CHANNELS, 2))
    edges = np.full((CENTER + 2, K - 1), np.inf)
    coarse = np.full((2, K), -1, dtype=np.int64)

    def center_stats(t, observations=center):
        v = observations[:, t].copy()
        m, s = location(v, weight, 1e-6)
        cuts = np.unique(quantile(v, weight, levels))
        if v.min() == v.max():
            cuts = np.array([m - 5e-7, m + 5e-7])
        return (m, s), cuts, cauchy_bins(np.r_[-np.inf, cuts, np.inf], m, s)

    with ThreadPoolExecutor(3) as workers:
        for t, (loc, cuts, p) in enumerate(workers.map(center_stats, range(CENTER))):
            stats[t] = loc
            edges[t, : len(cuts)] = cuts
            nu[t, : len(p)] = p
    del center_stats, center
    patch, mask = numpy_rows(("patch", "mask"))
    for m in (0, 1):
        cuts, codes = local_edges(patch, mask, weight, m)
        edges[CENTER + m, : len(cuts)] = cuts
        coarse[m, : len(codes)] = codes
        boundaries = np.r_[-np.inf, -cuts[::-1], 0.0, cuts, np.inf]
        for b in range(SLOTS):
            use = mask[:, b]
            t = CENTER + m * SLOTS + b
            stats[t] = location(patch[use, m, b], weight[use], 1e-6)
            mass = cauchy_bins(boundaries, *stats[t])
            # Codes 2j and 2j+1 mean nonnegative and negative in magnitude interval j.
            nu[t, : len(codes)] = np.stack(
                (mass[len(mass) // 2 :], mass[: len(mass) // 2][::-1]), 1
            ).ravel()
    del patch
    (h,) = numpy_rows(("h",))
    h_stats = np.tile([0.0, 1.0], (56, 1))
    for t in range(56):
        if t == 7 or (t >= 8 and (t - 8) % 3 == 0):
            continue  # binary domain and masks
        use = slice(None) if t < 8 else mask[:, (t - 8) // 3]
        h_stats[t] = location(h[use, t], weight[use], 1e-3 if t == 0 else 1e-6)
    del h, mask
    outer, state = numpy_rows(("outer", "state"))
    outer_stats = np.empty((8, 6, 2))
    for b in range(8):
        use = state[:, b] != 2
        for t in range(6):
            outer_stats[b, t] = location(
                outer[use, b, t], weight[use], 1e-3 if t < 3 else 1e-6
            )
    log("206 alphabet sizes", (nu > 0).sum(1).tolist())
    return dict(
        edges=edges,
        coarse=coarse,
        nu=nu,
        stats=stats,
        h_stats=h_stats,
        outer_stats=outer_stats,
    )


def encode(rows, alphabet):
    """Fixed alphabets, explicit missing-pair code. No predicted or annotated classes."""
    edges = alphabet["edges"]
    x = np.empty((len(rows["center"]), CHANNELS), np.uint8)
    for t in range(CENTER):
        x[:, t] = np.searchsorted(edges[t], rows["center"][:, t], side="left")
    for m in (0, 1):
        v = rows["patch"][:, m]
        rank = np.searchsorted(edges[CENTER + m], np.abs(v), side="right")
        x[:, CENTER + m * SLOTS : CENTER + (m + 1) * SLOTS] = np.where(
            rows["mask"], 2 * rank + (v < 0), MISSING
        )
    strata = np.searchsorted([10.0, 25.0], rows["radius"], side="right").astype(
        np.uint8
    )
    return x, strata, rows["state"]


def context(rows, alphabet):
    def scale(v, spec):
        return (v - spec[..., 0]) / spec[..., 1]

    h = scale(rows["h"], alphabet["h_stats"])
    h[:, 8:].reshape(-1, 16, 3)[:, :, 1:] *= rows["mask"][:, :, None]
    outer = scale(rows["outer"], alphabet["outer_stats"])
    outer *= (rows["state"] != 2)[:, :, None]
    return np.column_stack((h, outer.reshape(len(h), 48))).astype(np.float32)


def inventory():
    records = []
    sizes = np.zeros(BANKS, np.int64)
    version = env.extraction_version()
    for sequence, indices, path in env.shards():
        with np.load(path) as data:
            info = json.loads(str(data["metadata"]))
        if info["version"] != version or [
            (r["sequence"], r["frame"]) for r in info["records"]
        ] != [(sequence, f) for f in indices]:
            raise ValueError(f"Unexpected extraction identity in {path}")
        for rec in info["records"]:
            domain = int(sequence != 206)
            sizes[2 * domain + rec["fold"] :: 4] += np.minimum(
                rec["mapped"], 128 if domain else 512
            )
            records.append(rec)
    env.verify_inventory(records)
    return np.r_[0, np.cumsum(sizes)]


def bank_indices(rows, sequence):
    split = (
        (rows["frame"] >= 224).astype(np.int64)
        if sequence == 206
        else env.fold(sequence, 0)
    )
    return 4 * rows["group"].astype(np.int64) + 2 * int(sequence != 206) + split


def place_rows(bounds, fields):
    """Group by bank while preserving (sequence, frame, slot) order within every bank."""
    cursor = bounds[:-1].copy()
    for index, (sequence, _, path) in enumerate(env.shards()):
        if index and index % 64 == 0:
            env.disk_check()
        with np.load(path) as source:
            data = {k: source[k] for k in set(fields) | {"group", "frame", "slot"}}
        bank = bank_indices(data, sequence)
        dest = np.empty(len(bank), np.int64)
        for j in np.unique(bank):
            take = bank == j
            dest[take] = np.arange(cursor[j], cursor[j] + take.sum())
            cursor[j] += take.sum()
        yield sequence, data, dest
    if not np.array_equal(cursor, bounds[1:]):
        raise ValueError("Enrollment sample sizes changed")


def encode_pool(bounds, alphabet, work):
    """Keep scalar codes for fitting. Raw continuous arrays are transient clustering inputs."""
    points = np.lib.format.open_memmap(
        POOL, mode="w+", dtype=POINT, shape=(bounds[-1],)
    )
    raw = np.memmap(work / "raw", mode="w+", dtype=RAW, shape=(len(points),))
    fields = ("weight", "query", "patch", "mask", "center", "radius", "state")
    for seq, data, dest in place_rows(bounds, fields):
        x, r, o = encode(data, alphabet)
        points["x"][dest], points["range"][dest], points["outer"][dest] = x, r, o
        points["weight"][dest], points["query"][dest] = data["weight"], data["query"]
        points["id"][dest] = np.column_stack(
            (np.full(len(x), seq), data["frame"], data["slot"])
        )
        raw["center"][dest], raw["patch"][dest] = data["center"], data["patch"]
    points.flush()
    raw.flush()
    return points, raw


@numba.njit(parallel=True)
def conditional_information(x, group, w):
    """Weighted I(X_t; X_p | group) for every strictly earlier center symbol."""
    gain = np.zeros((CENTER, CENTER))
    total = w.sum()
    for index in numba.prange(CENTER * (CENTER - 1) // 2):
        t = int((1 + math.sqrt(1 + 8 * index)) / 2)
        p = index - t * (t - 1) // 2
        freq = np.zeros((C, K, K))
        for i in range(len(w)):
            freq[group[i], x[t, i], x[p, i]] += w[i]
        value = 0.0
        for c in range(C):
            row = freq[c].sum(axis=1)
            col = freq[c].sum(axis=0)
            count = row.sum()
            for a in range(K):
                for b in range(K):
                    n = freq[c, a, b]
                    if n:
                        value += n * math.log(n * count / (row[a] * col[b]))
        gain[t, p] = max(0.0, value / total)
    return gain


def parents(points, bounds):
    ids = np.concatenate(
        [np.arange(bounds[j], bounds[j + 1]) for j in range(BANKS) if (j // 2) % 2 == 0]
    )
    cls = np.searchsorted(bounds[1:], ids, side="right") // 4
    data = points[ids]
    gain = conditional_information(
        data["x"][:, :CENTER].T.copy(), cls, data["weight"].copy()
    )
    return np.where(gain.max(1) > 0, gain.argmax(1), -1)


# Template enrollment --------------------------------------------------------


@numba.njit(parallel=True)
def cluster_features(center, patch, mask, stats):
    out = np.empty((len(center), 156))
    for i in numba.prange(len(center)):
        for t in range(CENTER):
            size = 19 if t < 19 else (72 if t < 91 else 1)
            out[i, t] = (center[i, t] - stats[t, 0]) / stats[t, 1] / math.sqrt(size)
        for m in range(2):
            for b in range(SLOTS):
                k = CENTER + m * 32 + b
                t = CENTER + m * 16 + b
                out[i, k] = (
                    (patch[i, m, b] - stats[t, 0]) / stats[t, 1] / math.sqrt(32)
                    if mask[i, b]
                    else 0.0
                )
                out[i, k + 16] = int(mask[i, b]) / math.sqrt(32)
    return out


@numba.njit(inline="always")
def squared_distance(a, b):
    result = 0.0
    for k in range(len(a)):
        delta = a[k] - b[k]
        result += delta * delta
    return result


@numba.njit(parallel=True)
def centroids(values, weight, member, count):
    """Fixed-order sums over tiles, independent of worker scheduling."""
    pieces = (len(values) + 8191) // 8192
    totals = np.zeros((pieces, count, values.shape[1] + 1))
    for j in numba.prange(pieces):
        for i in range(j * 8192, min(len(values), (j + 1) * 8192)):
            k = member[i]
            for t in range(values.shape[1]):
                totals[j, k, t] += values[i, t] * weight[i]
            totals[j, k, -1] += weight[i]
    means = totals.sum(axis=0)
    for k in range(count):
        for t in range(values.shape[1]):
            means[k, t] /= means[k, -1]
    return means[:, :-1]


@numba.njit(parallel=True)
def centroid_costs(values, means, member):
    dist = np.empty(len(values))
    for i in numba.prange(len(values)):
        dist[i] = squared_distance(values[i], means[member[i]])
    return dist


@numba.njit(parallel=True)
def assign(values, ids, member):
    cost = np.empty(len(member))
    for i in numba.prange(len(values)):
        old = member[i]
        best = squared_distance(values[i], values[ids[old]])
        winner = old
        for k in range(len(ids)):
            if k == old:
                continue
            d = squared_distance(values[i], values[ids[k]])
            if d < best or (d == best and winner != old and ids[k] < ids[winner]):
                best = d
                winner = k
        member[i] = winner
        cost[i] = best
    return cost


def cluster(values, weight):
    """Finite descent with real root representatives and no arbitrary iteration cutoff."""
    member = np.zeros(len(values), np.int64)
    mean = centroids(values, weight, member, 1)
    ids = np.array([centroid_costs(values, mean, member).argmin()])
    while len(ids) < MODES:
        residual = weight * assign(values, ids, member)
        i = residual.argmax()
        if not residual[i]:
            break
        ids = np.append(ids, i)
    while True:
        assign(values, ids, member)
        means = centroids(values, weight, member, len(ids))
        cost = centroid_costs(values, means, member)
        changed = False
        for k, old in enumerate(ids):
            candidates = np.flatnonzero(member == k)
            new = candidates[cost[candidates].argmin()]
            if cost[new] < cost[old]:
                ids[k] = new
                changed = True
        if not changed:
            return ids, member


def divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(np.broadcast_shapes(np.shape(numerator), np.shape(denominator))),
        where=denominator != 0,
    )


def counts(index, size, w):
    return np.bincount(index, weights=w, minlength=size)


def effective(total, squares):
    return divide(total * total, squares)


def backoff(frequency, prior, count):
    """B(f,p), with one effective count per conditioning event."""
    rate = count / (count + SHRINKAGE)
    return prior + rate[..., None] * (frequency - prior)


def categorical(hist, squares, prior):
    total = hist.sum(-1)
    count = effective(total, squares)
    return backoff(divide(hist, total[..., None]), prior, count), count


@numba.njit(parallel=True)
def token_counts(x, weight, assignment, count):
    hist = np.zeros((count, CHANNELS, K))
    squares = np.zeros((count, CHANNELS))
    for t in numba.prange(CHANNELS):
        for i in range(len(x)):
            v = x[i, t]
            if v != MISSING:
                k = assignment[i]
                hist[k, t, v] += weight[i]
                squares[k, t] += weight[i] ** 2
    return hist, squares


@numba.njit(parallel=True)
def center_frequencies(x, weight, assignment, parent):
    hist = np.zeros((MODES, CENTER, K, K))
    squares = np.zeros((MODES, CENTER, K))
    for t in numba.prange(CENTER):
        p = parent[t]
        if p >= 0:
            for i in range(len(x)):
                c, u = assignment[i], x[i, p]
                hist[c, t, u, x[i, t]] += weight[i]
                squares[c, t, u] += weight[i] ** 2
    return hist, squares


def pooled_frequencies(points, alphabet):
    hist = np.zeros((CHANNELS, K))
    for start in range(0, len(points), 500000):
        rows = points[start : start + 500000]
        hist += token_counts(
            rows["x"].copy(), rows["weight"].copy(), np.zeros(len(rows), np.int64), 1
        )[0][0]
    if np.any(hist[alphabet["nu"] == 0]):
        raise ArithmeticError("Observations outside valid bins")
    hist += 0.5 * (alphabet["nu"] > 0)
    return hist / hist.sum(1, keepdims=True)


def stratum(r, state, b):
    """Range and the same outer direction. Neither inner response enters this index."""
    return r * 3 + state[..., b % 8]


def local_donors(strata, u, a, g, w):
    """Nearest real member of the row centroid, with a parent donor for backed-off rows."""

    def pick(rows, size):
        mass = counts(rows, size, w)
        ma = divide(counts(rows, size, w * a), mass)
        mg = divide(counts(rows, size, w * g), mass)
        cost = (a - ma[rows]) ** 2 + (g - mg[rows]) ** 2
        minimum = np.full(size, np.inf)
        np.minimum.at(minimum, rows, cost)
        chosen = np.full(size, len(rows))
        ties = cost == minimum[rows]
        np.minimum.at(chosen, rows[ties], np.flatnonzero(ties))
        return chosen

    parent = pick(u, 4)
    chosen = pick(4 * strata + u, 36).reshape(9, 4)
    return np.where(chosen < len(u), chosen, parent), chosen == len(u)


def coarse_kernel(codes):
    d = int(codes.max()) + 1
    kernel = np.zeros((4, 4))
    kernel[:d, :d] = (15 / 16) * np.eye(d) + 1 / (16 * d)
    return kernel


def refinements(hist, squares, prior, codes):
    """Normalize independently inside each magnitude cell."""
    result = np.zeros_like(hist)
    for cell in np.unique(codes[codes >= 0]):
        take = codes == cell
        result[..., take], _ = categorical(
            hist[..., take], squares[..., take].sum(-1), prior[..., take]
        )
    return result


def local_tables(x, weight, assignment, ranges, state, raw, alphabet, root, pool):
    """Retained root emissions, paired 4 by 4 laws and within-cell refinements."""
    codes = alphabet["coarse"]
    retained = np.empty((SLOTS, 9, MODES, 2, K))
    joint = np.zeros((SLOTS, 9, 4, 4))
    n_eff = np.zeros((SLOTS, 9))
    fine = np.zeros((SLOTS, 9, 2, K))
    donor = np.full((SLOTS, 9, 4), -1, np.int64)
    fallback = np.ones((SLOTS, 9, 4), bool)
    for b in range(SLOTS):
        channels = np.array([CENTER + b, A_END + b])
        take = np.flatnonzero(x[:, CENTER + b] < K)
        a, g = x[take[:, None], channels].T.astype(np.int64)
        w = weight[take]
        s = stratum(ranges, state, b)[take].astype(np.int64)
        u, v = codes[0, a], codes[1, g]
        prior = root[:, channels, :]
        retained[b] = prior
        if not len(take):
            # No real row at this address. The single marked fallback is an
            # independent pooled law and receives no pairing interpretation.
            fine[b] = pool[channels]
            continue
        parent = counts(4 * u + v, 16, w)
        z = counts(16 * s + 4 * u + v, 144, w).reshape(9, 16)
        f, n_eff[b] = categorical(z, counts(s, 9, w * w), parent / parent.sum())
        joint[b] = f.reshape(9, 4, 4)
        norm = alphabet["stats"][channels, 1]
        pair = raw["patch"][take, :, b] / norm
        chosen, fallback[b] = local_donors(s, u, pair[:, 0], pair[:, 1], w)
        donor[b] = np.r_[take, -1][chosen]
        sr = MODES * s + assignment[take]
        ws = counts(sr, 9 * MODES, w * w).reshape(9, MODES)
        for m, symbol in enumerate((a, g)):
            table = counts(sr * K + symbol, 9 * MODES * K, w).reshape(9, MODES, K)
            retained[b, :, :, m], _ = categorical(table, ws, prior[:, m])
            hist = table.sum(1)
            sq = counts(s * K + symbol, 9 * K, w * w).reshape(9, K)
            base = pool[channels[m]].copy()
            for cell in np.unique(codes[m, codes[m] >= 0]):
                inside = codes[m] == cell
                base[inside] /= base[inside].sum()
            bank = refinements(hist.sum(0), sq.sum(0), base, codes[m])
            fine[b, :, m] = refinements(hist, sq, bank, codes[m])
    return dict(
        retained=retained,
        pair=joint,
        pair_n=n_eff,
        fine=fine,
        local_id=donor,
        fallback=fallback,
    )


def enroll_bank(rows, raw, alphabet, parent, pool):
    x, w = rows["x"].copy(), rows["weight"].copy()
    r, state = rows["range"].astype(np.int64), rows["outer"].copy()
    values = cluster_features(
        raw["center"], raw["patch"], x[:, CENTER:A_END] != K, alphabet["stats"]
    )
    ids, root = cluster(values, w)
    del values
    mass = counts(root, MODES, w)
    hist = counts(r * MODES + root, 3 * MODES, w).reshape(3, MODES)
    prior, _ = categorical(hist, counts(r, 3, w * w), mass / mass.sum())
    hist, squares = token_counts(x, w, root, MODES)
    bank, bank_n = categorical(hist.sum(0), squares.sum(0), pool)
    proto, _ = categorical(hist, squares, bank)
    hist, squares = center_frequencies(x, w, root, parent)
    center, _ = categorical(hist, squares, proto[:, :CENTER, None, :])
    tables = local_tables(x, w, root, r, state, raw, alphabet, proto, pool)
    local = tables.pop("local_id")
    reps = np.full((MODES, CHANNELS), MISSING, np.int64)
    reps[: len(ids)] = x[ids]
    address = np.stack([CENTER + ADDRESS, A_END + ADDRESS], axis=1)
    local_x = x[local[..., None], address[:, None, None, :]].astype(np.int64)
    local_x[local < 0] = MISSING
    root_id = np.full((MODES, 3), -1, np.int32)
    root_id[: len(ids)] = rows["id"][ids]
    local_id = rows["id"][local]
    local_id[local < 0] = -1
    return dict(
        prior=prior,
        center=center,
        freq=bank,
        count=bank_n,
        root_x=reps,
        local_x=local_x,
        root_id=root_id,
        local_id=local_id,
        **tables,
    )


def enroll(points, raw, bounds, alphabet):
    parent = parents(points, bounds)
    pool = pooled_frequencies(points, alphabet)
    banks = {}
    for j in np.flatnonzero(np.diff(bounds)):
        sl = slice(bounds[j], bounds[j + 1])
        start = time.monotonic()
        tables = enroll_bank(points[sl], raw[sl], alphabet, parent, pool)
        if not banks:
            banks = {k: np.zeros((BANKS, *v.shape), v.dtype) for k, v in tables.items()}
        for k, v in tables.items():
            banks[k][j] = v
        log(f"Bank {j}, {sl.stop - sl.start} donors, {time.monotonic() - start:.1f}s")
    return dict(**banks, parent=parent, bounds=bounds, **alphabet)


# Empirical predictor and normal-only scalar initialization -------------------


def local_laws(t, xi):
    """Factor K_A^T P K_G by the observed A row. Keep absent rows at zero prior."""
    pair, codes = t["pair"], t["coarse"]
    ka, kg = (
        torch.as_tensor(coarse_kernel(v.cpu().numpy()), device=pair.device)
        for v in codes
    )
    p = pair.sum(-1)
    empty = p.sum(-1) == 0
    u = ka[:, codes[0].clamp_min(0)]
    v = kg[:, codes[1].clamp_min(0)]
    # The sign/subdivision distribution is shared across modes within a coarse cell.
    fa, fg = t["fine"].unbind(-2)
    a = u * fa[..., None, :]
    independent = (pair.sum(-2) @ v)[..., None, :]
    conditional = (pair @ v) / torch.where(p > 0, p, 1.0)[..., None]
    conditional = torch.where((p > 0)[..., None], conditional, independent)
    g = (independent + xi[..., None, None] * (conditional - independent)) * fg[
        ..., None, :
    ]
    # With no pair anywhere in the parent, fine contains the two pooled marginals.
    a = torch.where(empty[..., None, None], fa[..., None, :], a)
    g = torch.where(empty[..., None, None], fg[..., None, :], g)
    p = p.clone()
    p[..., 0] += empty
    return p, a, g


def initial_local(t, gates):
    count = t["pair_n"]
    xi0 = count / (count + SHRINKAGE)
    xi = (xi0 * gates[None, :, 2, None] + (count > 0) * gates[None, :, 3, None]) / (
        1 - gates[None, :, 0, None]
    )
    return local_laws(t, xi)


def gate_tables(t):
    """Only the two extreme local joint laws and the count interpolate are needed."""
    n = t["pair_n"]
    p, a, g = local_laws(t, (n > 0).double())
    ma = (p[..., None] * a).sum(-2)
    mg = (p[..., None] * g).sum(-2)
    indep = ma[..., None] * mg[..., None, :]
    raw = (a * p[..., None]).transpose(-1, -2) @ g
    anchor = indep + (raw - indep) * (n / (n + SHRINKAGE))[..., None, None]
    return torch.stack((indep, anchor, raw), -1)


def parent_codes(x, parent):
    return torch.where(parent >= 0, x[:, parent.clamp_min(0)], 0)


def opposite(origin):
    """Bank identities in same-domain, other-domain order, both in the opposite fold."""
    return torch.stack((origin ^ 1, origin ^ 3), 1)


def query_blocks(points, bounds, device):
    """Order by acquisition domain to make its bisection an independent reduction."""
    groups = []
    for d in range(2):
        for b in range(BANKS):
            if (b // 2) % 2 == d:
                block = points[bounds[b] : bounds[b + 1]]
                groups.append((b, block, int(block["query"].sum())))
    total = sum(n for _, _, n in groups)
    data = torch.empty((total, CHANNELS + 10), dtype=torch.uint8, device=device)
    weight = torch.empty(total, dtype=torch.float64, device=device)
    frames = [set(), set()]
    index, spans = 0, []
    sizes = np.zeros((2, C))
    for b, block, n in groups:
        if n == 0:
            continue
        d, c = (b // 2) % 2, b // 4
        part = slice(index, index + n)
        chosen = block[block["query"]]
        frames[d].update(
            np.unique(chosen["id"][:, 0] * 10000 + chosen["id"][:, 1]).tolist()
        )
        data[part] = torch.from_numpy(
            np.column_stack(
                (np.full(n, b, np.uint8), chosen["range"], chosen["outer"], chosen["x"])
            )
        )
        weight[part] = torch.from_numpy(chosen["weight"].copy())
        sizes[d, c] += chosen["weight"].sum()
        spans.append((d, c, part))
        index += n
    middle = max(part.stop for d, _, part in spans if d == 0)
    # alpha_dc / total_dc = 1 / (sqrt(total_dc) * sum_k sqrt(total_dk)).
    for d, c, part in spans:
        weight[part] /= np.sqrt(sizes[d, c]) * np.sqrt(sizes[d]).sum()
    return data, weight, middle, [len(f) for f in frames]


def gate_factors(t, local, data, bank, b):
    """Slot probabilities under retention, independence, count and raw pairing."""
    s = data[:, 1].long() * 3 + data[:, 2 + b % 8]
    a, g = data[:, 10 + CENTER + b].long(), data[:, 10 + A_END + b].long()
    absent = a == MISSING
    a, g = a.clamp_max(K - 1), g.clamp_max(K - 1)
    keys = bank, b, s[:, None]
    root = t["retained"]
    retain = root[*keys, :, 0, a[:, None]] * root[*keys, :, 1, g[:, None]]
    alternatives = local[*keys, a[:, None], g[:, None]]
    return (
        torch.where(absent[:, None, None], 1.0, retain),
        torch.where(absent[:, None, None], 1.0, alternatives),
    )


def domain_fraction(terms, weight):
    """Positive Beta prior, scaled likelihoods and an internal solution in (0,1)."""
    m = terms.logsumexp(-1)
    both = m.isfinite().all(1)
    u, v = torch.where(both[:, None], m, 0.0).softmax(1).unbind(1)
    delta = v - u
    lo, hi = 0.0, 1.0
    for _ in range(54):
        a = (lo + hi) / 2
        grad = (
            -(weight * (delta / ((1 - a) * u + a * v))).sum().item()
            - 1 / a
            + 1 / (1 - a)
        )
        if grad > 0:
            hi = a
        elif grad < 0:
            lo = a
        else:
            return a
    return (lo + hi) / 2


def face_newton(a, gradient, hessian):
    """Minimize the local quadratic, including faces on the retention boundary.

    The quadratic can attain its minimum at zero or unit retention even though
    the exact objective cannot. The line search keeps every accepted step interior.
    """
    best, step = np.inf, None
    gradient = gradient - gradient[0]
    for mask in range(1, 16):
        free = [i for i in range(4) if mask & (1 << i)]
        h = hessian[np.ix_(free, free)]
        n = len(free)
        system = np.block([[h, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
        fixed = a.copy()
        fixed[free] = 0
        rhs = np.r_[(hessian @ fixed - gradient)[free], fixed.sum()]
        trial = a - fixed
        trial[free] += np.linalg.solve(system, rhs)[:-1]
        if np.min(trial) < -1e-12:
            continue
        trial = np.maximum(trial, 0.0)
        trial /= trial.sum()
        change = trial - a
        value = gradient @ change + 0.5 * change @ hessian @ change
        if value < best:
            best, step = value, change
    if step is None:
        raise ArithmeticError("No finite Newton direction")
    return step


def fit_slot(z, w):
    """Damped simplex Newton solve with a KKT and unpenalized-loss check."""
    anchor = np.array([0.5, 0.0, 0.5, 0.0])
    a = anchor.copy()

    def tensor(v):
        return torch.as_tensor(v, device=z.device, dtype=torch.float64)

    base = z @ tensor(anchor)
    for _ in range(100):
        den = z @ tensor(a)
        grad = -(z.T @ (w / den)).cpu().numpy() + a - anchor
        grad[0] += 1 / (1 - a[0]) - 1 / a[0]
        reduced = grad - grad[0]
        gap = np.max(np.abs(np.where(a > 1e-12, reduced, np.minimum(reduced, 0.0))))
        if gap < 1e-7:
            gain = (w * torch.log(den / base)).sum().item()
            if gain < -1e-8 or abs(a.sum() - 1) > 1e-12 or np.min(a) < 0:
                raise ArithmeticError("Invalid scalar fit")
            return a, float(gap), gain
        h = (z.T @ (z * (w / den.square())[:, None])).cpu().numpy() + np.eye(4)
        h[0, 0] += a[0] ** -2 + (1 - a[0]) ** -2
        step = face_newton(a, grad, h)
        rate = 1.0
        for _ in range(55):
            trial = a + rate * step
            if 0 < trial[0] < 1:
                delta = trial - a
                diff = -(w * torch.log1p((z @ tensor(delta)) / den)).sum().item()
                diff -= math.log1p(delta[0] / a[0]) + math.log1p(-delta[0] / (1 - a[0]))
                diff += delta @ (a - anchor) + 0.5 * (delta @ delta)
                if diff <= 1e-4 * (grad @ delta) + 1e-14:
                    a = np.maximum(trial, 0.0)
                    a /= a.sum()
                    break
            rate *= 0.5
        else:
            raise ArithmeticError("Slot line search failed")
    raise ArithmeticError(f"Slot fit failed stationarity check: {a}, {gap}")


@torch.no_grad()
def fit_gates(t, points, bounds, device):
    data, weights, middle, scans = query_blocks(points, bounds, device)
    local = gate_tables(t)
    terms = torch.empty((len(data), 2, MODES), dtype=torch.float64, device=device)
    indices = torch.arange(CENTER, device=device)
    support = t["prior"].sum((1, 2)) > 0

    def tiles(size):
        for start in range(0, len(data), size):
            sl = slice(start, min(start + size, len(data)))
            part = data[sl]
            ids = opposite(part[:, 0].long())
            yield sl, part, ids

    log(
        "Opposite-fold scalar queries",
        [middle, len(data) - middle],
        "represented scans",
        scans,
    )
    for sl, part, ids in tiles(16384):
        x = part[:, 10 : 10 + CENTER].long()
        p = parent_codes(x, t["parent"])
        center = t["center"][ids[:, :, None], :, indices, p[:, None], x[:, None]]
        value = t["prior"][ids, part[:, 1, None].long()].log() + center.log().sum(2)
        for b in range(SLOTS):
            r, v = gate_factors(t, local, part, ids, b)
            value += ((r + v[:, :, 1:2]) * 0.5).log()
        terms[sl] = value
    if not torch.isfinite(terms.amax((1, 2))).all():
        raise ValueError("Query without a valid opposite-fold prediction")
    domains = [slice(0, middle), slice(middle, len(data))]

    def domains_fit():
        return torch.tensor(
            [
                domain_fraction(terms[sl], weights[sl] * n)
                for sl, n in zip(domains, scans)
            ],
            device=device,
            dtype=torch.float64,
        )

    mix = domains_fit()
    log("Initial other-domain fractions", mix.tolist())
    log_prior = torch.stack((1 - mix, mix), 1).log()
    scale = weights * (sum(scans) / 2)
    z = torch.empty((len(data), 4), device=device, dtype=torch.float64)
    gates, diagnostics = [], []
    for b in range(SLOTS):
        for sl, part, ids in tiles(262144):
            r, v = gate_factors(t, local, part, ids, b)
            denominator = torch.where(
                support[ids][..., None], (r + v[:, :, 1:2]) * 0.5, 1.0
            )
            root = terms[sl] + log_prior[part[:, 0].long() // 2 % 2, :, None]
            post = root.flatten(1).softmax(-1).view_as(root) / denominator
            z[sl, 0] = (post * r).sum((1, 2))
            z[sl, 1:] = (post.sum(-1, keepdim=True) * v).sum(1)
        z /= z.amax(1, keepdim=True)
        a, gap, gain = fit_slot(z, scale)
        log(f"Slot {b:02}, weights {a}, KKT {gap:.2e}, log gain {gain:.6f}")
        coef = torch.as_tensor(a, device=device)
        gates.append(coef)
        diagnostics.append(dict(slot=b, kkt=gap, gain=gain))
        for sl, part, ids in tiles(262144):
            r, v = gate_factors(t, local, part, ids, b)
            new = r * coef[0] + (v @ coef[1:])[..., None]
            old = (r + v[:, :, 1:2]) * 0.5
            terms[sl] += torch.where(
                support[ids][..., None], new.log() - old.log(), 0.0
            )
    t["gate"] = torch.stack(gates)
    t["mix"] = domains_fit()
    log("Final other-domain fractions", t["mix"].tolist())
    return dict(
        queries=[middle, len(data) - middle],
        scans=scans,
        initial_mix=mix.tolist(),
        final_mix=t["mix"].tolist(),
        gates=t["gate"].tolist(),
        slots=diagnostics,
    )


# ATG-Transformer -------------------------------------------------------------


@torch.no_grad()
def cosine_init(module, outputs):
    """Deterministic DCT frames and sinusoidal identities. Only final corrections vanish."""
    phase = 0
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            rows, cols = layer.weight.shape
            d = max(rows, cols)
            k = ((torch.arange(rows, dtype=torch.float64) + phase) % d)[:, None]
            column = torch.arange(cols, dtype=torch.float64) + 0.5
            basis = torch.cos(math.pi * k * column / d) * torch.sqrt(
                (2.0 - (k == 0).double()) / d
            )
            layer.weight.copy_(basis)
            if layer.bias is not None:
                layer.bias.zero_()
            phase += 7
        elif isinstance(layer, nn.Embedding):
            angle = (torch.arange(layer.num_embeddings)[:, None] + phase + 1) * (
                10000.0 ** (-torch.arange(0, WIDTH, 2, dtype=torch.float64) / WIDTH)
            )
            layer.weight.copy_(torch.stack((angle.sin(), angle.cos()), -1).flatten(1))
            phase += layer.num_embeddings
        elif isinstance(layer, nn.LayerNorm):
            layer.weight.fill_(1.0)
            layer.bias.zero_()
    for layer in outputs:
        layer.weight.zero_()


class Attention(nn.Module):
    """Pre-LN, four heads of width 16. Normalize over legal memory positions only."""

    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(WIDTH)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.q = nn.Linear(WIDTH, WIDTH, bias=False)
        self.k = nn.Linear(WIDTH, WIDTH, bias=False)
        self.v = nn.Linear(WIDTH, WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 128), nn.GELU(), nn.Linear(128, WIDTH)
        )

    def forward(self, x, memory, *, causal=False, mask=None, relative=None):
        def heads(t):
            return t.unflatten(-1, (4, 16)).transpose(-2, -3)

        q = heads(self.q(self.query_norm(x)))
        kv = self.memory_norm(memory)
        k, v = heads(self.k(kv)), heads(self.v(kv))
        if relative is not None:
            v = v + heads(relative)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        x = x + self.out(y.transpose(-2, -3).flatten(-2))
        return x + self.ffn(x)


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.acquisition = nn.Linear(56, WIDTH)
        self.outer = nn.Linear(6, WIDTH)
        self.empty = nn.Embedding(1, WIDTH)
        self.bias = nn.Linear(5, 4, bias=False)
        self.value = nn.Linear(5, WIDTH, bias=False)
        self.block = Attention()
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, h, state):
        rays = h[:, 56:].reshape(-1, 8, 6)
        valid = state != 2
        empty = ~valid.any(-1, keepdim=True)
        mask = torch.cat((valid, empty), 1)
        y = torch.cat((self.outer(rays), self.empty.weight.expand(len(h), 1, -1)), 1)
        rel = F.pad(rays[:, :, :5], (0, 0, 0, 1))
        bias = self.bias(rel).masked_fill(~mask[..., None], -torch.inf)
        x = self.acquisition(h[:, :56])[:, None, :]
        out = self.block(
            x, y, mask=bias.transpose(1, 2)[:, :, None, :], relative=self.value(rel)
        )
        return self.norm(out[:, 0])


class Prefix(nn.Module):
    def __init__(self):
        super().__init__()
        self.symbol = nn.Embedding(K + 1, WIDTH)
        self.context = nn.Linear(WIDTH, WIDTH)
        self.layers = nn.ModuleList([Attention(), Attention()])
        self.norm = nn.LayerNorm(WIDTH)
        self.output = nn.Linear(WIDTH, 4, bias=False)

    def hidden(self, x, z, address):
        # Stable compaction leaves all missing positions at the end. The causal
        # mask makes this equivalent to handling each shorter stream separately.
        active = (x != MISSING).any(1)
        ids = torch.nonzero(active).flatten()
        result = z.new_zeros((*x.shape, WIDTH))
        if not len(ids):
            return result
        symbols = x[ids]
        order = torch.argsort((symbols == MISSING).int(), dim=1, stable=True)
        codes = address[order]
        prev = self.symbol(symbols.gather(1, order)) + codes
        shifted = torch.cat(
            (self.symbol.weight[K].expand(len(ids), 1, -1), prev[:, :-1]), 1
        )
        y = shifted + codes + self.context(z[ids])[:, None, :]
        for layer in self.layers:
            y = layer(y, y, causal=True)
        result[ids[:, None], order] = self.norm(y)
        return result.masked_fill((x == MISSING)[..., None], 0.0)

    def forward(self, x, z, address):
        return self.output(self.hidden(x, z, address))


class TemplatePool(nn.Module):
    """Represent observed donors and their channel statistics, with shared parameters."""

    def __init__(self):
        super().__init__()
        self.domain = nn.Embedding(2, WIDTH)
        self.summary = nn.Linear(K + 2, WIDTH)
        self.symbol = nn.Embedding(K + 1, WIDTH)
        self.block = Attention()
        self.norm = nn.LayerNorm(WIDTH)

    def pool(self, query, tokens):
        shape = tokens.shape[:-2]
        q = query.expand(*shape, WIDTH).reshape(-1, 1, WIDTH)
        z = self.block(q, tokens.reshape(-1, tokens.shape[-2], WIDTH))
        return self.norm(z).reshape(*shape, WIDTH)

    def forward(self, law, banks, group, block, channel):
        base = group[banks // 4] + self.domain(banks // 2 % 2)
        summary = torch.cat(
            (
                law.freq[banks],
                law.count[banks, :, None].log1p(),
                (law.count[banks, :, None] == 0).double(),
            ),
            -1,
        )
        common = self.summary(summary.float()) + channel + base[:, None, :]
        reps = common[:, None] + self.symbol(law.root_x[banks])
        root = self.pool((base + block[0])[:, None], reps)
        query = base[:, None] + block[None, 1:]
        # Each retained local pair can also attend to the root explaining it.
        pair = torch.stack((reps[:, :, CENTER:A_END], reps[:, :, A_END:]), 3).transpose(
            1, 2
        )
        root_token = root[:, None, :, None, :].expand(-1, SLOTS, -1, -1, -1)
        retained = self.pool(query[:, :, None], torch.cat((pair, root_token), 3))
        local_base = torch.stack((common[:, CENTER:A_END], common[:, A_END:]), 2)
        free = local_base[:, :, None, None] + self.symbol(law.local_x[banks])
        # A row borrowing its donor from the parent is marked explicitly.
        free = free + law.fallback[banks, ..., None, None] * self.summary.weight[:, -1]
        local = self.pool(query[:, :, None, None], free)
        return root, retained, local, reps[:, :, :CENTER], pair, free


class Emission(nn.Module):
    """One key and one additive correction per symbol, shared across latent modes."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.key = nn.Linear(WIDTH, 4 * K, bias=False)
        self.bias = nn.Linear(WIDTH, K, bias=False)

    def forward(self, mode, channel):
        h = self.norm(mode[..., None, :] + channel)
        return torch.cat(
            (self.key(h).unflatten(-1, (K, 4)), self.bias(h)[..., None]), -1
        )


class NormalLaw(nn.Module):
    """Fixed normal statistics and observed templates. Rebuild derived laws on load."""

    def __init__(self, tables):
        super().__init__()
        for k, v in tables.items():
            self.register_buffer(k, v, persistent=False)
        p, a, g = initial_local(tables, tables["gate"])
        self.register_buffer("local", torch.stack((a, g), -2), persistent=False)
        self.register_buffer("local_prior", p, persistent=False)
        self.register_buffer("supported", self.prior.sum((1, 2)) > 0, persistent=False)

    def bank_log_weights(self, ids, domain, correction):
        valid = self.supported[ids]
        other = (ids // 2 % 2) != domain[:, None]
        count = torch.where(
            other,
            (other & valid).sum(-1, keepdim=True),
            (~other & valid).sum(-1, keepdim=True),
        )
        logit = torch.logit(self.mix[domain]) + correction.double()
        logits = F.logsigmoid(torch.where(other, logit[:, None], -logit[:, None]))
        logits = logits - count.clamp_min(1).double().log()
        return F.log_softmax(logits.masked_fill(~valid, -torch.inf), -1)


class ATGTransformer(nn.Module):
    def __init__(self, tables):
        super().__init__()
        self.law = NormalLaw(tables)
        self.spatial = Spatial()
        self.channel = nn.Embedding(CHANNELS, WIDTH)
        self.group = nn.Embedding(C, WIDTH)
        self.block = nn.Embedding(1 + SLOTS, WIDTH)
        self.a = Prefix()
        self.g = Prefix()
        self.templates = TemplatePool()
        self.prior_q = nn.Linear(WIDTH, 16, bias=False)
        self.prior_k = nn.Linear(WIDTH, 16, bias=False)
        self.retain_q = nn.Linear(WIDTH, 16, bias=False)
        self.retain_k = nn.Linear(WIDTH, 16, bias=False)
        self.domain_q = nn.Linear(WIDTH, 1, bias=False)
        self.read_norm = nn.LayerNorm(WIDTH)
        self.head = Emission()
        cosine_init(self, self.corrections())

    def corrections(self):
        return (
            self.a.output,
            self.g.output,
            self.prior_q,
            self.retain_q,
            self.domain_q,
            self.head.bias,
        )

    def zero_corrections(self):
        return all(
            torch.count_nonzero(layer.weight).item() == 0
            for layer in self.corrections()
        )

    def encode(self, batch):
        x, r, state, h = batch
        z = self.spatial(h, state)
        ua = self.a(x[:, :A_END], z, self.channel.weight[:A_END])
        ug = self.g(x[:, A_END:], z, self.channel.weight[A_END:])
        return z, ua, ug

    def memory(self, banks):
        root, retained, local, center, pair, free = self.templates(
            self.law, banks, self.group.weight, self.block.weight, self.channel.weight
        )
        return (
            self.prior_k(root),
            self.retain_k(retained),
            self.prior_k(local),
            self.head(root, center),
            self.head(retained, pair),
            self.head(local, free),
        )

    def distributions(self, batch, features, group, origin=None, memory=None):
        """One candidate group per example. Return normalized log probabilities."""
        x, r, state, h = batch
        z, ua, ug = features
        law = self.law
        d = h[:, 7].long()
        ids = (
            (4 * group[:, None] + torch.arange(4, device=x.device))
            if origin is None
            else opposite(origin)
        )
        valid = law.supported[ids]
        # Use an existing bank to keep masked paths finite. Its mixture mass is zero.
        safe = torch.where(
            valid, ids, ids.masked_fill(~valid, -1).amax(1, keepdim=True)
        )
        if memory is None:
            banks, index = torch.unique(safe, return_inverse=True)
            memory = self.memory(banks)
        else:
            index = safe
        pk, rk, lk, ck, rc, lc = memory
        base = z + self.group(group)
        read = self.read_norm(base[:, None, :] + self.block.weight)
        mix = law.bank_log_weights(
            ids, d, self.domain_q(self.read_norm(base)).squeeze(-1)
        )
        pq = self.prior_q(read)
        sq = self.retain_q(read[:, 1:])
        root_change = (pq[:, None, 0, None] * pk[index]).sum(-1) * 0.25
        root = F.log_softmax(
            law.prior[safe, r[:, None]].log() + root_change.double(), -1
        )
        root = root + mix[..., None]
        address = torch.arange(SLOTS, device=x.device)
        s = r[:, None, None] * 3 + state[:, None, address % 8]
        source = (safe[..., None], address, s)
        target = (index[..., None], address, s)
        local_change = (pq[:, None, 1:, None] * lk[target]).sum(-1) * 0.25
        prior = F.log_softmax(law.local_prior[source].log() + local_change.double(), -1)
        retain = (sq[:, None, :, None] * rk[index]).sum(-1) * 0.25
        gate = torch.logit(law.gate[:, 0, None]) + retain.double()
        channels = torch.arange(CENTER, device=x.device)
        parent = parent_codes(x, law.parent)
        center = law.center[safe[..., None], :, channels, parent[:, None]].transpose(
            2, 3
        )

        def adjust(v, keys, u):
            correction = (keys[..., :4] * u[..., None, :]).sum(-1) * 0.5 + keys[..., 4]
            return F.log_softmax(v.log() + correction.double(), -1)

        center = adjust(center, ck[index], ua[:, None, None, :CENTER])
        pair = torch.stack((ua[:, CENTER:], ug), 2)[:, None, :, None]
        retained = adjust(law.retained[source], rc[index], pair)
        local = adjust(law.local[source], lc[target], pair)
        return root, center, prior, gate, retained, local

    def forward(self, batch, origin):
        """Opposite-fold training only. The annotated group selects the target law."""
        d = self.distributions(batch, self.encode(batch), origin // 4, origin)
        return ordered_loss(batch[0], self.law.nu, d)


# Exact inference on the star of local templates -----------------------------


def observed(logp, x):
    """Gather observed channel logs from [point, bank, mode, channel, symbol]."""
    index = x[:, None, None, :, None].clamp_max(K - 1)
    values = logp.gather(-1, index.expand(*logp.shape[:-1], 1)).squeeze(-1)
    return values.masked_fill(x[:, None, None, :] == MISSING, 0.0)


def slot_mixture(retained, free, prior, gate):
    # Retained and fresh draws are alternatives, shared across modalities.
    local = (prior[..., None] + free).logsumexp(2, keepdim=True)
    return torch.logaddexp(
        F.logsigmoid(gate)[..., None] + retained, F.logsigmoid(-gate)[..., None] + local
    )


def messages(x, d):
    root, center, prior, gate, retained, local = d
    prior, gate = prior.transpose(2, 3), gate.transpose(2, 3)

    def pair_values(v):
        a, g = v.transpose(2, 3).unbind(-2)
        fa = observed(a, x[:, CENTER:A_END])
        fg = observed(g, x[:, A_END:])
        return torch.stack((fa, fg, fa + fg), -1)

    r, free = pair_values(retained), pair_values(local)
    factors = slot_mixture(r, free, prior, gate)
    factors = factors.masked_fill(
        (x[:, None, None, CENTER:A_END] == MISSING)[..., None], 0.0
    )
    return root, observed(center, x[:, :CENTER]), factors, r, free


def marginal_logs(x, d):
    root, center, m, _, _ = messages(x, d)
    a, g, j = m.unbind(-1)

    def prefix(s):
        return (root[..., None] + s.cumsum(-1)).logsumexp((1, 2))

    joint = (root + center.sum(-1) + j.sum(-1)).logsumexp((1, 2))
    return prefix(torch.cat((center, a), -1)), prefix(g), joint


def predictive(prior, evidence, logits):
    """The posterior over banks and roots before each next observation."""
    before = F.pad(evidence[..., :-1].cumsum(-1), (1, 0))
    state = (prior[..., None] + before).flatten(1, 2).log_softmax(1)
    return (state[..., None] + logits.flatten(1, 2)).logsumexp(1)


def proper_loss(logq, x, nu):
    """Integrate the decreasing log-loss sensitivity in Section 6 without clipping."""
    valid = nu > 0
    logq = logq.masked_fill(~valid, 0.0)
    logr = torch.where(valid, nu, 1.0).log()
    eps, c = 1 / 64, 1 / 8
    z = torch.sqrt(eps + (1 - eps) * (logq - logr).exp())
    integral = torch.where(valid, 2 * logq.exp() / (z + c), 0.0).sum(-1)
    index = x.clamp_max(K - 1)[..., None]
    y = logq.gather(-1, index).squeeze(-1)
    tail = ((z + c).log() + logr - logq).gather(-1, index).squeeze(-1)
    # log(1+exp(t)) via logaddexp avoids a finite softplus cutoff.
    tail = torch.logaddexp(torch.zeros_like(tail), tail + math.log(2 * c / (1 - eps)))
    loss = 0.5 * (-y + integral + tail / c)
    keep = x != MISSING
    return torch.where(keep, loss, 0.0).sum(-1), -torch.where(keep, y, 0.0).sum(-1)


def ordered_loss(x, nu, d):
    """Both chain orders of the same joint. No second observation reaches a prefix net."""
    root, center, m, r, free = messages(x, d)
    a, g, j = m.unbind(-1)
    _, cc, prior, gate, retained, local = d
    prior, gate = prior.transpose(2, 3), gate.transpose(2, 3)
    retained, local = retained.transpose(2, 3), local.transpose(2, 3)
    cc = cc.masked_fill(nu[:CENTER] == 0, 0.0)
    first = root + center.sum(-1)
    objective = root.new_zeros(len(x))
    nll = -(first + j.sum(-1)).logsumexp((1, 2))
    checks = []
    for order in (0, 1):
        # order 0 is A then G, order 1 is G then A.
        evidence = root if order == 0 else root + g.sum(-1)
        q = predictive(evidence, center, cc)
        loss, logloss = proper_loss(q, x[:, :CENTER], nu[:CENTER])
        for stream, marginal in enumerate((a, g)):
            other = 1 - stream
            sl = slice(CENTER + stream * SLOTS, CENTER + (stream + 1) * SLOTS)
            fr = retained[..., stream, :].masked_fill(nu[sl] == 0, 0.0)
            fl = local[..., stream, :].masked_fill(nu[sl] == 0, 0.0)
            if order == stream:
                # First stream, after A0 if this is local appearance.
                p = slot_mixture(fr, fl, prior, gate)
                start = first if stream == 0 else root
                updates = marginal
            else:
                # Posterior after the complete other stream. Replace that slot's
                # marginal by its joint law exactly once, including at the root.
                p = slot_mixture(
                    fr + r[..., other, None], fl + free[..., other, None], prior, gate
                )
                opp = m[..., other]
                p = p - opp[..., None]
                start = first + opp.sum(-1)
                updates = j - opp
            q = predictive(start, updates, p)
            cur, plain = proper_loss(q, x[:, sl], nu[sl])
            loss = loss + cur
            logloss = logloss + plain
        objective = objective + 0.5 * loss
        checks.append((logloss - nll).abs().detach())
    return objective, nll, torch.stack(checks).amax()


# Measure-relative broad references and the common-class rejection test ------


def quadrature(length, device):
    # An n-point Gauss rule is exact through degree 2n-1 on the unit interval.
    nodes, weights = np.polynomial.legendre.leggauss((length + 2) // 2)
    return tuple(
        torch.as_tensor(v, device=device) for v in ((nodes + 1) / 2, weights / 2)
    )


def reference(prefix, x, nu, early, rule):
    """Log B_M,c / P_M,c. Pool groups before differencing consecutive prefix logs."""
    pooled = prefix.logsumexp(1) - math.log(prefix.shape[1])
    p = torch.diff(F.pad(pooled, (1, 0)), dim=-1)
    valid = x != MISSING
    lognu = nu[torch.arange(x.shape[1], device=x.device), x.clamp_max(K - 1)].log()
    ratio = (lognu - p).masked_fill(~valid, 0.0)
    node, weight = rule
    diffuse = torch.logaddexp(torch.log1p(-node), node.log() + ratio[..., None])

    def stage(length):
        count = valid[:, :length].sum(1)
        single = ratio[:, :length].masked_fill(~valid[:, :length], -torch.inf)
        single = single.logsumexp(-1) - count.clamp_min(1).double().log()
        integral = (diffuse[:, :length].sum(1) + weight.log()).logsumexp(-1)
        delta = torch.stack((torch.zeros_like(single), single, integral), 1).logsumexp(
            1
        ) - math.log(3.0)
        mass = pooled[:, length - 1] + delta
        value = mass[:, None] - prefix[:, :, length - 1]
        return torch.where(count[:, None] > 0, value, 0.0), count

    a, short = stage(early)
    b, long = stage(x.shape[1])
    both = ((short > 0) & (short < long))[:, None]
    return torch.where(both, torch.logaddexp(a, b) - math.log(2.0), b)


def rejection(u, v, j, a, g):
    """a,g are the log ratios of the two stage-averaged broad references."""
    joint_product = u + v
    logq = torch.stack(
        (j + a, j + g, joint_product, joint_product + a + g), -1
    ).logsumexp(-1) - math.log(4.0)
    groups = logq.shape[1]
    if groups == 1:
        return logq - j
    shared = torch.logaddexp(
        logq + math.log(groups - 1), logq.logsumexp(1, keepdim=True)
    )
    return shared - math.log(2 * groups - 1) - j


def readout(x, nu, logs, rules, *, detail=False):
    pa, pg, j = logs
    a = reference(pa, x[:, :A_END], nu[:A_END], 19, rules[0])
    g = reference(pg, x[:, A_END:], nu[A_END:], 8, rules[1])
    u, v = pa[:, :, -1], pg[:, :, -1]
    evidence = rejection(u, v, j, a, g)
    score, winner = evidence.min(1)
    return (score, winner, a, g, evidence) if detail else score


# Deployment ----------------------------------------------------------------


class InitialTables:
    """Compile the *same* distribution at zero corrections into observed log factors.

    No table depends on test labels or prefixes other than the declared parent.
    A nonzero residual invalidates this optimization. The all-class readout is shared.
    """

    def __init__(self, model, groups):
        if not model.zero_corrections():
            raise ValueError("A nonzero correction needs the full attention pass")
        law = model.law
        device = law.center.device
        banks = groups[:, None] * 4 + torch.arange(4, device=device)
        ids = banks.flatten()
        self.groups = len(groups)
        self.parent = law.parent
        weights = [
            law.bank_log_weights(
                banks, torch.full_like(groups, d), torch.zeros_like(groups)
            )
            for d in range(2)
        ]
        # [domain, range, class x bank x root]
        self.start = (
            law.prior[ids].transpose(0, 1).log()[None]
            + torch.stack(weights).flatten(1)[:, None, :, None]
        ).flatten(2)
        self.center = (
            law.center[ids].permute(2, 3, 4, 0, 1).reshape(CENTER * K * K, -1).log()
        )
        p = law.local_prior[ids]
        a, g = law.local[ids].unbind(-2)
        ar, gr = law.retained[ids].unbind(-2)
        f, h = (p[..., None] * a).sum(-2), (p[..., None] * g).sum(-2)
        joint = (a * p[..., None]).transpose(-1, -2) @ g

        def table(fresh, retained):
            rate = law.gate[None, :, 0, None, None, None]
            retained = retained.flatten(4)
            fresh = fresh.flatten(3).unsqueeze(3)
            values = rate * retained + (1 - rate) * fresh
            # Last symbol of each stratum is the identity for an absent slot.
            logv = F.pad(values.log(), (0, 1))
            return (
                logv.permute(1, 2, 4, 0, 3)
                .reshape(SLOTS * 9 * logv.shape[-1], -1)
                .contiguous()
            )

        self.a = table(f, ar)
        self.g = table(h, gr)
        self.j = table(joint, ar[..., None] * gr[..., None, :])
        self.channels = torch.arange(CENTER, device=device)
        self.address = torch.arange(SLOTS, device=device)

    def indices(self, x, r, state):
        c = self.channels * K * K + parent_codes(x, self.parent) * K + x[:, :CENTER]
        s = self.address * 9 + r[:, None] * 3 + state[:, self.address % 8]
        a, g = x[:, CENTER:A_END], x[:, A_END:]
        j = torch.where(a == K, K * K, a * K + g)
        return c, s * (K + 1) + a, s * (K + 1) + g, s * (K * K + 1) + j

    def __call__(self, x, r, state, domain):
        c, a, g, j = self.indices(x, r, state)
        start = self.start[domain, r]

        def pool(v):
            return v.unflatten(-1, (self.groups, 4 * MODES)).logsumexp(-1)

        base = self.center[c].cumsum(1) + start[:, None]
        last = base[:, -1]
        ac = pool(base)
        del base
        al = pool(last[:, None] + self.a[a].cumsum(1))
        pg = pool(start[:, None] + self.g[g].cumsum(1))
        joint = pool(last + self.j[j].sum(1))
        return torch.cat((ac, al), 1).transpose(1, 2), pg.transpose(1, 2), joint


def to_batch(x, r, state, h, device):
    return tuple(
        torch.as_tensor(t, device=device, dtype=torch.long) for t in (x, r, state)
    ) + (torch.as_tensor(h, device=device, dtype=torch.float32),)


def alphabet_of(model):
    return {
        k: getattr(model.law, k).cpu().numpy()
        for k in ("edges", "stats", "coarse", "nu", "h_stats", "outer_stats")
    }


class Deployment:
    """Take an immutable snapshot for inference. Keep all supported classes."""

    @torch.inference_mode()
    def __init__(self, model):
        self.model = model.eval()
        self.device = model.law.nu.device
        self.alphabet = alphabet_of(model)
        self.groups = model.law.supported.view(C, 4).any(1).nonzero().flatten()
        self.rules = [quadrature(n, self.device) for n in (A_END, SLOTS)]
        self.tables = (
            InitialTables(model, self.groups) if model.zero_corrections() else None
        )
        self.memory = None

    @torch.inference_mode()
    def neural_logs(self, batch):
        if self.memory is None:
            self.memory = self.model.memory(torch.arange(BANKS, device=self.device))
        z = self.model.encode(batch)
        values = []
        for c in self.groups:
            group = c.expand(len(batch[0]))
            d = self.model.distributions(batch, z, group, memory=self.memory)
            values.append(marginal_logs(batch[0], d))
        return tuple(torch.stack(items, 1) for items in zip(*values))

    @torch.inference_mode()
    def score(self, batch, *, detail=False, neural=False):
        x, r, state, h = batch
        if neural or self.tables is None:
            logs = self.neural_logs(batch)
        else:
            logs = self.tables(x, r, state, h[:, 7].long())
        result = readout(x, self.model.law.nu, logs, self.rules, detail=detail)
        return (*logs, *result) if detail else result

    @torch.inference_mode()
    def score_rows(self, rows, domain, tile):
        x, r, state = encode(rows, self.alphabet)
        if self.tables is None:
            h = context(rows, self.alphabet)
        else:
            # Other context terms enter only through the zero correction maps.
            h = np.zeros((len(x), 8), np.float32)
            h[:, 7] = domain
        batch = to_batch(x, r, state, h, self.device)
        parts = []
        for start in range(0, len(x), tile):
            parts.append(self.score(tuple(t[start : start + tile] for t in batch)))
        return torch.cat(parts).float().cpu().numpy()

    def predict(self, host, raw, tile, domain=0):
        slots = env.decode(raw)
        x = raw[slots]
        ids = np.flatnonzero(env.in_range(x))
        scores = np.zeros(len(raw), np.float32)
        if not len(ids):
            return scores
        center = env.center_features(host, x, ids)
        angles, index = env.angular_index(x, ids)
        for start in range(0, len(ids), 16384):
            sl = slice(start, start + 16384)
            rows = env.measurements(
                x, ids[sl], angles, index[sl], domain, context=self.tables is None
            )
            rows["center"] = center[sl]
            scores[slots[ids[sl]]] = self.score_rows(rows, domain, tile)
        if not np.isfinite(scores).all():
            raise ArithmeticError("Nonfinite point score")
        return scores


# Joint optimization and normal-only model selection -------------------------


def build_context(bounds, alphabet, work):
    """Avoid random reads of entire shards during stochastic sampling."""
    values = np.memmap(
        work / "context", mode="w+", dtype=np.float32, shape=(bounds[-1], 104)
    )
    for sequence, data, dest in place_rows(bounds, ("h", "outer", "state", "mask")):
        values[dest] = context(data, alphabet)
    values.flush()
    return values


class DomainSampler:
    """Two independent streams for variance pilots and optimization within a domain."""

    def __init__(self, domain, points, bounds):
        self.random, self.pilot = [
            np.random.default_rng([env.SEED, domain, stage]) for stage in (0, 1)
        ]
        self.groups = []
        mass = []
        for c in range(C):
            offset = 4 * c + 2 * domain
            start, end = bounds[offset], bounds[offset + 2]
            ids = start + np.flatnonzero(points["query"][start:end])
            if len(ids):
                w = points["weight"][ids].cumsum()
                self.groups.append((ids, w / w[-1]))
                mass.append(w[-1])
        self.alpha = np.sqrt(mass) / np.sqrt(mass).sum()
        self.allocation = np.ones(len(mass), np.int64)

    def sample(self, index, n, *, pilot=False):
        ids, cdf = self.groups[index]
        u = (self.pilot if pilot else self.random).random(n)
        return ids[np.searchsorted(cdf, u, side="right")]

    def allocate(self, gradient):
        var = np.ones(len(self.groups))
        for j in range(len(var)):
            a, b = (
                gradient(self.sample(j, 8, pilot=True), np.full(8, 1 / 8))
                for _ in range(2)
            )
            var[j] = (4 * (a - b).double().square().sum()).item()
        self.allocation.fill(1)
        importance = self.alpha**2 * var
        for _ in range(512 - len(var)):
            n = self.allocation
            self.allocation[np.argmax(importance / (n * (n + 1)))] += 1

    def draw(self):
        ids = np.concatenate([self.sample(j, n) for j, n in enumerate(self.allocation)])
        weights = np.repeat(self.alpha / self.allocation, self.allocation)
        return ids, weights


def check_loss(loss, plain, error):
    if (
        not torch.isfinite(loss).all()
        or not torch.isfinite(plain).all()
        or not (error <= 1e-9)
    ):
        raise ArithmeticError(
            f"Invalid prediction or inconsistent chain orders, gap {error.item()}"
        )


def gradient_vector(model):
    grads = [
        p.grad if p.grad is not None else torch.zeros_like(p)
        for p in model.parameters()
    ]
    value = nn.utils.parameters_to_vector(grads).detach()
    if not value.isfinite().all():
        raise ArithmeticError("Nonfinite parameter gradient")
    return value


def learning_rate(step):
    if step <= 256:
        return 3e-4 * step / 256
    return 3e-5 + 0.5 * 2.7e-4 * (
        1 + math.cos(math.pi * (step - 256) / (env.UPDATES[-1] - 256))
    )


def direction(target, source, second, step):
    """Project in the metric of the actual preconditioner. No subsequent momentum."""
    t, s = target.double(), source.double()
    second.mul_(0.99).add_(0.005 * (t.square() + s.square()))
    scale = 1 / ((second / (1 - 0.99**step)).sqrt() + 1e-8)
    norm = torch.dot(t, scale * t)
    cross = torch.dot(t, scale * s)
    coef = torch.where(
        norm > 0, cross / torch.where(norm > 0, norm, 1.0), 0.0
    ).clamp_max(0.0)
    update = scale * (t + s - coef * t)
    if not update.isfinite().all() or torch.dot(
        t, update
    ) < norm - 1e-10 * norm.clamp_min(1.0):
        raise ArithmeticError("Projection failed the target-gradient constraint")
    return update


class Trainer:
    def __init__(self, model, points, features):
        self.model = model.train()
        self.points = points
        self.features = features
        self.bounds = model.law.bounds.cpu().numpy()
        self.device = model.law.nu.device
        self.second = torch.zeros(
            sum(p.numel() for p in model.parameters()),
            dtype=torch.float64,
            device=self.device,
        )
        self.samplers = [DomainSampler(d, points, self.bounds) for d in (0, 1)]

    def gradient(self, ids, weight):
        self.model.zero_grad(set_to_none=True)
        for start in range(0, len(ids), 128):
            sl = slice(start, start + 128)
            indices = ids[sl]
            p = self.points[indices]
            batch = to_batch(
                p["x"].copy(),
                p["range"].copy(),
                p["outer"].copy(),
                self.features[indices],
                self.device,
            )
            origin = torch.as_tensor(
                np.searchsorted(self.bounds[1:], indices, side="right"),
                device=self.device,
            )
            loss, plain, gap = self.model(batch, origin)
            check_loss(loss, plain, gap)
            (loss * torch.as_tensor(weight[sl], device=self.device)).sum().backward()
        return gradient_vector(self.model)

    def step(self, step):
        self.model.train()
        if (step - 1) % 512 == 0:
            for sampler in self.samplers:
                sampler.allocate(self.gradient)
            log("Domain allocations", *[s.allocation.tolist() for s in self.samplers])
        target, source = [self.gradient(*sampler.draw()) for sampler in self.samplers]
        update = direction(target, source, self.second, step)
        with torch.no_grad():
            offset = 0
            for p in self.model.parameters():
                p.add_(
                    update[offset : offset + p.numel()].view_as(p),
                    alpha=-learning_rate(step),
                )
                offset += p.numel()


def normal_rows(host, sequence):
    """Only the full sensor scan reaches the host. Mapped centers select losses afterward."""
    if sequence not in (201, 34):
        raise ValueError("Expected a normal holdout")
    for frame in env.frames(sequence):
        x, slots, c, *_ = env.normal_scan(sequence, frame)
        ids = np.flatnonzero(c >= 0)
        if not len(ids):
            continue
        center = env.center_features(host, x, ids)
        angles, index = env.angular_index(x, ids)
        for start in range(0, len(ids), 4096):
            sl = slice(start, start + 4096)
            rows = env.measurements(x, ids[sl], angles, index[sl], int(sequence != 201))
            rows["center"] = center[sl]
            yield rows, c[ids[sl]], frame, slots[ids[sl]]


@torch.inference_mode()
def normal_report(model, host, sequence, *, losses, tail, tile):
    """Normal validation of the deployed bank mixture in native point order."""
    deploy = Deployment(model)
    count = np.zeros(C, np.int64)
    total = np.zeros((2, C))
    samples, groups = [], []
    for rows, labels, frame, slots in normal_rows(host, sequence):
        count += np.bincount(labels, minlength=C)
        if losses:
            h = context(rows, deploy.alphabet)
            batch = to_batch(*encode(rows, deploy.alphabet), h, deploy.device)
            target = torch.as_tensor(labels, device=deploy.device, dtype=torch.long)
            result = []
            for start in range(0, len(labels), 128):
                sl = slice(start, start + 128)
                part = tuple(x[sl] for x in batch)
                d = model.distributions(part, model.encode(part), target[sl])
                loss, plain, gap = ordered_loss(part[0], model.law.nu, d)
                check_loss(loss, plain, gap)
                result.append(torch.stack((loss, plain), 1))
            values = torch.cat(result).cpu().numpy()
            for m in range(2):
                total[m] += np.bincount(labels, weights=values[:, m], minlength=C)
        if tail:
            score = deploy.score_rows(rows, int(sequence != 201), tile)
            if len(score) != len(slots) or not np.isfinite(score).all():
                raise ValueError(f"Invalid normal scores at {sequence}/{frame}")
            samples.append(score)
            groups.append(labels)
    n = int(count.sum())
    if not n or (sequence == 201 and n != 49140080):
        raise ValueError("Unexpected mapped normal validation population")
    report = dict(sequence=sequence, count=count.tolist(), points=n)
    if losses:
        per_group = divide(total, count)
        alpha = np.sqrt(count) / np.sqrt(count).sum()
        for index, name in enumerate(("proper", "log_loss")):
            report[name] = dict(
                weighted=float(per_group[index] @ alpha),
                point=float(total[index].sum() / n),
                by_group=[
                    float(v) if k else None for k, v in zip(count, per_group[index])
                ],
            )
    if tail:
        scores = np.concatenate(samples)
        k = (n + 9999) // 10000
        cutoff = np.partition(scores, n - k)[n - k]
        top = np.flatnonzero(scores > cutoff)
        top = np.r_[top, np.flatnonzero(scores == cutoff)[: k - len(top)]]
        report["tail"] = dict(
            k=k,
            mean=float(scores[top].mean(dtype=np.float64)),
            groups=np.bincount(np.concatenate(groups)[top], minlength=C).tolist(),
        )
    return report


def save_model(model, tables, path, step):
    temp = path.with_suffix(".tmp")
    torch.save(dict(step=step, tables=tables, network=model.state_dict()), temp)
    temp.replace(path)


def load_model(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = ATGTransformer(state["tables"])
    model.load_state_dict(state["network"])
    if state["step"] == 0 and not model.zero_corrections():
        raise ValueError("Initial checkpoint has nonzero neural corrections")
    return model.to(device), state["tables"], state["step"]


def train(directory):
    """Explicitly requested joint experiment only. Never called from initialization."""
    reference = env.RUNS / "zero"
    if not (reference / "metrics.json").is_file():
        raise SystemExit("Measure the zero-update AP with 'python train.py' first.")
    proof = json.loads((reference / "prediction.json").read_text())
    metrics = json.loads((reference / "metrics.json").read_text())
    if (
        metrics["pilot"]
        or proof["model"]["checkpoint"] != env.digest(INIT)
        or not (metrics["AP"] >= env.MIN_INITIAL_AP)
    ):
        raise ValueError(
            "The current initialization has not passed the 20% AP requirement"
        )
    directory.mkdir(parents=True)
    model, tables, step = load_model(INIT, "cuda")
    points = np.load(POOL, mmap_mode="r")
    bounds = inventory()
    if (
        step
        or not np.array_equal(bounds, tables["bounds"].numpy())
        or len(points) != bounds[-1]
    ):
        raise ValueError("Checkpoint and training pool do not agree")
    env.disk_check(len(points) * 104 * 4 + 1_000_000_000)
    with TemporaryDirectory(dir=directory) as tmp:
        features = build_context(bounds, alphabet_of(model), Path(tmp))
        trainer = Trainer(model, points, features)
        for step in range(1, env.UPDATES[-1] + 1):
            trainer.step(step)
            if step in env.UPDATES:
                save_model(model, tables, directory / f"step-{step}.pt", step)
                log(f"Saved update {step}")
    log(f"peak_vram_mb: {torch.cuda.max_memory_allocated() / 2**20:.1f}")


def select(directory, tile):
    """Compare saved candidates only when a formal normal selection is requested."""
    host = env.FrozenHost()
    paths = {s: directory / f"step-{s}.pt" if s else INIT for s in env.UPDATES}
    losses = {}
    tails = {}
    for step, path in paths.items():
        model, _, _ = load_model(path, "cuda")
        losses[step] = normal_report(
            model, host, 201, losses=True, tail=False, tile=tile
        )
    selected = min(env.UPDATES, key=lambda s: losses[s]["proper"]["weighted"])
    if selected:
        for step in (0, selected):
            model, _, _ = load_model(paths[step], "cuda")
            tails[step] = normal_report(
                model, host, 201, losses=False, tail=True, tile=tile
            )["tail"]
        if tails[selected]["mean"] > tails[0]["mean"]:
            selected = 0
    env.write_json(
        directory / "selection.json",
        dict(selected=selected, losses=losses, tails=tails),
    )
    log(f"val_loss: {losses[selected]['proper']['weighted']:.10f}")
    log(f"selected_step: {selected}")


# Entry points ---------------------------------------------------------------


def initialize():
    if INIT.exists():
        raise FileExistsError(f"Existing initialization at {INIT}")
    bounds = inventory()
    env.disk_check(int(bounds[-1]) * (POINT.itemsize + RAW.itemsize) + 1_000_000_000)
    start = time.monotonic()
    alphabet = fit_alphabet()
    with TemporaryDirectory(dir=env.RUNS) as work:
        points, raw = encode_pool(bounds, alphabet, Path(work))
        log(f"Encoded {len(points)} points in {time.monotonic() - start:.1f}s")
        values = enroll(points, raw, bounds, alphabet)
        del raw
    tables = {k: torch.from_numpy(v).to("cuda") for k, v in values.items()}
    diagnostics = fit_gates(tables, points, bounds, "cuda")
    tables = {k: v.cpu() for k, v in tables.items()}
    model = ATGTransformer(tables)
    save_model(model, tables, INIT, 0)
    diagnostics.update(
        step=0,
        banks=int(model.law.supported.sum()),
        groups=int(model.law.supported.reshape(C, 4).any(1).sum()),
        roots=int((tables["prior"].sum(1) > 0).sum()),
        bins=(tables["nu"] > 0).sum(1).tolist(),
        parent=tables["parent"].tolist(),
        rows=int(bounds[-1]),
        seconds=time.monotonic() - start,
        peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
    )
    env.write_json(env.RUNS / "initialization.json", diagnostics)
    log(f"Saved {INIT}, {diagnostics['seconds']:.1f}s, zero neural updates")


def check_inputs(model, host):
    """Recover sampled measurements from raw scans, then test both deployed domain paths."""
    alphabet = alphabet_of(model)
    crossed = env.held_out_pairs()
    parts, origins = [], []
    for sequence, frame in ((206, 0), (206, 224), (30, 0), (31, 0)):
        x, ids, raw, _ = env.sample_frame(sequence, frame, crossed)
        with np.load(env.DATA / f"{sequence}-{frame:04d}.npz") as source:
            rows = {k: source[k][: len(ids)] for k in source.files if k != "metadata"}
        for k, v in raw.items():
            np.testing.assert_array_equal(v, rows[k])
        center = env.center_features(host, x, ids)
        np.testing.assert_array_equal(center, rows["center"])
        eligible = np.flatnonzero(raw["query"])
        sample = eligible[np.arange(16) * len(eligible) // 16]
        rows = {k: v[sample] for k, v in rows.items()}
        origin = bank_indices(rows, sequence)
        parts.append(
            to_batch(
                *encode(rows, alphabet), context(rows, alphabet), model.law.nu.device
            )
        )
        origins.append(torch.as_tensor(origin, device=model.law.nu.device))
    return tuple(torch.cat(tensors) for tensors in zip(*parts)), torch.cat(origins)


@torch.inference_mode()
def check_initial_score(model, batch):
    deploy = Deployment(model)
    if deploy.tables is None or len(deploy.groups) != C:
        raise ValueError("Expected zero corrections and complete group support")
    actual = deploy.score(batch, detail=True)
    neural = deploy.score(batch, detail=True, neural=True)
    for a, b in zip(actual, neural):
        torch.testing.assert_close(a, b, atol=1e-9, rtol=0)
    if not torch.equal(actual[3].float(), neural[3].float()):
        raise ArithmeticError("Initial exported scores differ")
    chunks = [
        deploy.score(tuple(v[s : s + 7] for v in batch))
        for s in range(0, len(batch[0]), 7)
    ]
    if not torch.equal(actual[3].float(), torch.cat(chunks).float()):
        raise ArithmeticError("Score tiling changed a decision")
    x, r, state, h = batch
    z = model.spatial(h, state)
    for network, sl, cut in (
        (model.a, slice(0, A_END), 19),
        (model.g, slice(A_END, None), 8),
    ):
        original = x[:, sl]
        changed = original.clone()
        future = changed[:, cut:]
        future.copy_(torch.where(future == K, K, (future + 1) % K))
        address = model.channel.weight[sl]
        a = network.hidden(original, z, address)
        b = network.hidden(changed, z, address)
        torch.testing.assert_close(a[:, : cut + 1], b[:, : cut + 1], atol=0, rtol=0)
    # A missing local block carries unit mass in all passes. Remove the inner
    # acquisition records as well to exercise the empty G and empty outer paths.
    empty = x[:3].clone()
    empty[:, CENTER:] = MISSING
    h0 = h[:3].clone()
    h0[:, 8:] = 0
    missing = (empty, r[:3], torch.full_like(state[:3], 2), h0)
    pa, pg, j, *_ = deploy.score(missing, detail=True, neural=True)
    torch.testing.assert_close(pg, torch.zeros_like(pg), atol=1e-10, rtol=0)
    torch.testing.assert_close(pa[:, :, -1], j, atol=1e-10, rtol=0)
    return {
        name: float((a - b).abs().max())
        for name, a, b in zip(
            (
                "log_A",
                "log_G",
                "log_joint",
                "score",
                "winner",
                "reference_A",
                "reference_G",
                "evidence",
            ),
            actual,
            neural,
        )
    }


def verify(model, host):
    batch, origin = check_inputs(model, host)
    errors = check_initial_score(model, batch)
    model.zero_grad(set_to_none=True)
    loss, plain, gap = model(batch, origin)
    check_loss(loss, plain, gap)
    loss.mean().backward()
    gradient_vector(model)
    norms = [float(layer.weight.grad.norm()) for layer in model.corrections()]
    if min(norms) <= 0 or not model.zero_corrections():
        raise ArithmeticError("Missing output-map signal or changed parameters")
    model.zero_grad(set_to_none=True)
    checks = dict(
        rows=len(origin),
        max_error=errors,
        chain_gap=float(gap),
        output_gradient_norms=norms,
    )
    log("Initialization check", checks)
    env.write_json(env.RUNS / "checks.json", checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        nargs="?",
        default="evaluate",
        choices=(
            "initialize",
            "check",
            "evaluate",
            "train",
            "select",
            "transfer",
            "predict",
        ),
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Score one middle file per STU validation sequence",
    )
    parser.add_argument("--checkpoint", type=Path, default=INIT)
    parser.add_argument(
        "--scan", type=Path, help="Native little-endian float32 XYZI file"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Training or evaluation directory, or native score file",
    )
    parser.add_argument("--tile", type=int, help="Point batch for all-group inference")
    args = parser.parse_args()
    if args.pilot:
        if args.action != "evaluate":
            parser.error("--pilot is a small evaluation only")
        if args.checkpoint == INIT and not INIT.exists():
            args.checkpoint = env.RUNS / "pilot/initial.pt"
        args.output = args.output or env.RUNS / "pilot-eval"
    if args.tile is not None and args.tile < 1:
        parser.error("Expected a positive inference tile size")
    if args.action == "predict" and (args.scan is None or args.output is None):
        parser.error("predict needs --scan and --output")
    if args.action != "predict" and args.scan is not None:
        parser.error("--scan applies only to predict")
    if args.action in ("initialize", "check") and args.output is not None:
        parser.error("This action writes its results directly under assets/runs")
    if args.action in ("initialize", "train") and args.checkpoint != INIT:
        parser.error("This action uses the normal initialization under assets/runs")
    env.configure_runtime()
    numba.set_num_threads(min(8, numba.config.NUMBA_NUM_THREADS))
    if args.action == "select":
        select(args.output or env.RUNS / "training", args.tile or 128)
        return
    if args.action == "train":
        train(args.output or env.RUNS / "training")
        return
    if args.action == "initialize":
        initialize()
        return
    if args.action == "evaluate" and args.checkpoint == INIT and not INIT.exists():
        initialize()
    model, _, step = load_model(args.checkpoint, "cuda")
    host = env.FrozenHost()
    if args.action == "check":
        verify(model, host)
        return
    if args.action == "transfer":
        report = normal_report(
            model, host, 34, losses=True, tail=True, tile=args.tile or 128
        )
        env.write_json(
            args.output or env.RUNS / "transfer.json", dict(step=step, **report)
        )
        return
    deploy = Deployment(model)
    tile = args.tile or (1024 if deploy.tables is not None else 128)

    def predict(x):
        return deploy.predict(host, x, tile)

    if args.action == "predict":
        if args.scan.stat().st_size % 16:
            raise ValueError("Expected complete little-endian XYZI records")
        values = predict(np.fromfile(args.scan, "<f4").reshape(-1, 4))
        with args.output.open("xb") as output:
            values.astype("<f4", copy=False).tofile(output)
        return
    directory = args.output or env.RUNS / ("zero" if step == 0 else f"step-{step}")
    env.score_validation(predict, directory, args.checkpoint, pilot=args.pilot)
    metrics = env.evaluate(directory, pilot=args.pilot)
    log(f"updates: {step}")
    for key in ("AP", "AUROC", "FPR95", "scans", "normal", "anomaly"):
        log(f"{key}: {metrics[key]}")
    log(f"peak_vram_mb: {torch.cuda.max_memory_allocated() / 2**20:.1f}")


if __name__ == "__main__":
    main()
