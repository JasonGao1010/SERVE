"""Normal-only, single-scan inputs with registered second-scan geometric targets."""
import math
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
import prepare as p
from train import normal_fit_groups, surface_planes, surface_repeats, unified_crop


CONFIRMATION_TARGETS = (9, 19, 79, 89, 149, 159, 219, 229, 289, 299)


def witness_triples(optimizer, *, fresh_holdout=False):
    """Disjoint triples of fit-role frames, separated by a gap between train and holdout."""
    starts = [i for i in sorted(optimizer) if i % 10 in (0, 3, 6) and i + 1 in optimizer and i + 2 in optimizer]
    if fresh_holdout:
        followup = (230, 236, 240, 246, 250, 256, 260, 266, 270, 276)
        if not set(followup).issubset(starts):
            raise ValueError("Missing preselected follow-up optimizer triples")
        return [(1, i) for i in followup]
    result = []
    for split, available, n in [(0, [i for i in starts if i + 2 <= 208], 20),
                                (1, [i for i in starts if i >= 300], 10)]:
        if len(available) < n:
            raise ValueError("Insufficient disjoint optimizer triples")
        result.extend((split, available[i]) for i in np.linspace(0, len(available) - 1, n).round().astype(int))
    return result


def witness_planes(xyz, tree, rows):
    """Sixteen nearest other full-scan returns, gated by the existing 0.6 m plane test."""
    _, near = tree.query(xyz[rows], k=17, workers=1)
    order = np.argsort(near == rows[:, None], axis=1, kind="stable")[:, :16]
    chosen = np.take_along_axis(near, order, axis=1)
    local = np.zeros((len(rows), 16, 6), np.float32)
    local[:, :, :3] = xyz[chosen] - xyz[rows, None, :]
    local[:, :, 5] = 1
    return surface_planes(local)


def witness_annulus(raw, tree, rows, normals, rotation, *, select_neighbors):
    """3D radial shell [0.7,1.4] m, four horizontal azimuth quadrants in the first sensor frame.

    The observed fraction measures the share of returns >0.15 m from the local
    tangent plane through the center. At least three measured returns are needed
    in a quadrant. Only the first scan supplies selected neighbor inputs.
    """
    xy = raw["xyzi"][:, :3]
    counts = np.zeros((len(rows), 4), np.int32)
    departures = np.zeros_like(counts)
    neighbors = np.full((len(rows), 16), -1, dtype=np.int32) if select_neighbors else None
    for i, ids in enumerate(tree.query_ball_point(xy[rows], 1.4, workers=1, return_sorted=True)):
        ids = np.asarray(ids, dtype=np.int64)
        delta = (xy[ids].astype(np.float64) - xy[rows[i]]) @ rotation
        radius2 = np.einsum("ij,ij->i", delta, delta)
        shell = (radius2 >= .7**2) & (radius2 <= 1.4**2)
        ids, delta, radius2 = ids[shell], delta[shell], radius2[shell]
        quadrants = ((np.arctan2(delta[:, 1], delta[:, 0]) % (2*np.pi)) / (np.pi/2)).astype(int) % 4
        far = np.abs(delta @ normals[i]) > .15
        counts[i] = np.bincount(quadrants, minlength=4)
        departures[i] = np.bincount(quadrants[far], minlength=4)
        if select_neighbors:
            for q in range(4):
                subset = np.flatnonzero(quadrants == q)
                if len(subset) == 0:
                    continue
                ranked = subset[np.argsort(radius2[subset], kind="stable")]
                n = min(len(ranked), 4)
                positions = np.floor((np.arange(n) + .5) * len(ranked) / n).astype(int)
                neighbors[i, 4*q:4*q+n] = ids[ranked[positions]]
    return counts, departures, neighbors


def witness_triplet(raws, first_obs, frame, centers, *, closure_before=False):
    # Roles are source, target, closure. The confirmation source sits between
    # the earlier closure scan and the future read-only probe target.
    frames = (frame, frame+1, frame-1 if closure_before else frame+2)
    chronological = np.argsort(frames)
    full = [first_obs]
    for raw in raws[1:]:
        # No temporal host inference. Empty channels serve only the crop row mapper.
        empty = torch.empty((len(raw["slots"]), 0))
        full.append(p.PointObservations(raw["xyzi"][:, :3], raw["slots"], empty, empty, (), raw["xyzi"][:, 3]))
    xyz = [raw["xyzi"][:, :3] for raw in raws]
    trees = [cKDTree(points) for points in xyz]
    parts = []
    for center in centers:
        crops = [unified_crop(raw, obs, center) for raw, obs in zip(raws, full)]
        blocks, source_rows = [], []
        for i, (obs, _, inside) in enumerate(crops):
            raw = raws[i]
            rows = np.searchsorted(raw["slots"], obs.ids)
            source_rows.append(rows)
            normal, valid = witness_planes(xyz[i], trees[i], rows)
            rot, position = raw["pose"][:3, :3], raw["pose"][:3, 3]
            blocks.append(dict(world=obs.xyz @ rot.T + position, normal_world=normal @ rot.T,
                               surface_valid=valid & inside, frame=np.full(len(rows), frames[i])))
        data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
        matches = surface_repeats(data, np.concatenate([c[1] for c in crops]))
        offsets = np.r_[0, np.cumsum([len(rows) for rows in source_rows])]
        first, mid, last = chronological
        pairs = matches[(matches[:, 0] >= offsets[first]) & (matches[:, 0] < offsets[first+1])]
        if len(pairs):
            tail = matches[(matches[:, 0] >= offsets[mid]) & (matches[:, 0] < offsets[mid+1])]
            position = np.searchsorted(tail[:, 0], pairs[:, 1])
            if not np.array_equal(tail[position, 0], pairs[:, 1]):
                raise ValueError("Incomplete registered triangle")
            slots = [None] * 3
            for i, indices in zip(chronological, (pairs[:, 0], pairs[:, 1], tail[position, 1])):
                slots[i] = source_rows[i][indices-offsets[i]]
            parts.append(np.column_stack(slots))
    if not parts:
        return None
    pairs = np.unique(np.concatenate(parts), axis=0)
    # Keep one unambiguous physical correspondence for each original scan slot.
    good = np.ones(len(pairs), bool)
    for ids in pairs.T:
        _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
        good &= counts[inverse] == 1
    left, right, third = pairs[good].T
    if len(left) == 0:
        return None
    # Row-vector transformation from scan i sensor axes to the first sensor axes.
    # Neither absolute pose nor world-coordinate direction enters the predictive inputs.
    rotations = [np.eye(3)] + [r["pose"][:3, :3].T @ raws[0]["pose"][:3, :3] for r in raws[1:]]
    norms = []
    for i, rows in enumerate((left, right, third)):
        normal, valid = witness_planes(xyz[i], trees[i], rows)
        if not valid.all():
            raise ValueError("Registered center plane changed")
        norms.append(normal @ rotations[i])
    c0, d0, near = witness_annulus(raws[0], trees[0], left, norms[0], rotations[0], select_neighbors=True)
    c1, d1, _ = witness_annulus(raws[1], trees[1], right, norms[1], rotations[1], select_neighbors=False)
    c2, d2, _ = witness_annulus(raws[2], trees[2], third, norms[2], rotations[2], select_neighbors=False)
    normal, repeat_normal, third_normal = norms
    angle = np.degrees(np.arccos(np.abs((normal*repeat_normal).sum(1)).clip(0, 1)))
    valid = near >= 0
    rows = np.unique(np.r_[left, near[valid]])
    n, nvalid = witness_planes(xyz[0], trees[0], rows)
    n = n * nvalid[:, None]
    nx, ny, nz = n.T
    g = np.column_stack((np.linalg.norm(xyz[0][rows], axis=1), raws[0]["xyzi"][rows, 3],
                         nx*nx, ny*ny, nz*nz, nx*ny, nx*nz, ny*nz, nvalid)).astype(np.float32)
    a = first_obs.logits[rows].softmax(1).cpu().numpy()
    ni = np.searchsorted(rows, near.clip(min=rows[0]))
    rel = xyz[0][near.clip(min=0)].astype(np.float64) - xyz[0][left, None]
    neighbors = np.concatenate((a[ni], g[ni], rel.astype(np.float32)), axis=2)
    neighbors[~valid] = 0
    li = np.searchsorted(rows, left)
    keep = (c1 >= 3).any(1)
    result = dict(a=a[li], g=g[li], neighbors=neighbors, valid=valid, y=(c1 > 0) & (4*d1 >= c1),
                  mask=c1 >= 3, first_y=(c0 > 0) & (4*d0 >= c0), first_mask=c0 >= 3,
                  first_counts=c0, second_counts=c1, first_fraction=d0 / c0.clip(min=1),
                  second_fraction=d1 / c1.clip(min=1), first_normal=normal, second_normal=repeat_normal,
                  third_y=(c2 > 0) & (4*d2 >= c2), third_mask=c2 >= 3, third_counts=c2,
                  third_fraction=d2 / c2.clip(min=1), third_normal=third_normal, third_slot=raws[2]["slots"][third],
                  orientation_error=angle, frame=np.full(len(left), frame, dtype=np.int32),
                  slot=raws[0]["slots"][left], second_slot=raws[1]["slots"][right])
    return {k: (v[keep].astype(np.float32) if v.dtype.kind == "f" else v[keep]) for k, v in result.items()}


@torch.inference_mode()
def collect_witness_observations(destination, seed=p.SEED, crops_per_triple=6, *,
                                 fresh_holdout=False, confirmation=False):
    """Collect the original study, follow-up optimizer holdout, or read-only probe confirmation."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    p.configure_runtime()
    p.seed_all(seed)
    fit, probe, _ = p.normal_populations()
    optimizer = dict(normal_fit_groups(fit)[2])
    if confirmation:
        if fresh_holdout:
            raise ValueError("Choose a single holdout cohort")
        # Each full ten-frame block is untouched by the original and follow-up
        # witness studies. Enrollment/scale records are used only as observations.
        records = dict(fit + probe)
        if not set(CONFIRMATION_TARGETS).issubset(dict(probe)):
            raise ValueError("Missing fixed read-only target frames")
        windows = [(1, (t-1, t, t-2)) for t in CONFIRMATION_TARGETS]
    else:
        records = optimizer
        windows = [(s, (t, t+1, t+2)) for s, t in witness_triples(optimizer, fresh_holdout=fresh_holdout)]
    host = p.FrozenHost()
    samples = []
    for split, frames in windows:
        frame = frames[0]
        raws = [p.read_normal_record(records[i]) for i in frames]
        raw = raws[0]
        full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rng = np.random.default_rng([seed, frame, 1741])
        rows = rng.choice(p.normal_queries(frame, raw), size=crops_per_triple, replace=False)
        centers = raw["xyzi"][rows, :3] @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
        record = witness_triplet(raws, full, frame, centers, closure_before=confirmation)
        if record is not None and len(record["y"]):
            record["split"] = np.full(len(record["y"]), split, dtype=np.int8)
            if confirmation:
                record["second_frame"] = np.full_like(record["frame"], frames[1])
                record["third_frame"] = np.full_like(record["frame"], frames[2])
            samples.append(record)
        print(f"frame={frame} split={split} registered_slots={len(record['y']) if record else 0}", flush=True)
    if not samples:
        raise ValueError("No independent targets observed")
    arrays = {k: np.concatenate([record[k] for record in samples]) for k in samples[0]}
    if len(np.unique(np.stack((arrays["frame"], arrays["slot"]), axis=1), axis=0)) != len(arrays["a"]):
        raise ValueError("Duplicate input return")
    destination.parent.mkdir(exist_ok=True, parents=True)
    temp = destination.with_suffix(".partial.npz")
    try:
        np.savez_compressed(temp, **arrays)
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def confirmation_inputs(original, confirmation):
    """Combine only original fit rows with the disjoint, forward probe confirmation."""
    with np.load(original, allow_pickle=False) as old, np.load(confirmation, allow_pickle=False) as held:
        fit = old["split"] == 0
        source, target, closure = (held[key] for key in ("frame", "second_frame", "third_frame"))
        optimizer = dict(normal_fit_groups(p.normal_populations()[0])[2])
        original_windows = witness_triples(optimizer)
        expected_fit = {f for s, f in original_windows if s == 0}
        previous = {f+i for _, f in original_windows+witness_triples(optimizer, fresh_holdout=True)
                    for i in (0, 1, 2)}
        if (set(np.unique(old["frame"][fit])) != expected_fit
                or not (held["split"] == 1).all()
                or set(np.unique(target)) != set(CONFIRMATION_TARGETS)
                or not (np.array_equal(source+1, target) and np.array_equal(source-1, closure))
                or not previous.isdisjoint(frame for t in CONFIRMATION_TARGETS for frame in range(t-9, t+1))):
            raise ValueError("Unexpected confirmation frame roles or overlapping prior exposure")
        data = {key: np.concatenate((old[key][fit], held[key])) for key in old.files}
        data["second_frame"] = np.concatenate((old["frame"][fit]+1, target))
        data["third_frame"] = np.concatenate((old["frame"][fit]+2, closure))
        return data


def _witness_squared_offsets(data):
    # The four consecutive neighbors allocated to each quadrant are ordered by radius.
    # n n^T gives squared unsigned distance to the center plane for each displacement.
    delta = data["neighbors"][..., -3:].astype(np.float64)
    xx, yy, zz, xy, xz, yz = data["g"][:, 2:8].astype(np.float64).T[:, :, None]
    x, y, z = delta.transpose(2, 0, 1)
    squared = xx*x*x + yy*y*y + zz*z*z + 2*(xy*x*y + xz*x*z + yz*y*z)
    return squared.reshape(-1, 4, 4)


def _witness_neighbor_counts(data):
    valid = data["valid"].reshape(-1, 4, 4)
    counts = valid.sum(2)
    departures = ((_witness_squared_offsets(data) > .15**2) & valid).sum(2)
    if np.any((counts > 0) & ~data["g"][:, 8:9].astype(bool)):
        raise ValueError("Invalid center plane in registered observations")
    return counts, departures


def sector_features(data):
    """Source-only sector evidence before fitting any normalization.

    Sorted distances omit invalid returns at the end (zero-filled after sorting).
    The order of positions and neighbor features stays aligned with the original
    radial sample. Missing input sectors and missing target sectors are distinct.
    """
    a, g = data["a"], data["g"]
    edges = data["neighbors"].reshape(len(a), 4, 4, -1)
    valid = data["valid"].reshape(len(a), 4, 4)
    if edges.shape[-1] != a.shape[1]+g.shape[1]+3:
        raise ValueError("Expected appearance, local geometry and relative XYZ per neighbor")
    squared = _witness_squared_offsets(data)
    n = valid.sum(2)
    k = ((squared > .15**2) & valid).sum(2)
    dist = np.sqrt(np.maximum(squared, 0))
    ranked = np.sort(np.where(valid, dist, np.inf), axis=2)
    ranked[~np.isfinite(ranked)] = 0.
    return dict(n=n, k=k, distance=ranked.astype(np.float32), position=edges[..., -3:],
                local=edges[..., a.shape[1]:-3], center_g=g, appearance=edges[..., :a.shape[1]],
                center_a=a, valid=valid, source_sufficient=n >= 3)


def _witness_neighbor_state(counts, departures):
    observed = counts >= 3
    return np.where(observed, 1 + (4*departures >= counts), 0), observed & (departures == 1)


def _witness_event_rates(fit, target, mask, state, nstates):
    """Fit per-quadrant Bernoulli probabilities with a Jeffreys prior within each input state."""
    probs = np.empty((nstates, 4))
    observations = np.empty((nstates, 4), dtype=int)
    for index in range(nstates):
        use = fit[:, None] & mask & (state == index)
        observations[index] = use.sum(0)
        probs[index] = ((target & use).sum(0) + .5) / (observations[index] + 1)
    return probs[state, np.arange(4)], dict(observations=observations.tolist(), probability=probs.tolist())


def _witness_agreement(left, left_mask, right, right_mask):
    both = left_mask & right_mask
    a = left[both]
    b = right[both]
    def rate(numerator, denominator):
        return float(numerator / denominator) if denominator else None

    return dict(observed=int(a.size), left_positive=int(a.sum()), right_positive=int(b.sum()),
                agreement=rate((a == b).sum(), a.size), positive_jaccard=rate((a & b).sum(), (a | b).sum()),
                right_rate_given_left_positive=rate((a & b).sum(), a.sum()),
                right_rate_given_left_negative=rate((~a & b).sum(), (~a).sum()))


def witness_controls(data):
    """Estimate Jeffreys-smoothed Bernoulli rates on fit rows; score identical held-out cells."""
    fit, held = data["split"] == 0, data["split"] == 1
    target, mask = data["y"].astype(bool), data["mask"].astype(bool)
    if not fit.any() or not held.any() or not (fit | held).all():
        raise ValueError("Expected disjoint, nonempty fit and holdout sets")
    predictions, tables = {}, {}
    neighbor_state, _ = _witness_neighbor_state(*_witness_neighbor_counts(data))
    # State 0 is unknown, 1 absent, 2 present. The unconditional model has only state 0.
    for key, state, nstates in (
        ("sector_base_rate", np.zeros_like(neighbor_state), 1), ("available_neighbors", neighbor_state, 3),
        ("full_first_scan", np.where(data["first_mask"], 1 + data["first_y"].astype(int), 0), 3),
    ):
        predictions[key], tables[key] = _witness_event_rates(fit, target, mask, state, nstates)

    n = data["valid"].sum(1)
    sparse_cut = data["valid"].shape[1] // 2

    def summarize(rows):
        y, observed = target[rows], mask[rows]
        count = int(observed.sum())
        angle = data["orientation_error"][rows]
        stats = dict(rows=int(rows.sum()), witnessed_rows=int(observed.any(1).sum()), observed_sectors=count,
                     positive_sectors=int(y[observed].sum()), positive_rate=float(y[observed].mean()) if count else None,
                     observed_by_sector=observed.sum(0).tolist(), positive_by_sector=(y & observed).sum(0).tolist(),
                     returns_without_context=int((n[rows] == 0).sum()),
                     orientation_degrees=dict(mean=float(angle.mean()), median=float(np.median(angle)),
                                              q95=float(np.quantile(angle, .95))) if angle.size else None)
        stats["first_second"] = _witness_agreement(data["first_y"][rows], data["first_mask"][rows], y, observed)
        if "third_y" in data:
            stats["second_third"] = _witness_agreement(y, observed, data["third_y"][rows], data["third_mask"][rows])
        stats["scores"] = {}
        for key, prob in predictions.items():
            # Normalized log loss of the product over observed sectors; missing bits integrate to one.
            p = prob[rows][observed]
            truth = y[observed]
            nll = float(-np.where(truth, np.log(p), np.log1p(-p)).sum())
            squared_error = float(np.square(p - truth).sum())
            stats["scores"][key] = dict(nll=nll / count if count else None, brier=squared_error / count if count else None,
                                        nll_sum=nll, brier_sum=squared_error)
        return stats

    return dict(fit_tables=tables, fit_rows=int(fit.sum()), sparse_neighbor_cutoff=sparse_cut, held=summarize(held),
                held_without_context=summarize(held & (n == 0)),
                held_sparse=summarize(held & (n > 0) & (n <= sparse_cut)),
                held_by_frame={str(f): summarize(held & (data["frame"] == f)) for f in np.unique(data["frame"][held])})


_MODEL_FIELDS = ("a", "g", "neighbors", "valid", "y", "mask", "frame", "slot", "split")


def model_inputs(arrays):
    if isinstance(arrays, (str, Path)):
        with np.load(arrays, allow_pickle=False) as source:
            return model_inputs(source)
    # Center and edge transforms operate in place on owned copies. In-memory raw geometry
    # remains available for independently computing the physical event baseline.
    a, g, edges = (np.array(arrays[k], dtype=np.float32, order="C", copy=True) for k in ("a", "g", "neighbors"))
    valid, mask = (arrays[k].astype(bool, copy=False) for k in ("valid", "mask"))
    y = np.where(mask, arrays["y"], 0).astype(np.float32)
    n = len(a)
    if not (a.ndim == g.ndim == 2 and len(g) == n and edges.ndim == 3 and len(edges) == n
            and edges.shape[1] > 0 and edges.shape[2] >= a.shape[1] + g.shape[1]
            and valid.shape == edges.shape[:2] and y.shape == mask.shape == (n, 4)
            and all(arrays[k].shape == (n,) for k in ("frame", "slot", "split"))):
        raise ValueError("Inconsistent witness feature or target shapes")
    split = arrays["split"]
    if not np.isin(split, (0, 1)).all() or not np.isin(y[mask], (0, 1)).all():
        raise ValueError("Witness splits and observed sector targets must be binary")
    fit = np.flatnonzero((split == 0) & mask.any(1))
    test = np.flatnonzero(split == 1)
    if len(fit) < 2 or not mask[test].any():
        raise ValueError("Both witness splits require measured outcomes")
    if np.intersect1d(arrays["frame"][fit], arrays["frame"][test]).size:
        raise ValueError("Witness fit and evaluation frames must be disjoint")

    # Compute center transforms on fit observations only. Use the corresponding
    # center transforms for the same appearance and geometry coordinates on edges.
    means, scales = [], []
    for x in (a, g):
        sample = x[fit]
        means.append(sample.mean(0, dtype=np.float64))
        scales.append(sample.std(0, dtype=np.float64))
    extra = edges.shape[-1] - a.shape[1] - g.shape[1]
    if extra:
        sums = np.zeros(extra)
        sums2 = np.zeros(extra)
        count = 0
        for rows in np.array_split(fit, max(1, math.ceil(len(fit) / 1024))):
            sample = edges[rows, :, -extra:][valid[rows]].astype(np.float64)
            sums += sample.sum(0)
            sums2 += (sample ** 2).sum(0)
            count += len(sample)
        mean = sums / max(count, 1)
        means.append(mean)
        scales.append(np.sqrt(np.maximum(sums2 / max(count, 1) - mean ** 2, 0.)))
    scales = [np.where(s > 1.e-6, s, 1.) for s in scales]
    for x, mean, scale in zip((a, g, edges), (means[0], means[1], np.concatenate(means)),
                              (scales[0], scales[1], np.concatenate(scales))):
        x -= mean.astype(np.float32)
        x /= scale.astype(np.float32)
    edges[~valid] = 0.
    if not all(np.isfinite(x).all() for x in (a, g, edges)):
        raise ValueError("Nonfinite observed witness features")
    tensors = tuple(torch.from_numpy(x) for x in (a, g, edges, valid, y, mask))
    return tensors, fit, test, arrays["frame"]


def residual_inputs(original_path, new_holdout_path):
    """Reuse all original training rows in archive order; evaluate on disjoint follow-up triples."""
    with np.load(original_path, allow_pickle=False) as original, np.load(new_holdout_path, allow_pickle=False) as fresh:
        if set(original.files) != set(fresh.files) or not set(_MODEL_FIELDS).issubset(original.files):
            raise ValueError("Original and follow-up witness archives must have matching fields")
        split, new_split = original["split"], fresh["split"]
        train = split == 0
        if not train.any() or not (split == 1).any() or not np.isin(split, (0, 1)).all():
            raise ValueError("Original archive must include the initial training and holdout splits")
        if not new_split.size or not (new_split == 1).all():
            raise ValueError("The follow-up archive may contain only fresh holdout rows")
        frames = original["frame"]
        starts = np.concatenate([np.unique(group) for group in (frames[train], frames[~train], fresh["frame"])])
        if np.any(np.diff(np.sort(starts)) < 3):
            raise ValueError("Witness triples must have disjoint input, target and registration frames")
        arrays = {}
        for key in original.files:
            old, new = original[key], fresh[key]
            if (old.shape[:1] != split.shape or new.shape[:1] != new_split.shape
                    or old.shape[1:] != new.shape[1:] or old.dtype != new.dtype):
                raise ValueError(f"Mismatched witness array schema for {key}")
            if key in _MODEL_FIELDS:
                arrays[key] = np.concatenate((old[train], new))

    state, near_boundary = _witness_neighbor_state(*_witness_neighbor_counts(arrays))
    prob, _ = _witness_event_rates(arrays["split"] == 0, arrays["y"], arrays["mask"], state, 3)
    logits = (np.log(prob) - np.log1p(-prob)).astype(np.float32)
    return (*model_inputs(arrays), torch.from_numpy(logits), torch.from_numpy(near_boundary))


def count_probabilities(n, k, y, mask, fit):
    """Fit the fifteen source-count states per sector; unseen cells use fit-only sector prevalence."""
    state = n*(n+1)//2 + k
    cell = 4*state + np.arange(4)
    fit_mask = fit[:, None] & mask
    fit_n = np.bincount(cell[fit_mask], minlength=60).reshape(15, 4)
    fit_positive = np.bincount(cell[fit_mask & y], minlength=60).reshape(15, 4)
    fallback = ((fit_mask & y).sum(0) + .5) / (fit_mask.sum(0) + 1)
    probabilities = np.where(fit_n > 0, (fit_positive + .5)/(fit_n + 1), fallback)
    return probabilities[state, np.arange(4)], fit_n[state, np.arange(4)] == 0, probabilities, fallback


def count_persistence(original, holdout=None):
    """Post-hoc sector calibration using only count and departures in the 16 first-scan inputs."""
    sources = []
    for path in (original,) if holdout is None else (original, holdout):
        with np.load(path, allow_pickle=False) as data:
            split = data["split"]
            if sources:
                if not (split == 1).all():
                    raise ValueError("Follow-up must contain only holdout rows")
                split = np.full_like(split, 2)
            elif set(np.unique(split)) != {0, 1}:
                raise ValueError("Missing original fit or holdout")
            sources.append((*_witness_neighbor_counts(data), data["y"], data["mask"], data["frame"], split))
    n, d, y, mask, frame, split = (np.concatenate(part) for part in zip(*sources))
    starts = np.concatenate([np.unique(frame[split == i]) for i in np.unique(split)])
    if np.any(np.diff(np.sort(starts)) < 3):
        raise ValueError("Overlapping witness input, target or registration frames")
    fit = split == 0
    # The triangular index enumerates all fifteen attainable (n,d) pairs, including (0,0).
    state = n*(n+1)//2 + d
    cell = 4*state + np.arange(4)
    def frequencies(use):
        return np.bincount(cell[use], minlength=60).reshape(15, 4)

    count_prob, unseen, probabilities, fallback = count_probabilities(n, d, y, mask, fit)
    coarse_state, boundary = _witness_neighbor_state(n, d)
    coarse_prob, _ = _witness_event_rates(fit, y, mask, coarse_state, 3)

    def scores(use):
        total = int(use.sum())
        result = dict(sectors=total, positives=int((use & y).sum()), fallback_sectors=int((use & unseen).sum()))
        for name, prob in (("count", count_prob), ("coarse", coarse_prob)):
            pred, truth = prob[use], y[use]
            nll = float(-np.where(truth, np.log(pred), np.log1p(-pred)).sum())
            brier = float(np.square(pred - truth).sum())
            result[name] = dict(nll=nll/total if total else None, brier=brier/total if total else None,
                                nll_sum=nll, brier_sum=brier)
        return result

    groups = {}
    for index, name in enumerate(("fit", "initial_holdout", "fresh_holdout")[:len(sources)+1]):
        rows = split == index
        use = rows[:, None] & mask
        groups[name] = dict(rows=int(rows.sum()), observed=frequencies(use).tolist(),
                            positive=frequencies(use & y).tolist(), all=scores(use), boundary=scores(use & boundary))
        if index:
            per_frame = {}
            for f in np.unique(frame[rows]):
                keep = use & (frame == f)[:, None]
                per_frame[str(f)] = dict(all=scores(keep), boundary=scores(keep & boundary))
            groups[name]["frames"] = per_frame
    return dict(post_hoc=True, input_count_departure_pairs=[[i,j] for i in range(5) for j in range(i+1)],
                columns="first sensor frame azimuth quadrants 0 to 3", fit_probability=probabilities.tolist(),
                unseen_fit_fallback_probability=fallback.tolist(), groups=groups)


def marginal_entropy(prob):
    p = np.clip(prob.astype(np.float64), 1.e-12, 1. - 1.e-12)
    return -(p * np.log(p) + (1. - p) * np.log1p(-p))


def distance_margin_control(data):
    """Fit two continuous corrections within quadrant/count cells on normal training observations."""
    from scipy.optimize import minimize
    from scipy.special import expit, logit

    valid = data["valid"].reshape(-1, 4, 4)
    squared = _witness_squared_offsets(data)
    distance = np.sqrt(squared.clip(min=0))
    n, k = _witness_neighbor_counts(data)
    # The first variable measures near misses just below the decision threshold.
    # The second measures the strength of departures above it (saturated at 0.20 m).
    above = squared > .15**2
    near = ((distance - .10) / .05).clip(0, 1) * ~above
    far = ((distance - .15) / .05).clip(0, 1) * above
    x = np.stack(((near * valid).sum(2), (far * valid).sum(2)), axis=-1) / np.maximum(n[..., None], 1)
    fit = data["split"] == 0
    mask, y = data["mask"].astype(bool), data["y"].astype(bool)
    use = mask & fit[:, None]
    count, _, _, _ = count_probabilities(n, k, y, mask, fit)
    coarse_state, boundary = _witness_neighbor_state(n, k)
    coarse, _ = _witness_event_rates(fit, y, mask, coarse_state, 3)
    cells = (n*(n+1)//2 + k)*4 + np.arange(4)
    sizes = np.bincount(cells[use], minlength=60)
    for j in range(2):
        totals = np.bincount(cells[use], weights=x[..., j][use], minlength=60)
        x[..., j] -= (totals / sizes.clip(min=1))[cells]
    # Unseen cells revert to the count reference.
    x[sizes[cells] == 0] = 0
    x_fit, y_fit, initial = x[use], y[use], logit(count[use])

    def objective(beta):
        logits = initial + x_fit @ beta
        loss = np.logaddexp(0., logits) - y_fit * logits
        return loss.sum() + .5 * (beta @ beta), (expit(logits) - y_fit) @ x_fit + beta

    opt = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B")
    if not opt.success or not np.isfinite(opt.fun):
        raise ValueError(f"Continuous correction fit failed: {opt.message}")
    continuous = expit(logit(count) + x @ opt.x)

    def losses(selected):
        out = {"sectors": int(selected.sum()), "positives": int(y[selected].sum())}
        for name, pred in (("coarse", coarse), ("count", count), ("continuous", continuous)):
            q, observed = pred[selected], y[selected]
            out[name] = dict(log_loss_sum=float(-np.where(observed, np.log(q), np.log1p(-q)).sum()),
                             brier_sum=float(np.square(q - observed).sum()))
        return out

    held = (data["split"] == 1)[:, None] & mask
    frames = data["frame"]
    return dict(coefficients=opt.x.tolist(), fit_sectors=int(use.sum()), overall=losses(held),
                boundary=losses(held & boundary), by_frame={int(f): losses(held & (frames[:, None] == f))
                                                           for f in np.unique(frames[~fit])})


def matched_sector_donors(arrays, test, n, k):
    """Pair held centers from different temporal islands without consulting their outcomes."""
    import heapq

    strata = np.column_stack((n[test], k[test], np.floor(arrays["g"][test, 0] / 10).astype(int)))
    island = arrays["frame"][test] // 70
    _, groups = np.unique(strata, axis=0, return_inverse=True)
    rng = np.random.default_rng(206)
    pool = {}
    for row in rng.permutation(len(test)):
        pool.setdefault(groups[row], {}).setdefault(island[row], []).append(row)
    pairs = []
    for group in sorted(pool):
        rows = pool[group]
        # Pair the two largest remaining islands, retaining both directions. Each
        # real center is used at most once as a donor, even in unbalanced strata.
        heap = [(-len(ids), i) for i, ids in rows.items()]
        heapq.heapify(heap)
        while len(heap) >= 2:
            _, left = heapq.heappop(heap)
            _, right = heapq.heappop(heap)
            a, b = rows[left].pop(), rows[right].pop()
            pairs.extend(((a, b), (b, a)))
            for i in (left, right):
                if rows[i]:
                    heapq.heappush(heap, (-len(rows[i]), i))
    paired = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
    return paired[:, 0], paired[:, 1]


@torch.inference_mode()
def predict_rows(model, data, rows, swap=False):
    batches = {"nll": [], "prob": [], "gate": [], "posterior": [], "routing_tv": []}
    for start in range(0, len(rows), 512):
        ix = rows[start:start + 512]
        nll, prob, gate, posterior, weights = model(*(x[ix] for x in data), swap=swap)
        batches["nll"].append(nll.double().numpy())
        batches["prob"].append(prob.numpy())
        if gate is not None:
            batches["gate"].append(gate.numpy())
            batches["posterior"].append(posterior.numpy())
            pairs = torch.triu_indices(gate.shape[1], gate.shape[1], 1)
            tv = (weights[:, pairs[0]] - weights[:, pairs[1]]).abs().sum(-1).mean(-1) / 2
            batches["routing_tv"].append(tv.numpy())
    return {k: np.concatenate(v) for k, v in batches.items() if v}


def prediction_summary(pred, data, rows, frames, sparse_cut, ambiguous):
    valid, y, mask = (v[rows].numpy() for v in data[3:])
    measured = mask.sum(1)
    k = valid.sum(1)
    prob = pred["prob"].astype(np.float64)
    entropy = marginal_entropy(prob)
    values = np.column_stack((
        np.ones(len(rows)), measured > 0, measured, np.where(measured > 0, pred["nll"], 0.),
        (((prob-y) ** 2) * mask).sum(1), (entropy * mask).sum(1), (prob * mask).sum(1),
        (y * mask).sum(1), entropy.mean(1),
    ))
    def summarize(indices):
        queries, witnessed, sectors, nll, brier, ent, p, outcomes, all_ent = values[indices].sum(0)
        return dict(queries=int(queries), witnessed_queries=int(witnessed), sectors=int(sectors),
                    nll=nll / sectors if sectors else None, brier=brier / sectors if sectors else None,
                    predicted_positive=p / sectors if sectors else None, observed_positive=outcomes / sectors if sectors else None,
                    marginal_entropy_observed=ent / sectors if sectors else None,
                    marginal_entropy_all=all_ent / queries if queries else None)
    groups = {name: summarize(ix) for name, ix in {
        "all": slice(None), "no_neighbors": k == 0, "sparse": (k > 0) & (k <= sparse_cut),
        "ambiguous": ambiguous, "ambiguous_sparse": ambiguous & (k > 0) & (k <= sparse_cut),
    }.items()}
    frame_ids, inv = np.unique(frames[rows], return_inverse=True)
    totals = np.zeros((len(frame_ids), values.shape[1]))
    np.add.at(totals, inv, values)
    report = dict(groups=groups, frame_totals=totals.tolist())
    if "gate" in pred:
        by_gate = pred["gate"][measured > 0]
        report["templates"] = dict(pre_witness_mean_gate=by_gate.mean(0).tolist(),
                                   post_witness_mean_responsibility=pred["posterior"][measured > 0].mean(0).tolist(),
                                   mean_max_gate=float(by_gate.max(1).mean()),
                                   routing_queries=int((k >= 2).sum()),
                                   mean_pairwise_neighbor_weight_tv=float(pred["routing_tv"][k >= 2].mean()) if (k >= 2).any() else None)
    return report


@torch.inference_mode()
def context_availability(model, data, test):
    """Withhold first-scan neighbors at fixed centers, physical targets and model weights."""
    a, g, neighbors, valid, y, mask = [x[test] for x in data]
    if valid.shape[1] != 16:
        raise ValueError("Context intervention expects four radial positions in each of four quadrants")
    slots = torch.arange(16)
    rows = np.arange(len(test))
    measured = mask.numpy()
    outcomes = y.numpy()[measured]
    report = {}
    for name, keep in (("all", slots >= 0), ("ranks_0_2", slots % 2 == 0), ("none", slots < 0)):
        visible = valid & keep
        edges = neighbors.masked_fill(~visible[:, :, None], 0.)
        pred = predict_rows(model, (a, g, edges, visible, y, mask), rows)
        prob = pred["prob"][measured].astype(np.float64)
        bins = np.minimum((5 * prob).astype(int), 4)
        calibration = []
        for i in range(5):
            inside = bins == i
            calibration.append(dict(sectors=int(inside.sum()), predicted=float(prob[inside].mean()) if inside.any() else None,
                                    observed=float(outcomes[inside].mean(dtype=np.float64)) if inside.any() else None))
        report[name] = dict(queries=len(rows), sectors=len(outcomes), mean_neighbors=float(visible.sum(1).double().mean()),
                            nll=float(pred["nll"][measured.any(1)].sum() / len(outcomes)),
                            brier=float(((prob - outcomes) ** 2).mean()), marginal_entropy=float(marginal_entropy(prob).mean()),
                            predicted_positive=float(prob.mean()), observed_positive=float(outcomes.mean(dtype=np.float64)),
                            calibration=calibration)
    return report
