"""Single-scan semantic OOD segmentation by normal appearance and geometry variation."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

import prepare as p
import revisits

KIND = "normal-variation"
RUNS = p.ROOT / "assets/runs"
DEFAULT_CHECKPOINT = RUNS / "variation/initial.pt"
BLOCK = 4096


def observations(obs, raw=None):
    """Keep native channels. Measure two rings in the scanner's radial/tangent/up axes.

    The first 8 other returns and the next 24 span two local sampling scales.
    Geometry sees only metric XYZ. Context measures surrounding class support
    and compares the center with those neighbors, never the anomaly scores.
    Raw truth, if provided, is used only for separate edge targets.
    """
    device = obs.features.device
    xyz = torch.as_tensor(obs.xyz, device=device, dtype=torch.float32)
    n = len(xyz)
    if n == 0 or not torch.isfinite(xyz).all() or not (xyz.norm(dim=1) > 0).all():
        raise ValueError("Expected nonzero finite measured returns")
    k = min(32, n - 1)
    if k:
        ids = cKDTree(obs.xyz).query(obs.xyz, k=k + 1, workers=p.THREADS)[1]
        # Remove self by identity even for multiple returns at the same XYZ.
        mask = ids == np.arange(n)[:, None]
        missing = ~mask.any(1)
        mask[missing, -1] = True
        idx = torch.as_tensor(ids[~mask].reshape(n, k), device=device)
    else:
        idx = torch.zeros((1, 1), device=device, dtype=torch.long)
    prob = obs.logits.softmax(1)
    if raw is not None:
        labels = torch.as_tensor(raw["allowed"], device=device)
        inst = torch.as_tensor(raw["instance"].astype(np.int64), device=device)
        classes = labels.long().argmax(1).masked_fill(~labels.any(1), -1)
    descriptors, targets = [], []
    for start in range(0, n, BLOCK):
        sl = slice(start, start + BLOCK)
        center = xyz[sl]
        radius = center.norm(dim=1)
        theta = torch.atan2(center[:, 1], center[:, 0])
        cos, sin = theta.cos()[:, None], theta.sin()[:, None]
        geometry, context, quality, edges = [], [], [], []
        for neighbors in (idx[sl, :8], idx[sl, 8:] if k > 8 else idx[sl]):
            x, y, z = (xyz[neighbors] - center[:, None]).unbind(2)
            offsets = torch.stack((cos * x + sin * y, cos * y - sin * x, z), 2)
            rms = offsets.square().sum(2).mean(1).sqrt()
            # Retain physical size separately from dimensionless patch shape.
            delta = offsets / rms.clamp_min(torch.finfo(x.dtype).eps)[:, None, None]
            moment = (delta.transpose(1, 2) @ delta) / neighbors.shape[1]
            geometry.extend(
                (
                    delta.mean(1),
                    moment[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]],
                    rms.log1p()[:, None],
                )
            )
            mean = prob[neighbors].mean(1)
            agreement = (mean * prob[sl]).sum(1)
            context.extend((mean, agreement[:, None], mean.norm(dim=1, keepdim=True)))
            quality.append(rms.log1p())
            if raw is not None:
                ci, cj = classes[sl, None], classes[neighbors]
                ii, ij = inst[sl, None], inst[neighbors]
                # Annotated things require a real instance for a positive edge.
                known = (ci >= 0) & (cj >= 0)
                things = ci < 8
                known &= (ci != cj) | ~things | ((ii > 0) & (ij > 0))
                same = (ci == cj) & (~things | (ii == ij))
                edges.append(torch.stack(((known & same).sum(1), known.sum(1)), 1))
        q = torch.stack((radius.log(), center[:, 2] / radius, *quality), 1)
        descriptors.append(
            torch.cat((obs.features[sl], obs.logits[sl], *geometry, *context, q), 1)
        )
        if raw is not None:
            targets.append(torch.stack(edges, 1))
    return torch.cat(descriptors), torch.cat(targets) if targets else None


def parts(x, features, classes):
    return x.split((features + classes, 20, 2 * (classes + 2), 4), dim=-1)


def edge_design(x, features, classes):
    """Per-ring coherence features shared by the supervised and deployed readout."""
    _, g, c, q = parts(x, features, classes)
    return torch.cat(
        (
            torch.ones_like(q[..., :1]),
            q,
            c[..., classes : classes + 2],
            c[..., -2:],
            g[..., 9:10],
            g[..., -1:],
        ),
        -1,
    )


def projection(left, center, right):
    """Closest location on a segment. A singleton reference uses its first endpoint."""
    d = right - left
    w = ((center - left) * d).sum(-1) / d.square().sum(-1).clamp_min(
        torch.finfo(d.dtype).tiny
    )
    return w.clamp(0, 1)


def check_triplet(triple, unit, features, classes):
    """An intermediate scan tests prediction, never template selection or fitting.

    Test transfer of a position estimated in one view to the other, separately
    from a fit using the target itself. Reversing G preserves both marginal
    segments exactly. A matched donor replaces the complete final endpoint.
    """
    idx, raw, z = zip(*triple)
    i, j, k, donor, valid = revisits.match(*raw)
    if not valid.any():
        return dict(frames=idx, registered=len(j), tested=0)
    rows = [t[v[valid]].double() / unit for t, v in zip((*z, z[2]), (i, j, k, donor))]
    a, g, _, _ = parts(torch.stack(rows), features, classes)

    def error(x):
        return x.square().mean(-1)

    def transfer(source, target):
        left, m, r, d = target
        w = projection(*source[:3])[:, None]
        gold = projection(left, m, r)[:, None]
        return torch.stack(
            [
                error(m - left),
                error(m - r),
                error(m - (left + r) / 2),
                error(m - left.lerp(r, w)),
                error(m - left.lerp(r, 1 - w)),
                error(m - left.lerp(r, gold)),
                error(m - left.lerp(d, projection(left, m, d)[:, None])),
            ],
            1,
        )

    def joint(a, g):
        x = torch.cat((a / math.sqrt(a.shape[-1]), g / math.sqrt(g.shape[-1])), 2)
        left, m, r = x[:3]
        return (m - left.lerp(r, projection(left, m, r)[:, None])).square().sum(1)

    true = joint(a, g)
    swapped = joint(a, g[[2, 1, 0, 3]])
    return dict(
        frames=idx,
        registered=len(j),
        tested=int(valid.sum()),
        appearance_to_geometry=transfer(a, g).mean(0).tolist(),
        geometry_to_appearance=transfer(g, a).mean(0).tolist(),
        shared=true.mean().item(),
        swapped=swapped.mean().item(),
        by_raw_label=np.bincount(raw[1]["raw_label"][j[valid]].astype(int)).tolist(),
    )


def frame(host, raw):
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not np.array_equal(obs.ids, raw["slots"]):
        raise ValueError("Host mapping changed")
    return obs, observations(obs, raw)


def centered(gram):
    count = gram[0, 0]
    mu = gram[0, 1:] / count
    var = gram[1:, 1:].diag() / count - mu.square()
    return mu, var.clamp_min(0).sqrt().masked_fill(var <= 0, 1)


def representative_rows(labels, limit):
    """Deterministic stratified candidate set, including unmapped normals (-1)."""
    reps = []
    for label in np.unique(labels):
        rows = np.flatnonzero(labels == label)
        n = min(len(rows), limit)
        reps.append(rows[(np.arange(n) * 2 + 1) * len(rows) // (2 * n)])
    return np.concatenate(reps)


@torch.no_grad()
def collect(host, population, *, external=False):
    """All fit returns contribute to moments, spatial supervision and class coverage.

    Candidate storage is bounded per scan and stratum. Sources contain sequence,
    frame, original return slot and instance. Probes supply no coefficients.
    """
    if external:
        import cudal

        groups = (((seq, idx),) for seq, idx in population)
    else:
        groups = revisits.triples(population)
    gram = edge_gram = 0
    count = 0
    candidates = []
    repeats = []
    histogram = 0
    for number, group in enumerate(groups, 1):
        triple = []
        for key, record in group:
            if external:
                seq, idx = key, record
                raw = cudal.read(seq, idx)
            else:
                seq, idx = 206, key
                raw = revisits.read(record)
            obs, (z, edges) = frame(host, raw)
            nf, nc = obs.features.shape[1], obs.logits.shape[1]
            rows = np.flatnonzero(raw["normal"])
            labels = np.where(raw["allowed"].any(1), raw["allowed"].argmax(1), -1)
            histogram = histogram + np.bincount(labels[rows] + 1, minlength=nc + 1)
            count += len(rows)
            triple.append((idx, raw, z))
            x = z[rows].double()
            design = torch.cat((torch.ones_like(x[:, :1]), x), 1)
            gram = gram + design.T @ design
            e = edge_design(x, nf, nc)
            targets = edges[rows].double()
            edge_gram = edge_gram + torch.stack(
                [
                    e.T @ torch.cat((e * t[:, 1:], t[:, :1]), 1)
                    for t in targets.unbind(1)
                ]
            )
            subset = rows[representative_rows(labels[rows], 16)]

            def source(raw, idx, ids):
                return torch.from_numpy(
                    np.column_stack(
                        (
                            np.full(len(ids), seq),
                            np.full(len(ids), idx),
                            raw["slots"][ids],
                            raw["instance"][ids],
                        )
                    ).astype(np.int64)
                )

            def enroll(ids, end, src):
                values = z[ids].cpu()
                sources = source(raw, idx, ids)
                candidates.append(
                    (
                        torch.stack((values, end), 1),
                        torch.stack((sources, src), 1),
                        torch.from_numpy(labels[ids]),
                    )
                )

            enroll(subset, z[subset].cpu(), source(raw, idx, subset))
        if not external:
            (fi, first, left), (_, middle, mid), (_, last, right) = triple
            i, j, k, _, _ = revisits.match(first, middle, last)
            if len(k):
                chosen = representative_rows(labels[k], 32)
                enroll(k[chosen], left[i[chosen]].cpu(), source(first, fi, i[chosen]))
                # A real withheld middle return is the training target, not an interpolated point.
                repeats.append(
                    torch.stack(
                        (left[i[chosen]], mid[j[chosen]], right[k[chosen]]), 1
                    ).cpu()
                )
        if number % 10 == 0:
            print("Normal groups", number, "eligible", count, flush=True)
    if not external and len(population) != number * 3:
        raise ValueError("An incomplete fit triple would discard normal returns")
    bank, sources, types = (torch.cat(t) for t in zip(*candidates))
    return dict(
        features=nf,
        classes=nc,
        gram=gram.cpu(),
        edges=edge_gram.cpu(),
        counts=torch.from_numpy(histogram),
        bank=bank,
        sources=sources,
        labels=types,
        repeats=torch.cat(repeats) if repeats else None,
        host=p.HOST_SHA,
    )


@torch.no_grad()
def study(host, destination):
    start = time.perf_counter()
    fit, probe, _ = p.normal_populations()
    stat = collect(host, fit)
    if stat["counts"].sum() != 38_189_873:
        raise ValueError("STU fit population changed")
    torch.save(stat, destination / "normal.pt")
    _, unit = centered(stat["gram"])
    rows = []
    for records in revisits.triples(probe):
        triple = []
        for idx, rec in records:
            raw = revisits.read(rec)
            _, (x, _) = frame(host, raw)
            triple.append((idx, raw, x))
        rows.append(
            check_triplet(triple, unit.cuda(), stat["features"], stat["classes"])
        )
    result = dict(
        steps=0,
        counts=stat["counts"].tolist(),
        fit_triples=len(stat["repeats"]),
        candidate_pairs=len(stat["bank"]),
        probe=rows,
        columns=[
            "first",
            "last",
            "midpoint",
            "transfer",
            "reversed_transfer",
            "target_projection",
            "donor_projection",
        ],
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    p.write_json(destination / "study.json", result)
    print("Study", result["seconds"], "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evidence = commands.add_parser("study")
    evidence.add_argument("destination", type=Path)
    args = parser.parse_args()
    p.configure_runtime()
    p.disk_check(500_000_000, args.destination)
    args.destination.mkdir(parents=True, exist_ok=False)
    study(p.FrozenHost(), args.destination)
