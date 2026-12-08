"""Matched semantic explanations on ordinary and high-scoring annotated normal LiDAR returns."""

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import expit, logit
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tail
import train
from verifier_mechanisms import matched_rows


def features(data, profiles, rows, key_rows=None, context_rows=None):
    ids = data["ids"][rows if key_rows is None else key_rows]
    ref = profiles[ids]
    ctx = data["context"][rows if context_rows is None else context_rows].reshape(len(rows), 2, -1)
    center = data["host_prob"][rows]

    def agreement(distribution):
        return logit(np.einsum("nkc,nc->nk", ref, distribution).clip(1.0e-6, 1 - 1.0e-6))

    a = agreement(center)
    # Each context entry sums the mean probabilities of surrounding occupied
    # cells, divided by their count. Its last coordinate is that count over six.
    contexts = [p[:, -1:] * (agreement(p[:, :-1]) - a) for p in ctx.transpose(1, 0, 2)]
    d = data["distance"][rows]
    g = np.broadcast_to(data["G"][rows, None], d.shape)
    physical = data["physical_prior"][rows]
    return np.stack((d, g, physical, a, *contexts), axis=-1).astype(np.float64)


def class_target(profiles, ids, labels):
    return profiles[ids, labels[:, None]]


def matched_training(data):
    frame, label = data["frame"], data["label"]
    ordinary = data["ordinary"] & (data["split"] == 1) & (label >= 0)
    extra = (
        (data["active"] | data["high"] | data["boundary"])
        & (data["split"] == 1)
        & (label >= 0)
        & ~data["ordinary"]
    )
    panel, counts = [], []
    for f in np.unique(frame[ordinary]):
        rng = np.random.default_rng([206, int(f), 611])
        o, h = np.flatnonzero((frame == f) & ordinary), np.flatnonzero((frame == f) & extra)
        size = min(len(h), len(o) // 2)
        panel.extend((rng.choice(h, size, replace=False), rng.choice(o, len(o) - size, replace=False)))
        counts.append([int(f), len(o), size])
    return np.flatnonzero(ordinary), np.concatenate(panel), counts


def observations(q, target):
    q = q.clip(1.0e-12, 1 - 1.0e-12)
    agreement = -(target * np.log(q) + (1 - target) * np.log1p(-q)).mean(1)
    error = q - target
    centered = ((error - error.mean(1, keepdims=True)) ** 2).mean(1)
    category = -np.log((q * target).sum(1) / q.sum(1))
    return np.column_stack((agreement, centered, category))


def summarize(values, weights, blocks, mask, n_blocks=5):
    x, w, b = values[mask], weights[mask], blocks[mask]
    if not len(x):
        return dict(rows=0)
    mass = np.bincount(b, weights=w, minlength=n_blocks)
    sums = np.stack([np.bincount(b, weights=w * v, minlength=n_blocks) for v in x.T], axis=1)
    return dict(
        rows=len(x),
        block_rows=np.bincount(b, minlength=n_blocks).tolist(),
        mean=(sums.sum(0) / mass.sum()).tolist(),
        block_mass=mass.tolist(),
        block_sums=sums.tolist(),
    )


def contrast(left, right):
    if not left["rows"] or not right["rows"]:
        return None
    w = np.array(left["block_mass"])
    if not np.array_equal(w, right["block_mass"]):
        raise ValueError("Paired inference requires identical held rows and weights")
    diff = np.array(left["block_sums"]) - right["block_sums"]
    draws = np.array(list(itertools.product(range(len(w)), repeat=len(w))))
    total = w[draws].sum(1)
    samples = diff[draws].sum(1)[total > 0] / total[total > 0, None]
    return dict(
        change=(diff.sum(0) / w.sum()).tolist(),
        interval=np.quantile(samples, [0.025, 0.975], axis=0).tolist(),
    )


def search_four(host, context, measured, ids, bank, classes, eligible, recorded_prior):
    """Select four candidates using source-only evidence, with stable bank-order ties."""
    ctx = context.reshape(len(host), 2, -1)
    occupied = ctx[:, :, -1:]
    semantic = (host + (occupied * ctx[:, :, :-1]).sum(1)) / (1 + occupied.sum(1))
    original, searched, one_slot = [], [], []
    profiles, scale = bank
    for block in np.array_split(np.arange(len(host)), max(1, int(np.ceil(len(host) / 256)))):
        native = ids[block]
        discrepancy = ((measured[block, None] - profiles) / scale) ** 2
        physical = -0.5 * discrepancy.mean(2)
        expected = np.exp(np.take_along_axis(physical, native, axis=1))
        if not np.allclose(expected, recorded_prior[block], atol=2.0e-6, rtol=2.0e-6):
            raise ValueError("All-bank physical kernel does not match the source verifier")
        mass = np.log(semantic[block] @ classes.T) + physical
        order = eligible[np.argsort(-mass[:, eligible], axis=1, kind="stable")[:, :4]]
        novel = ~(order[:, :, None] == native[:, None, :3]).any(2)
        best = order[np.arange(len(block)), novel.argmax(1)]
        hybrid = np.column_stack((native[:, :3], best))
        for output, chosen in ((original, native), (searched, order), (one_slot, hybrid)):
            value = np.take_along_axis(mass, chosen, axis=1)
            weights = np.exp(value - value.max(1, keepdims=True))
            output.append((chosen, weights / weights.sum(1, keepdims=True)))
    return {
        key: tuple(map(np.concatenate, zip(*parts)))
        for key, parts in (("original", original), ("search", searched), ("one_slot", one_slot))
    }


def shortlist_study(d, profiles, class_counts, metadata, prob):
    if train.p.digest(tail.ANCHOR) != metadata["checkpoint"]:
        raise ValueError("Frozen physical enrollment changed")
    checkpoint = torch.load(tail.ANCHOR, map_location="cpu", weights_only=True)["model"]
    key = "shortlist.verifier.compatibility."
    bank = [checkpoint[key + k].numpy().astype(np.float64) for k in ("profiles", "scale")]
    enrolled = json.loads((tail.ANCHOR.parent / "fit.json").read_text())["enrollment"]["template_counts"]
    eligible = np.flatnonzero(np.asarray(enrolled) > 0)
    rows = np.flatnonzero(d["split"] == 2)
    blocks = (d["frame"][rows] - d["frame"][rows].min()) // 20
    panels = search_four(
        d["host_prob"][rows],
        d["context"][rows],
        d["measured"][rows],
        d["ids"][rows],
        bank,
        profiles,
        eligible,
        d["physical_prior"][rows],
    )
    stats = dict(
        semantic_ids=len(profiles),
        searchable_ids=len(eligible),
        metrics={},
        paired={},
        enrollment_by_class=class_counts.tolist(),
        class_attribution={},
    )
    for r in ("ordinary", "wrong", "high", "active", "peer"):
        y = (d["peer_label"] if r == "peer" else d["label"])[rows]
        selected = (y >= 0) & (d["peer_valid"] if r == "peer" else d[r])[rows]
        weights = d["ordinary_weight"][rows] if r == "ordinary" else 1 / prob[rows]

        def summary(x):
            return summarize(x, weights, blocks, selected)

        y = y.clip(min=0)
        host = d["host_prob"][rows, y].clip(min=1.0e-12)
        res = dict(
            host=summary(-np.log(host[:, None])),
            oracle_all=summary(-np.log(profiles.max(0)[y, None])),
            oracle_searchable=summary(-np.log(profiles[eligible].max(0)[y, None])),
        )
        for name, (ids, w) in panels.items():
            target = class_target(profiles, ids, y)
            res[name] = summary(np.column_stack((-np.log((w * target).sum(1)), -np.log(target.max(1)))))
        stats["metrics"][r] = res
        stats["paired"][r] = {name: contrast(res[name], res["original"]) for name in ("search", "one_slot")}
        if r in ("high", "wrong"):
            frequency = np.bincount(y[selected], weights=weights[selected], minlength=len(class_counts))
            best = profiles.max(0)
            losses = -frequency * np.log(best)
            stats["class_attribution"][r] = dict(
                raw_count=np.bincount(y[selected], minlength=len(class_counts)).tolist(),
                weighted_fraction=(frequency / frequency.sum()).tolist(),
                best_probability=best.tolist(),
                fraction_of_oracle_loss=(losses / losses.sum()).tolist(),
            )
    return stats


def run(path, out):
    if out.exists():
        raise FileExistsError(out)
    started = time.monotonic()
    with np.load(path) as archive:
        fields = (
            "split",
            "ordinary",
            "frame",
            "slot",
            "label",
            "semantic",
            "host_prob",
            "ids",
            "distance",
            "G",
            "physical_prior",
            "measured",
            "context",
            "range",
            "ordinary_weight",
            "peer_valid",
            "peer_label",
            *tail.STRATA,
        )
        d = {k: archive[k] for k in fields}
        class_counts = archive["enroll_global_class_counts"]
        profiles = train.enrolled_class_profiles(
            torch.from_numpy(archive["enroll_class_counts"]),
            torch.from_numpy(class_counts),
        ).numpy()
    meta = json.loads(path.with_suffix(".json").read_text())
    prob = tail.inclusion_probability(d, meta["frames"])
    frame, labels, ids = d["frame"], d["label"], d["ids"]
    order, mixed, counts = matched_training(d)
    held = np.flatnonzero((d["split"] == 2) & (labels >= 0))
    if set(frame[order]) & set(frame[held]) or len(np.unique(mixed)) != len(order):
        raise ValueError("Check fit exposure and temporal roles")
    blocks = (frame[held] - frame[held].min()) // 20
    if not np.array_equal(np.unique(blocks), np.arange(5)):
        raise ValueError("Expected five ordered temporal blocks of two probe frames")
    raw = features(d, profiles, np.arange(len(labels)))
    xmean, xscale = raw[order].mean((0, 1)), raw[order].std((0, 1)).clip(min=1.0e-5)

    def design(x, width):
        z = (x[:, :, :width] - xmean[:width]) / xscale[:width]
        return np.concatenate((np.ones((*x.shape[:2], 1)), z), 2)

    target = class_target(profiles, ids[held], labels[held])
    peer = d["peer_valid"][held] & (d["peer_label"][held] >= 0)
    pt = class_target(profiles, ids[held], d["peer_label"][held].clip(min=0))
    regions = {name: d[name][held] for name in ("ordinary", *tail.STRATA)}
    regions.update(peer=peer, mixed_references=np.ptp(profiles[ids[held]].argmax(2), axis=1) > 0)
    fit_target_mean = class_target(profiles, ids[order], labels[order]).mean()
    stat = dict(
        columns=["absolute_BCE", "centered_MSE", "category_NLL"],
        fit=len(order),
        held=len(held),
        fit_target_mean=float(fit_target_mean),
        frame_counts=counts,
        models={},
        paired={},
        donors={},
        host_category_nll={},
        best_four_category_nll={},
    )
    for region, mask in regions.items():
        gt = d["peer_label"][held] if region == "peer" else labels[held]
        probability = d["host_prob"][held, gt.clip(min=0)].astype(np.float64)
        weights = d["ordinary_weight"][held] if region == "ordinary" else 1 / prob[held]
        nll = -np.log(probability.clip(min=1.0e-12))
        stat["host_category_nll"][region] = summarize(nll[:, None], weights, blocks, mask)
        # No mixture of these four fixed distributions can give the observed
        # class more support than the best component, even with oracle ordering.
        oracle = -np.log((pt if region == "peer" else target).max(1))
        stat["best_four_category_nll"][region] = summarize(oracle[:, None], weights, blocks, mask)
    for mode in ("blanket", "geometry", "appearance", "context", "context_tail"):
        rows = mixed if mode == "context_tail" else order
        width = dict(blanket=0, geometry=3, appearance=4, context=6, context_tail=6)[mode]
        x = design(raw[held], width)
        if width:
            beta = train.fit_tail_semantic_control(
                design(raw[rows], width), class_target(profiles, ids[rows], labels[rows])
            )
            pred = expit(x @ beta)
        else:
            beta = np.array([logit(fit_target_mean)])
            pred = np.full(target.shape, fit_target_mean)
        scored = observations(pred, target)
        result = dict(beta=beta.tolist())
        for r, mask in regions.items():
            weights = d["ordinary_weight"][held] if r == "ordinary" else 1 / prob[held]
            outcome = observations(pred, pt) if r == "peer" else scored
            result[r] = summarize(outcome, weights, blocks, mask)
        stat["models"][mode] = result
    for lhs, rhs in (
        ("geometry", "blanket"),
        ("appearance", "geometry"),
        ("context", "appearance"),
        ("context_tail", "context"),
        ("context_tail", "blanket"),
    ):
        stat["paired"][lhs + "_minus_" + rhs] = {
            r: contrast(stat["models"][lhs][r], stat["models"][rhs][r]) for r in regions
        }
    stat["oracle_minus_host"] = {
        r: contrast(stat["best_four_category_nll"][r], stat["host_category_nll"][r]) for r in regions
    }
    # Reuse the original ordered-distance caliper. Donors come from the
    # probability sample in another time block without using ground-truth labels.
    checkpoint = torch.load(train.APPEARANCE_SOURCE, map_location="cpu", weights_only=True)
    scale = checkpoint["model"]["shortlist.verifier.scale"][-4:].numpy()
    # Include unmapped donors as eligible observational controls; only recipients need labels.
    held_all = np.flatnonzero(d["split"] == 2)
    donor_inputs = np.column_stack((d["range"][held_all], d["distance"][held_all]))
    group = (frame[held_all] - frame[held_all].min()) // 20
    beta = np.array(stat["models"]["context_tail"]["beta"])
    for change in ("key", "context"):
        left, right, dist = matched_rows(
            donor_inputs,
            ids[held_all],
            d["semantic"][held_all],
            70 * group,
            d["ordinary"][held_all],
            scale,
            preserve_first=change == "context",
        )
        left, right = held_all[left], held_all[right]
        use = labels[left] >= 0
        left, right, dist = left[use], right[use], dist[use]
        if not len(left):
            stat["donors"][change] = dict(rows=0)
            continue
        b = (frame[left] - frame[held].min()) // 20
        fixed = class_target(profiles, ids[left], labels[left])
        before = observations(expit(design(raw[left], 6) @ beta), fixed)
        swap = features(
            d,
            profiles,
            left,
            key_rows=right if change == "key" else None,
            context_rows=right if change == "context" else None,
        )
        new_q = expit(design(swap, 6) @ beta)
        choices = {"original": (before, observations(new_q, fixed))}
        if change == "key":
            new_t = class_target(profiles, ids[right], labels[left])
            choices["donor_target"] = (
                observations(expit(design(raw[left], 6) @ beta), new_t),
                observations(new_q, new_t),
            )
        row = dict(rows=len(left), max_scaled_distance=float(dist.max()), comparisons={})
        for r, select in (("all", np.ones(len(left), bool)), ("active", d["active"][left])):
            for name, (old, new) in choices.items():
                prev = summarize(old, np.ones(len(left)), b, select)
                replaced = summarize(new, np.ones(len(left)), b, select)
                row["comparisons"][r + "_" + name] = dict(
                    original=prev, swapped=replaced, paired=contrast(replaced, prev)
                )
        stat["donors"][change] = row
    stat["shortlist"] = shortlist_study(d, profiles, class_counts, meta, prob)
    stat["seconds"] = time.monotonic() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(stat, indent=2, allow_nan=False)
    with out.open("x") as stream:
        stream.write(serialized + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run(args.cohort, args.output)
