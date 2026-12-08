"""Use the deployed nonlinear verifier readout to separate two changes of its two pooled inputs."""

import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import tail
import train


def model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    net = train.FunctionPreservingATG(saved["native_width"], saved["classes"], width=saved["width"])
    train.restore_unified(net, saved["model"])
    return net.eval(), saved


def term(net, query, pooled):
    raw = net.shortlist.verifier.readout(torch.cat((query, pooled), 1)).flatten()
    return calibrate(net, raw)


def calibrate(net, raw):
    terms = []
    net.shortlist.integrate(raw, raw.new_zeros((len(raw), 4)), net.extension_readout, term_blocks=terms)
    return terms[0][:, 2]


def states(net, x, ids, q, keys, inputs, record):
    s, w, average = net.shortlist.verifier.pair_state(x, ids, q, keys, **inputs, record=record)
    return s, w, torch.cat(((w * s).sum(1, keepdim=True), average), 1)


MODES = (
    "anchor",
    "common",
    "contrast",
    "common_contrast",
    "routing",
    "common_routing",
    "contrast_routing",
    "full",
    "alpha_only_anchor_responses",
    "mass_only_anchor_responses",
    "alpha_only_trained_responses",
    "mass_only_trained_responses",
)


def cross_states(net, ids, label, q, s0, s1, w0, w1, mass0, mass1, t0, t1):
    """Freeze both actual routing measures before changing any of the four raw responses."""

    def pool(s, alpha, mass):
        return torch.cat(
            (
                (alpha * s).sum(1, keepdim=True),
                ((mass / mass.mean(1, keepdim=True)) * s).mean(1, keepdim=True),
            ),
            1,
        )

    mu = (s1 - s0).mean(1, keepdim=True)
    delta = (s1 - s0) - mu
    response = (s0, s0 + mu, s0 + delta, s1)
    if not torch.equal(pool(s0, w0, mass0), t0) or not torch.equal(pool(s1, w1, mass1), t1):
        raise ValueError("Actual learned pooling endpoints differ")
    errors = dict(
        centered=float(delta.mean(1).abs().max()), reconstructed=float((response[1] + delta - s1).abs().max())
    )
    errors["common_pool"] = max(
        float((pool(response[1], w, m) - pool(s0, w, m) - mu).abs().max())
        for w, m in ((w0, mass0), (w1, mass1))
    )
    if max(errors.values()) > 4.0e-5:
        raise ValueError(f"Response or normalized-pool invariants differ: {errors}")
    relation = net.shortlist.verifier.relation
    labels = label.long().clamp_min(0)
    distribution = relation.classes[ids]
    target = distribution.gather(2, labels[:, None, None].expand(-1, 4, 1)).squeeze(2)
    outputs = []
    for mode in range(len(MODES)):
        if mode < 8:
            s, w, m = response[mode % 4], (w1 if mode >= 4 else w0), (mass1 if mode >= 4 else mass0)
        else:
            s = s0 if mode < 10 else s1
            w, m = (w1, mass0) if mode % 2 == 0 else (w0, mass1)
        f = term(net, q, pool(s, w, m))
        logits = relation.logits(s)
        residual = logits.sigmoid() - target
        within = (residual - residual.mean(1, keepdim=True)).square().mean(1)
        nll = -(w * target).sum(1).log()
        # KL between relative agreements uses logits before the sigmoid.
        # A shared shift cancels exactly in real arithmetic in this score.
        expected = target.double() / target.double().sum(1, keepdim=True)
        logp = logits.double().log_softmax(1)
        relative_kl = (expected * (expected.log() - logp)).sum(1)
        outputs.append(torch.stack((f, within, nll, relative_kl.to(f)), 1))
    common_kl_error = (outputs[0][:, 3] - outputs[1][:, 3]).abs().max().item()
    if common_kl_error > 2.0e-5:
        raise ValueError("Common surprise shift changed the relative comparison")
    errors["common_relative_kl"] = common_kl_error
    return torch.stack(outputs, 1).numpy(), errors


def availability(cohort, relation):
    """One target-only diagnostic: hide car at enrollment while holding genuine fit logits fixed."""
    with np.load(cohort) as a:
        freq, counts = a["enroll_global_class_counts"], a["enroll_class_counts"]
        label, peer = a["label"], a["peer_label"]
        split, valid = a["split"], a["peer_valid"]
        missing = {}
        for c in np.flatnonzero(freq == 0):
            roles = []
            for r in (0, 1, 2):
                source = (split == r) & (label == c)
                roles.append(
                    dict(
                        source=int(source.sum()),
                        ordinary=int((source & a["ordinary"]).sum()),
                        high=int((source & a["high"]).sum()),
                        active=int((source & a["active"]).sum()),
                        peer=int(((split == r) & valid & (peer == c)).sum()),
                    )
                )
            missing[int(c)] = roles
        car = 0
        rows = (split == 1) & a["ordinary"] & (label == car)
        ids = a["ids"][rows]
        if freq[car] < 1 or not len(ids):
            raise ValueError("Car omission needs real enrollment and marked fit cases")
        full = train.enrolled_class_profiles(counts, freq).numpy()
        withheld, totals = counts.copy(), freq.copy()
        withheld[:, car], totals[car] = 0, 0
        absent = train.enrolled_class_profiles(withheld, totals).numpy()
        # Anchor outputs and enrollment calibration are independent of this counterfactual
        # fit label change. Isolate d BCE(q,t)/d logit(q)=q-t before reducing the loss.
        predicted = relation.logits(torch.from_numpy(a["surprise"][rows])).sigmoid().numpy()
        stats = dict(
            rows=int(rows.sum()),
            witnessed=int((valid & rows).sum()),
            enroll_car=int(freq[car]),
            mean_anchor_q=float(predicted.mean()),
        )
        source_mask, peer_mask, physical_mask = train.supervision_masks(
            torch.from_numpy(label[rows]).long(),
            torch.from_numpy(peer[rows]).long(),
            torch.from_numpy(valid[rows]),
            torch.from_numpy(totals > 0),
        )
        stats.update(
            withheld_source_labels=int(source_mask.sum()),
            withheld_peer_labels=int(peer_mask.sum()),
            withheld_physical_cases=int(physical_mask.sum()),
            masked_semantic_derivative=float(
                np.max(np.abs((predicted - absent[ids, car]) * source_mask.numpy()[:, None]))
            ),
        )
        for name, profile in (("registered", full), ("withheld", absent)):
            target = profile[ids, car]
            grad = predicted - target
            stats[name] = dict(
                mean_target=float(target.mean()),
                mean_gradient=float(grad.mean()),
                positive_gradient_fraction=float((grad > 0).mean()),
            )
    return dict(missing_class_roles=missing, pseudo_omission=stats)


@torch.inference_mode()
def compare(cohort, trained, output, *, factorial=False):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(cohort.with_suffix(".json").read_text())
    anchor, _ = model(tail.ANCHOR)
    current, checkpoint = model(trained)
    if checkpoint["cohort_sha256"] != p.digest(cohort) or manifest["checkpoint"] != p.digest(tail.ANCHOR):
        raise ValueError("Input cohort or reference checkpoint differs from training")
    # Only pair projection and relation mass can differ. Each counterfactual
    # uses the same query, ordered candidate keys, final readout and calibration.
    frozen = {
        k
        for k in anchor.state_dict()
        if not k.startswith(("shortlist.verifier.relation.", "shortlist.verifier.output."))
    }
    old, new = anchor.state_dict(), current.state_dict()
    if any(not torch.equal(old[k], new[k]) for k in frozen):
        raise ValueError("Parameters outside the trained pair calculation differ")
    with np.load(cohort) as source:
        fields = (
            "x",
            "ids",
            "query",
            "keys",
            "measured",
            "neighborhood",
            "host_prob",
            "term",
            "surprise",
            "attention",
            "ordinary_weight",
            "ordinary",
            "label",
            "frame",
            *tail.STRATA,
        )
        held = source["split"] == 2
        data = {k: source[k][held] for k in fields}
        class_counts = source["enroll_global_class_counts"]
    errors = dict(old_term=0.0, old_surprise=0.0, old_attention=0.0, new_forward=0.0)
    rows = np.arange(len(data["term"]))
    panels, crossed, checks = [], [], {}
    for ix in np.array_split(rows, int(np.ceil(len(rows) / 1024))):
        x, ids, q, keys = (torch.from_numpy(data[k][ix]) for k in ("x", "ids", "query", "keys"))
        inputs = {k: torch.from_numpy(data[k][ix]) for k in ("measured", "neighborhood", "host_prob")}
        r0, r1 = ([], []) if factorial else (None, None)
        s0, w0, t0 = states(anchor, x, ids, q, keys, inputs, r0)
        s1, w1, t1 = states(current, x, ids, q, keys, inputs, r1)
        if factorial:
            unpooled, diffs = cross_states(
                current,
                ids,
                torch.from_numpy(data["label"][ix]),
                q,
                s0,
                s1,
                w0,
                w1,
                r0[0]["relation_mass"],
                r1[0]["relation_mass"],
                t0,
                t1,
            )
            crossed.append(unpooled)
            for k, value in diffs.items():
                checks[k] = max(value, checks.get(k, 0.0))
        if not torch.equal(s0.mean(1), t0[:, 1]):
            raise ValueError("Parent's second input differs from the simple mean")
        d = (s1 - s0).mean(1, keepdim=True)
        columns = torch.stack([term(current, q, t) for t in (t0, t0 + d, t1 - d, t1)], 1)
        v = current.shortlist.verifier
        source_q, source_keys = v.relation_inputs(x, ids)
        raw = v(x, ids, q - source_q, keys - source_keys, **inputs)
        endpoint_checks = dict(
            old_term=columns[:, 0] - torch.from_numpy(data["term"][ix]),
            old_surprise=s0 - torch.from_numpy(data["surprise"][ix]),
            old_attention=w0 - torch.from_numpy(data["attention"][ix]),
            new_forward=columns[:, -1] - calibrate(current, raw),
        )
        for k, v in endpoint_checks.items():
            errors[k] = max(errors[k], v.abs().max().item())
        panels.append(columns.numpy())
    if (
        max(errors["old_term"], errors["new_forward"]) > 2.0e-6
        or errors["old_surprise"] > 2.0e-5
        or errors["old_attention"] > 2.0e-6
    ):
        raise ValueError(f"Replay outside deployment tolerance: {errors}")
    values = np.concatenate(panels).astype(np.float64)
    if not np.array_equal(values[:, 0] > 0, data["term"] > 0):
        raise ValueError("An active anchor decision was lost in replay")
    inclusion = tail.inclusion_probability(data, [x for x in manifest["frames"] if x["split"] == 2])
    expected = json.loads(trained.with_name("fit.json").read_text())["after"]
    output_data = dict(
        replay_max_error=errors,
        term_columns=["old", "common_only", "specific_only", "trained"],
        cohort_checkpoint=manifest["checkpoint"],
        checkpoint=p.digest(trained),
        panels={},
    )
    if factorial:
        terms = np.concatenate(crossed).astype(np.float64)
        if not (
            np.array_equal(terms[:, 0, 0], values[:, 0]) and np.array_equal(terms[:, 7, 0], values[:, -1])
        ):
            raise ValueError("Anchor/full factorial endpoints do not match the actual deployment calibration")
        output_data.update(
            factor_order=list(MODES),
            factor_checks=checks,
            availability=availability(cohort, current.shortlist.verifier.relation),
        )
    for name in ("ordinary", "active", "high"):
        use = data[name]
        w = data["ordinary_weight"][use] if name == "ordinary" else 1 / inclusion[use]
        f0, fc, fs, f1 = v = values[use].T
        mean = np.average(v, axis=1, weights=w)
        active = np.average(v > 0, axis=1, weights=w)
        if not np.allclose(
            [mean[-1], active[-1]],
            [expected[name]["mean_term"], expected[name]["active"]],
            atol=5.0e-7,
            rtol=0,
        ):
            raise ValueError("Actual trained endpoint differs from fitted normal validation")
        exits = (f0 > 0) & (f1 == 0)
        exit_stats = {}
        for mechanism, side in (("common", fc), ("specific", fs)):
            term_exits = (f0 > 0) & (side == 0)
            exit_stats[mechanism] = dict(
                reproduced=int((exits & term_exits).sum()),
                reproduced_weight_fraction=w[exits & term_exits].sum() / w[exits].sum()
                if exits.any()
                else None,
                counterfactual_exits=int(term_exits.sum()),
                false_exit_weight_fraction=w[~exits & term_exits].sum() / w[term_exits].sum()
                if term_exits.any()
                else None,
            )
        common = 0.5 * ((fc - f0) + (f1 - fs))
        specific = 0.5 * ((fs - f0) + (f1 - fc))
        if not np.allclose(common + specific, f1 - f0, atol=1.0e-12, rtol=0):
            raise ValueError("Symmetric finite differences do not sum to the actual change")
        output_data["panels"][name] = dict(
            rows=int(use.sum()),
            mean_term=mean.tolist(),
            fraction_active=active.tolist(),
            symmetric_common=np.average(common, weights=w),
            symmetric_specific=np.average(specific, weights=w),
            actual_exits=int(exits.sum()),
            exits=exit_stats,
        )
        if factorial:
            per = terms[use]
            mapped = data["label"][use] >= 0
            registered = mapped & (class_counts[data["label"][use].clip(min=0)] > 0)
            blocks = (data["frame"][use] - data["frame"].min()) // 20
            mass = np.bincount(blocks, weights=w, minlength=5)
            draws = np.array(list(itertools.product(range(5), repeat=5)))
            weight_draw = mass[draws].sum(1)
            out = {}
            for j, mode in enumerate(MODES):
                v = per[:, j]
                covered = exits & (v[:, 0] == 0)
                delta_sum = np.bincount(blocks, weights=w * (v[:, 0] - f0), minlength=5)
                interval = np.quantile(delta_sum[draws].sum(1) / weight_draw, [0.025, 0.975])
                out[mode] = dict(
                    mean_term=float(np.average(v[:, 0], weights=w)),
                    fraction_active=float(np.average(v[:, 0] > 0, weights=w)),
                    exits_reproduced=int(covered.sum()),
                    weighted_exit_reproduction=float(w[covered].sum() / w[exits].sum())
                    if exits.any()
                    else None,
                    centered_mse=float(np.average(v[mapped, 1], weights=w[mapped])),
                    class_nll=float(np.average(v[mapped, 2], weights=w[mapped])),
                    registered_relative_kl=float(np.average(v[registered, 3], weights=w[registered])),
                    mean_term_change_interval=interval.tolist(),
                )
            output_data["panels"][name].update(
                modes=out, mapped=int(mapped.sum()), registered=int(registered.sum())
            )
    encoded = json.dumps(output_data, indent=2, allow_nan=False)
    with output.open("x") as stream:
        stream.write(encoded + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "trained", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--factorial",
        action="store_true",
        help="Cross response mean, contrasts and both frozen routing measures",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        compare(args.cohort, args.trained, args.output, factorial=args.factorial)
