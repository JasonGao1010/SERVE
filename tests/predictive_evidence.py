"""Score template hypotheses before revealing the class and return count of a real registered patch."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import tail


def count_bin(measured):
    # The archived first coordinate is log(1 + number of returns in the fine cell).
    count = np.rint(np.expm1(measured[:, 0])).astype(int)
    if np.any(count < 1):
        raise ValueError("A corroborated observed return must occupy its fine cell")
    return np.searchsorted([2, 4, 8, 16, 32], count, side="right")


def enrollment_laws(data, rows, classes):
    bins = 6
    events = bins * data["label"][rows].astype(int) + count_bin(data["measured"][rows])
    weight = data["ordinary_weight"][rows].astype(float)
    weight /= weight.mean()
    pooled = np.bincount(events, weights=weight, minlength=classes * bins) + .5
    pooled /= pooled.sum()
    joint = np.zeros((512, classes * bins))
    np.add.at(joint, (data["ids"][rows].ravel(), np.repeat(events, 4)), np.repeat(weight, 4))
    host_groups = np.zeros((classes, classes * bins))
    np.add.at(host_groups, (data["host_prob"][rows].argmax(1), events), weight)
    return (pooled, (joint + 8 * pooled) / (joint.sum(1, keepdims=True) + 8),
            (host_groups + 8 * pooled) / (host_groups.sum(1, keepdims=True) + 8))


def blend(left, right, weight):
    return left + (right - left) * weight


def mean_loss(a, b, weight, gate):
    return -np.average(np.log(blend(a, b, gate).clip(1.e-100)), weights=weight)


def scalar_gate(a, b, weight):
    def loss(x):
        return mean_loss(a, b, weight, x)

    interior = minimize_scalar(loss, bounds=(0., 1.), method="bounded")
    if not interior.success:
        raise ValueError(interior.message)
    return min((0., interior.x, 1.), key=loss)


def measure(law, label, bins):
    """Sum out an unavailable semantic mark. The physical mark exists for every selected peer."""
    row = np.arange(len(label))
    marginal = law.reshape(len(label), -1, 6).sum(1)[row, bins]
    joint = law[row, 6 * label.clip(min=0) + bins]
    return np.where(label >= 0, joint, marginal), marginal


def source_semantics(host, context):
    """Observed center and surrounding semantic distributions, independent of the peer marks."""
    host = np.maximum(host.astype(float), 1.e-12)
    host /= host.sum(1, keepdims=True)
    context = context.astype(float).reshape(len(host), 2, -1)
    surroundings = (context[:, :, :-1] * context[:, :, -1:]).sum(1)
    mass = surroundings.sum(1, keepdims=True)
    surroundings = np.divide(surroundings, mass, out=host.copy(), where=mass > 0)
    surroundings = (surroundings + 1.e-12) / (surroundings.sum(1, keepdims=True) + 1.e-12 * host.shape[1])
    return host, surroundings


def fit_source_law(host, surroundings, src, peer, labels, train, design):
    """Fit class interpolation and count transition using the specified training observations only."""
    which = np.flatnonzero(train & (labels >= 0))
    eta = scalar_gate(host[which, labels[which]], surroundings[which, labels[which]], design[which])
    base_class = blend(host, surroundings, eta)
    trans = np.full((6, 6), .5)
    fit_weight = design[train] / design[train].mean()
    np.add.at(trans, (src[train], peer[train]), fit_weight)
    trans /= trans.sum(1, keepdims=True)
    return (base_class[:, :, None] * trans[src, None, :]).reshape(len(src), -1), eta


def evaluate(cohort, output):
    if output.exists():
        raise FileExistsError(output)
    meta = json.loads(cohort.with_suffix(".json").read_text())
    if meta["checkpoint"] != p.digest(tail.ANCHOR):
        raise ValueError("Expected the frozen physical-anchor sampling population")
    with np.load(cohort) as archive:
        fields = ("split", "frame", "slot", "ordinary", "ordinary_weight", "label", "peer_label",
                  "peer_valid", "measured", "peer_measured", "host_prob", "context", "ids",
                  "attention", "physical_prior", *tail.STRATA)
        data = {k: archive[k] for k in fields}
    enrollment = np.flatnonzero((data["split"] == 0) & data["ordinary"] & (data["label"] >= 0))
    rows = np.flatnonzero((data["split"] > 0) & data["peer_valid"])
    src, peer = count_bin(data["measured"][rows]), count_bin(data["peer_measured"][rows])
    ids, labels = data["ids"][rows], data["peer_label"][rows].astype(int)
    train = (data["split"][rows] == 1) & data["ordinary"][rows]
    test = data["split"][rows] == 2
    frames = data["frame"][rows]
    groups = np.unique(frames[test])
    if (len(groups) != 10 or len(set(frames[train]) & set(groups)) or
            set(data["frame"][enrollment]) & set(frames)):
        raise ValueError("Check disjoint source roles")
    design = data["ordinary_weight"][rows].astype(float)
    fit_weight = design[train] / design[train].mean()
    host, surroundings = source_semantics(data["host_prob"][rows], data["context"][rows])
    base, eta = fit_source_law(host, surroundings, src, peer, labels, train, design)
    base_value, base_geom = measure(base, labels, peer)

    pooled, profiles, host_groups = enrollment_laws(data, enrollment, host.shape[1])
    weights = data["attention"][rows].astype(float)
    weights /= weights.sum(1, keepdims=True)
    routed = np.einsum("nk,nkd->nd", weights, profiles[ids])
    if not np.allclose(routed.sum(1), 1.):
        raise ValueError("Template forecast is not normalized")
    # Source-only uncertainty: worst total-variation change in the routed forecast
    # after leaving out one whole enrollment block. Three blocks do not define a CI.
    blocks = data["frame"][enrollment] // 70
    if len(np.unique(blocks)) != 3:
        raise ValueError("Expected three disjoint enrollment time blocks")
    sensitivity = np.zeros(len(rows))
    for block in np.unique(blocks):
        _, dropped, _ = enrollment_laws(data, enrollment[blocks != block], host.shape[1])
        alt = np.einsum("nk,nkd->nd", weights, dropped[ids])
        sensitivity = np.maximum(sensitivity, np.abs(alt - routed).sum(1) / 2)
    physical = (weights * data["physical_prior"][rows]).sum(1)
    columns = np.column_stack((sensitivity, physical))
    location = np.average(columns[train], axis=0, weights=fit_weight)
    scale = np.sqrt(np.average((columns[train] - location) ** 2, axis=0, weights=fit_weight))
    features = np.column_stack((np.ones(len(rows)), (columns - location) / np.maximum(scale, 1.e-8)))
    fits = {}
    values = {"source": (base_value, base_geom)}
    for name, hypothesis in (("pooled", np.broadcast_to(pooled, base.shape)),
                             ("host_groups", host @ host_groups),
                             ("uniform", profiles[ids].mean(1)), ("routed", routed)):
        target, geom = measure(hypothesis, labels, peer)
        lam = scalar_gate(base_value[train], target[train], fit_weight)
        fits[name] = float(lam)
        values[name] = (blend(base_value, target, lam), blend(base_geom, geom, lam))
    template, geom = measure(routed, labels, peer)
    values["template_alone"] = (template, geom)

    coefficients, gates = {}, {}
    for name, cols in (("stability_only", [0, 1]), ("physical_only", [0, 2]), ("reliability", [0, 1, 2])):
        x = features[:, cols]

        def gated_loss(coef):
            gate = expit(x[train] @ coef)
            return mean_loss(base_value[train], template[train], fit_weight, gate) + .001 * (coef[1:] @ coef[1:])

        optimum = minimize(gated_loss, np.zeros(len(cols)), method="BFGS")
        if not optimum.success:
            raise ValueError(optimum.message)
        gate = expit(x @ optimum.x)
        coefficients[name] = optimum.x.tolist()
        gates[name] = gate
        values[name] = (blend(base_value, template, gate), blend(base_geom, geom, gate))
    inclusion = tail.inclusion_probability(data, meta["frames"])[rows]
    upper = np.quantile(sensitivity[train], .75)
    panels = {}
    # The previous physical model enrolled partners of 219 and 289; partners of 309
    # appeared in its normal validation. This source-level sensitivity removes all three.
    fresh = ~np.isin(frames, (219, 289, 309))
    draws = np.array(list(itertools.product(range(5), repeat=5)))
    for panel, mask in (("ordinary", data["ordinary"][rows]), ("original_active", data["active"][rows]),
                        ("high", data["high"][rows]), ("host_wrong", data["wrong"][rows]),
                        ("source_ambiguous", data["ambiguous"][rows]),
                        ("high_no_prior_partners", data["high"][rows] & fresh),
                        ("host_wrong_no_prior_partners", data["wrong"][rows] & fresh),
                        ("high_sensitivity", sensitivity >= upper)):
        select = test & mask
        true_class = select & (labels >= 0)
        weight = design if panel == "ordinary" else 1 / inclusion
        summary = {}
        def paired(marked, reference):
            delta = np.log(reference[select]) - np.log(marked[select])
            block = np.searchsorted(groups, frames[select]) // 2
            totals = np.bincount(block, weights=weight[select], minlength=5)
            errors = np.bincount(block, weights=weight[select] * delta, minlength=5)
            denom = totals[draws].sum(1)
            changes = errors[draws].sum(1)[denom > 0] / denom[denom > 0]
            return dict(difference=float(np.average(delta, weights=weight[select])),
                        block_interval=np.quantile(changes, [.025, .975]).tolist())

        for name, (marked, geometry) in values.items():
            if (marked <= 0).any() or (geometry <= 0).any():
                raise ValueError("Forecast assigns zero mass to a witnessed event")
            summary[name] = dict(event_nll=float(-np.average(np.log(marked[select]), weights=weight[select])),
                mapped_joint_nll=float(-np.average(np.log(marked[true_class]), weights=weight[true_class])),
                geometry_nll=float(-np.average(np.log(geometry[select]), weights=weight[select])),
                vs_source=paired(marked, base_value))
        panels[panel] = dict(queries=int(select.sum()), mapped=int(true_class.sum()),
                             mean_gate=float(np.average(gates["reliability"][select], weights=weight[select])),
                             mean_sensitivity=float(np.average(sensitivity[select], weights=weight[select])),
                             models=summary,
                             routed_vs_host_groups=paired(values["routed"][0], values["host_groups"][0]),
                             reliability_vs_routed=paired(values["reliability"][0], values["routed"][0]))
    p.write_json(output, dict(enrollment_points=len(enrollment), optimizer_queries=int(train.sum()),
        held_queries=int(test.sum()), source_context_mix=float(eta), mixture_weights=fits,
        reliability_coefficients=coefficients, feature_means=location.tolist(), feature_scales=scale.tolist(),
        sensitivity_upper_quartile=float(upper), panels=panels))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.cohort, args.output)
