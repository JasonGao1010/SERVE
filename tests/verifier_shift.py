"""Use the deployed nonlinear verifier readout to separate two changes of its two pooled inputs."""

import argparse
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


def states(net, x, ids, q, keys, inputs):
    s, w, average = net.shortlist.verifier.pair_state(x, ids, q, keys, **inputs)
    return s, w, torch.cat(((w * s).sum(1, keepdim=True), average), 1)


@torch.inference_mode()
def compare(cohort, trained, output):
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
            "frame",
            *tail.STRATA,
        )
        held = source["split"] == 2
        data = {k: source[k][held] for k in fields}
    errors = dict(old_term=0.0, old_surprise=0.0, old_attention=0.0, new_forward=0.0)
    rows = np.arange(len(data["term"]))
    panels = []
    for ix in np.array_split(rows, int(np.ceil(len(rows) / 1024))):
        x, ids, q, keys = (torch.from_numpy(data[k][ix]) for k in ("x", "ids", "query", "keys"))
        inputs = {k: torch.from_numpy(data[k][ix]) for k in ("measured", "neighborhood", "host_prob")}
        s0, w0, t0 = states(anchor, x, ids, q, keys, inputs)
        s1, _, t1 = states(current, x, ids, q, keys, inputs)
        if not torch.equal(s0.mean(1), t0[:, 1]):
            raise ValueError("Parent's second input differs from the simple mean")
        d = (s1 - s0).mean(1, keepdim=True)
        columns = torch.stack([term(current, q, t) for t in (t0, t0 + d, t1 - d, t1)], 1)
        v = current.shortlist.verifier
        source_q, source_keys = v.relation_inputs(x, ids)
        raw = v(x, ids, q - source_q, keys - source_keys, **inputs)
        checks = dict(
            old_term=columns[:, 0] - torch.from_numpy(data["term"][ix]),
            old_surprise=s0 - torch.from_numpy(data["surprise"][ix]),
            old_attention=w0 - torch.from_numpy(data["attention"][ix]),
            new_forward=columns[:, -1] - calibrate(current, raw),
        )
        for k, v in checks.items():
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
    encoded = json.dumps(output_data, indent=2, allow_nan=False)
    with output.open("x") as stream:
        stream.write(encoded + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cohort", "trained", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        compare(args.cohort, args.trained, args.output)
