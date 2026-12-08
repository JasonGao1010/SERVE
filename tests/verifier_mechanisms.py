"""Matched normal-surface interventions inside the inherited four-template verifier."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train


@torch.inference_mode()
def collect(witnesses, destination, split, first_only, tail):
    """Capture the frozen full-scan inputs on registered pairs or the active normal tail."""
    if destination.exists():
        raise FileExistsError(destination)
    with np.load(witnesses) as source:
        keep = source["split"] == split
        first = source["frame"][keep]
        second = source["second_frame"][keep] if "second_frame" in source else first + 1
        slots = np.column_stack((source["slot"][keep], source["second_slot"][keep]))
    frames = np.column_stack((first, second))
    if first_only:
        frames, slots = frames[:, :1], slots[:, :1]
    fit, probe, _ = p.normal_populations()
    records = dict(fit + probe)
    host, model = p.FrozenHost(), train._load_reference()
    saved, tails, totals = {}, [], []
    selected = np.unique(frames[:, 1] if tail else frames)
    for frame in selected:
        raw = p.read_normal_record(records[frame])
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        blocks, parts = [], {}

        def capture(module, inputs, output):
            x, ids = inputs
            blocks.append((x, ids, output))

        with model.shortlist.verifier.register_forward_hook(capture):
            prediction = model.predict(obs, decomposition=parts)
        x, ids, response = (torch.cat(seq) for seq in zip(*blocks))
        arrays = dict(x=x, ids=ids, response=response, term=parts["local_terms"][:, 2],
                      semantic=prediction["semantic"])
        if tail:
            # Include every eligible active normal observation plus a known-probability
            # normal sample that was drawn before looking at the response.
            term = arrays["term"].cpu().numpy()
            eligibility = raw["normal"]
            active = term > 0
            official = np.zeros(len(term), bool)
            official[p.normal_queries(frame, raw)] = True
            rows = np.flatnonzero(eligibility & (active | official))
            data = {key: tensor[rows].cpu().numpy()[:, None] for key, tensor in arrays.items()}
            data.update(frame=np.full((len(rows), 1), frame), slot=obs.ids[rows, None],
                        official=official[rows])
            tails.append(data)
            totals.append((frame, len(term), int(active.sum()), int(eligibility.sum()),
                           int((eligibility & active).sum())))
            print(f"normal frame {frame} tail extracted", flush=True)
            continue
        for side in range(frames.shape[1]):
            centers = np.flatnonzero(frames[:, side] == frame)
            if not len(centers):
                continue
            wanted = slots[centers, side]
            rows = np.searchsorted(obs.ids, wanted)
            if not np.array_equal(obs.ids[rows], wanted) or not raw["normal"][rows].all():
                raise ValueError("Correspondence does not identify a normal return")
            for key, tensor in arrays.items():
                values = tensor[rows].cpu().numpy()
                if key not in saved:
                    saved[key] = np.empty((*frames.shape, *values.shape[1:]), dtype=values.dtype)
                saved[key][centers, side] = values
        print(f"normal frame {frame} extracted", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if tail:
        saved = {key: np.concatenate([part[key] for part in tails]) for key in tails[0]}
        saved["population"] = np.array(totals)
    else:
        saved.update(frame=frames, slot=slots)
    if np.any(np.diff(saved["x"][..., -4:], axis=-1) < 0):
        raise ValueError("Absolute reference distances are not in retrieval order")
    if np.any(np.diff(np.sort(saved["ids"], axis=-1), axis=-1) == 0):
        raise ValueError("Repeated identity in retrieved template set")
    np.savez_compressed(destination, **saved)


def matched_rows(x, ids, semantic, frame, donors, scale, preserve_first):
    """Match ordered distances within a quarter of each fit scale; use distinct donors."""
    observed = np.arange(len(x))
    strata = np.column_stack((semantic, np.floor(x[:, -5] / 5).astype(int)))
    if preserve_first:
        strata = np.column_stack((strata, ids[:, 0]))
    _, grouping = np.unique(strata, axis=0, return_inverse=True)
    normalized = x[:, -4:] / scale
    segment = frame // 70
    edges = []
    for group in np.unique(grouping):
        group_rows = observed[grouping == group]
        for island in np.unique(segment[group_rows]):
            left = group_rows[segment[group_rows] == island]
            right = group_rows[(segment[group_rows] != island) & donors[group_rows]]
            if not len(right):
                continue
            tree = cKDTree(normalized[right])
            k = min(32, len(right))
            distance, index = tree.query(normalized[left], k=np.arange(1, k + 1), p=np.inf,
                                         distance_upper_bound=0.25, workers=1)
            i, j = np.nonzero(np.isfinite(distance))
            source, donor = left[i], right[index[i, j]]
            valid = np.ones(len(i), bool) if preserve_first else ids[source, 0] != ids[donor, 0]
            edges.append(np.column_stack((distance[i[valid], j[valid]], source[valid], donor[valid])))
    if not edges:
        raise ValueError("No donor matches")
    distance, source, donor = np.concatenate(edges).T
    source, donor = source.astype(int), donor.astype(int)
    occupied_source = np.zeros(len(x), bool)
    occupied_donor = np.zeros(len(x), bool)
    keep = []
    for i in np.lexsort((donor, source, distance)):
        if occupied_source[source[i]] or occupied_donor[donor[i]]:
            continue
        keep.append(i)
        occupied_source[source[i]] = occupied_donor[donor[i]] = True
    return source[keep], donor[keep], distance[keep]


@torch.no_grad()
def compare(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    torch.set_num_threads(2)
    if p.digest(train.APPEARANCE_SOURCE) != train.APPEARANCE_SOURCE_SHA:
        raise ValueError("Unexpected reference weights")
    with np.load(source) as archive:
        data = {key: archive[key] for key in archive}
    x = torch.from_numpy(data["x"][:, 0])
    ids = torch.from_numpy(data["ids"][:, 0])
    first_frame = data["frame"][:, 0]
    state = torch.load(train.APPEARANCE_SOURCE, map_location="cpu", weights_only=True)["model"]
    joint = train.JointVerifier(x.shape[1] - 13)
    joint.load_state_dict({k: state["shortlist." + k] for k in joint.state_dict()})
    v = joint.verifier
    q, u, att = v.relations(x, ids)
    weighted, average = (u * att).sum(1), u.mean(1)

    def read(q, weighted, average):
        return v.readout(torch.cat((q, weighted[:, None], average[:, None]), 1)).flatten()

    def bound(response):
        # MarginalReadout masks each channel to itself. Holding the other two
        # inputs at zero therefore preserves the calibrated verifier channel.
        terms = []
        joint.integrate(response, response.new_zeros(len(response), 4), term_blocks=terms)
        return terms[0][:, 2]

    ref = read(q, weighted, average)
    initial = bound(ref)
    raw_error = float((ref - torch.from_numpy(data["response"][:, 0])).abs().max())
    term_error = float((initial - torch.from_numpy(data["term"][:, 0])).abs().max())
    sign_replay = torch.equal(initial > 0, torch.from_numpy(data["term"][:, 0]) > 0)
    if max(raw_error, term_error) > 2e-5 or not sign_replay:
        raise ValueError(f"Verifier replay does not match full scan: {raw_error}, {term_error}")
    revisit = (torch.from_numpy(data["response"][:, 1]) if data["frame"].shape[1] == 2 else None)
    width = float(joint.width)
    all_rows = np.arange(len(x))
    official = data.get("official", np.ones(len(x), bool))
    active = data["term"][:, 0] > 0
    result = dict(observations=len(x), official_sample=int(official.sum()), active=int(active.sum()),
                  width=width, cpu_replay_max_abs=[raw_error, term_error], controls={})
    if "population" in data:
        result["frames_total_active_eligible_activeeligible"] = data["population"].tolist()
    elif revisit is not None:
        result["active_revisit"] = int((data["term"][:, 1] > 0).sum())
    result["native_attention"] = dict(
        mean_max=float(att[official].amax(1).mean()),
        mean_abs_weighted_minus_average=float((weighted[official] - average[official]).abs().mean()))

    # The inherited pair response is unconstrained. Determine its direction
    # along the actual readout before assigning a normal-compatibility target.
    with torch.enable_grad():
        support = u.detach().requires_grad_()
        raw = read(q, (support * att).sum(1), support.mean(1))
        calibrated = bound(raw)
        individual = torch.autograd.grad(raw.sum(), support, retain_graph=True)[0]
        calibration = torch.autograd.grad(calibrated.sum(), raw)[0]
    result["direction"] = {}
    unsaturated = active & (data["term"][:, 0] < 1)
    for name, mask in (("ordinary", official), ("active", active), ("active_interior", unsaturated)):
        if not mask.any():
            continue
        partials = individual[mask]
        joint_slope = partials.sum(1)
        calibrated_slope = joint_slope * calibration[mask]
        result["direction"][name] = dict(
            n=int(mask.sum()), all_four_partials_positive=int((partials > 0).all(1).sum()),
            positive_raw_slope=int((joint_slope > 0).sum()),
            raw_slope_quantiles=np.quantile(joint_slope.numpy(), [0, .25, .5, .75, 1]).tolist(),
            positive_calibrated_slope=int((calibrated_slope > 0).sum()),
            positive_calibration_derivative=int((calibration[mask] > 0).sum()),
            calibration_derivative_range=[float(calibration[mask].min()), float(calibration[mask].max())])

    def measure(name, rows, output):
        item = {}
        for subset, selected in (("ordinary", official[rows]), ("originally_active", active[rows])):
            if not selected.any():
                continue
            chosen = rows[selected]
            native, score = ref[chosen], output[selected]
            calibrated = bound(score)
            original_term = torch.from_numpy(data["term"][chosen, 0])
            change = (score - native) / width
            entry = dict(n=len(chosen), raw_shift=float(change.mean()), raw_abs=float(change.abs().mean()),
                         calibrated_abs=float((calibrated - original_term).abs().mean()),
                         original_positive=int((original_term > 0).sum()),
                         gained_positive=int(((calibrated > 0) & (original_term == 0)).sum()),
                         lost_positive=int(((calibrated == 0) & (original_term > 0)).sum()))
            if revisit is not None:
                goal = revisit[chosen]
                delta = ((score - goal).abs() - (native - goal).abs()) / width
                segments = first_frame[chosen] // 70
                entry.update(repeat_baseline=float(((native - goal).abs() / width).mean()),
                             repeat_mae_change=float(delta.mean()),
                             repeat_by_segment={str(i): float(delta[segments == i].mean())
                                                for i in np.unique(segments)})
            item[subset] = entry
        result["controls"][name] = item

    measure("uniform_weights_keep_mean", all_rows, read(q, average, average))
    measure("replace_mean_by_weighted", all_rows, read(q, weighted, weighted))
    for preserve_first in (False, True):
        rows, donors, distance = matched_rows(x.numpy(), ids.numpy(), data["semantic"][:, 0], first_frame,
                                             official, v.scale[-4:].numpy(), preserve_first)
        if (first_frame[rows] // 70 == first_frame[donors] // 70).any():
            raise ValueError("Temporal segment was not held apart")
        key = "same_first" if preserve_first else "different_first"
        result[key] = dict(n=len(rows), standardized_distance_max=float(distance.max()),
                           mean_number_different_ids=float((ids[rows] != ids[donors]).float().sum(1).mean()))
        if preserve_first:
            altered = x[rows].clone()
            altered[:, :-13] = x[donors, :-13]
            changed_q, changed_u, changed_att = v.relations(altered, ids[rows])
            changed_weighted, changed_average = (changed_att * changed_u).sum(1), changed_u.mean(1)
            measure("semantic_context_all", rows, read(changed_q, changed_weighted, changed_average))
            measure("semantic_context_relations_only", rows, read(q[rows], changed_weighted, changed_average))
            measure("semantic_context_direct_query_only", rows, read(changed_q, weighted[rows], average[rows]))
            measure("donor_weights_keep_responses", rows, read(q[rows], (att[donors] * u[rows]).sum(1), average[rows]))
            measure("donor_weighted_and_mean", rows, read(q[rows], weighted[donors], average[donors]))
        else:
            altered_q, altered_u, altered_att = v.relations(x[rows], ids[donors])
            if not torch.allclose(altered_q, q[rows], atol=2e-5, rtol=0):
                raise ValueError("A key-only intervention changed context query")
            measure("donor_keys_fixed_distances", rows,
                    read(q[rows], (altered_att * altered_u).sum(1), altered_u.mean(1)))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["collect", "compare"])
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--split", type=int, choices=(0, 1), default=1)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--first-only", action="store_true")
    group.add_argument("--normal-tail", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.operation == "collect":
            p.configure_runtime()
            collect(args.source, args.destination, args.split, args.first_only, args.normal_tail)
        else:
            compare(args.source, args.destination)
