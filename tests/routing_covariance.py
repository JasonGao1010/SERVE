"""Fixed-route contrasts on real normal probe observations, with exact within-return permutation controls."""
import argparse
import itertools
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import tail
from normal_tail_controls import summarize, contrast
from verifier_shift import model, states, calibrate

PERM = torch.tensor(list(itertools.permutations(range(4))))
PAIRS = np.array(list(itertools.combinations(range(4), 2))).T


def readouts(net, query, weighted, mean):
    """Run all (query, context-weighted surprise, mean surprise) through the frozen nonlinear path."""
    inp = torch.cat((query[:, None].expand(-1, weighted.shape[1], -1),
                     weighted[:, :, None], mean[:, None, None].expand(-1, weighted.shape[1], 1)), 2)
    raw = net.shortlist.verifier.readout(inp.flatten(0, 1)).flatten()
    scaled = (raw-net.shortlist.offset)/net.shortlist.width
    zero = torch.zeros_like(scaled)
    z = torch.stack((zero,zero,zero,zero,scaled,zero), 1)
    preclip = scaled + net.shortlist.readout.output(net.shortlist.readout.features(z))[:, 2, 2]
    if net.extension_readout.mix[2].clamp(0,1) != 0:
        raise ValueError("Diagnostic requires the archived clipped calibration")
    return [u.reshape_as(weighted) for u in (raw, preclip, preclip.clamp(0,1))]


def paired_summary(a, b, weights, blocks, mask):
    if not mask.any():
        return dict(rows=0)
    aa = summarize(a, weights, blocks, mask)
    bb = summarize(b, weights, blocks, mask)
    return dict(rows=aa["rows"], block_rows=aa["block_rows"], actual=aa["mean"], reference=bb["mean"],
                actual_minus_reference=contrast(aa, bb))


@torch.inference_mode()
def examine(cohort, checkpoint, output):
    start = time.perf_counter()
    torch.set_num_threads(2)
    anchor, _ = model(tail.ANCHOR)
    current, saved = model(checkpoint)
    meta = json.loads(cohort.with_suffix(".json").read_text())
    if (p.digest(tail.ANCHOR) != meta["checkpoint"] or p.digest(cohort) != saved["cohort_sha256"]
            or current.shortlist.verifier.response_mode != "contrast"):
        raise ValueError("Expected the anchored contrast checkpoint fitted to this cohort")
    fields = ("frame", "slot", "peer_slot", "third_slot", "x", "ids", "query", "keys", "measured",
              "neighborhood", "host_prob", "term", "preclip", "ordinary_weight", "ordinary", "surprise",
              "attention", "label", "peer_valid", "peer_label", "peer_measured", *tail.STRATA)
    with np.load(cohort) as archive:
        held = archive["split"] == 2
        d = {k:archive[k][held] for k in fields}
        counts = archive["enroll_global_class_counts"]
    u = []
    metric = []
    targets = []
    errors = {}
    def check(name, residual):
        errors[name] = max(errors.get(name,0.), residual.abs().max().item())

    for ix in np.array_split(np.arange(len(d["ids"])), int(np.ceil(len(d["ids"])/384))):
        x, ids, q, keys = [torch.from_numpy(d[k][ix]) for k in ("x", "ids", "query", "keys")]
        inp = {k:torch.from_numpy(d[k][ix]) for k in ("measured","neighborhood","host_prob")}
        s0, w, t0 = states(anchor, x, ids, q, keys, inp, None)
        s1, w1, t1 = states(current, x, ids, q, keys, inp, None)
        if not torch.equal(w, w1) or not torch.equal(t1[:, 1], s1.mean(1)):
            raise ValueError("Routing or set aggregation changed")
        check("archived_surprises", s0-torch.from_numpy(d["surprise"][ix]))
        check("archived_routing", w-torch.from_numpy(d["attention"][ix]))
        # Preserve the anchor response for each identity. Reassign only the centered learned corrections.
        delta = s1.double() - s0.double()
        check("actual_mean_change", delta.mean(1))
        centered = delta - delta.mean(1,keepdim=True)
        wc = w.double() - w.double().mean(1,keepdim=True)
        opportunity = wc.norm(dim=1)*centered.norm(dim=1)
        all_u = (wc[:,None,:]*centered[:,PERM]).sum(2)
        check("mean_perm", all_u.mean(1))
        check("perm_variance", (all_u.square().mean(1) - opportunity.square()/3))
        sorted_w, sorted_d = wc.sort(1).values, centered.sort(1).values
        check("upper_sorted", (sorted_w*sorted_d).sum(1) - all_u.amax(1))
        check("lower_sorted", (sorted_w*sorted_d.flip(1)).sum(1)-all_u.amin(1))
        check("weighted_identity", (t1[:,0]-t0[:,0]).double()-all_u[:,0])
        # Column 0 is the anchor. Column 1 is the actual candidate assignment. All use the same old set mean.
        weights = torch.cat((t0[:,:1], (t0[:,:1].double()+all_u).float()), 1)
        raw, pre, term = readouts(anchor, q, weights, t0[:,1])
        actual_raw = current.shortlist.verifier.readout(torch.cat((q,t1),1)).flatten()
        check("current_raw", raw[:,1]-actual_raw)
        check("current_term", term[:,1]-calibrate(current,actual_raw))
        check("archived_preclip", pre[:,0]-torch.from_numpy(d["preclip"][ix]))
        check("archived_term", term[:,0]-torch.from_numpy(d["term"][ix]))
        if not torch.equal(term[:,0] > 0, torch.from_numpy(d["term"][ix]) > 0):
            raise ValueError("Archived normal verifier activation changed in replay")
        # Exact anchor derivative of the frozen Linear-SiLU-Linear readout along its context pooled input.
        linear, _, final = anchor.shortlist.verifier.readout
        z = linear(torch.cat((q,t0),1))
        sig = z.sigmoid()
        jac = ((sig*(1+z*(1-sig))) * linear.weight[:,-2] * final.weight[0]).sum(1)
        u.append(all_u.numpy())
        metric.append(np.column_stack((opportunity.numpy(), jac.numpy(), raw.numpy(), pre.numpy(), term.numpy())))
        peer = torch.from_numpy(d["peer_measured"][ix])
        geom = current.shortlist.verifier.compatibility.agreement(peer,ids)
        cls = torch.from_numpy(d["peer_label"][ix].clip(0)).long()
        law = current.shortlist.verifier.relation.classes[ids,cls[:,None]]
        targets.append(torch.stack((s0,s1,centered.float(),geom,geom*law),1).numpy())
    if (max(errors[k] for k in ("mean_perm","perm_variance","upper_sorted","lower_sorted")) > 1.e-10
            or max(errors[k] for k in ("archived_surprises","weighted_identity","actual_mean_change","current_raw",
                                       "archived_preclip")) > 2.e-5
            or max(errors[k] for k in ("archived_routing","archived_term","current_term")) > 2.e-6):
        raise ValueError(f"Deployment or permutation parity failed: {errors}")

    u = np.concatenate(u)
    m = np.concatenate(metric).astype(np.float64)
    opportunity, jac = m[:,:2].T
    raw, pre, terms = np.split(m[:,2:], 3, axis=1)
    s0, s1, centered, geom, joint = np.concatenate(targets).transpose(1,0,2).astype(np.float64)
    _, records = tail.frames()
    held_frames = np.unique(d["frame"])
    strict, plane = tail.geometrical_checks(d, records, held_frames)
    spatial, _ = tail.boundary_visibility(d, records, held_frames)
    prob = tail.inclusion_probability(d, [v for v in meta["frames"] if v["split"] == 2])
    blocks = (d["frame"]-219)//20
    masks = dict(ordinary=d["ordinary"], high=d["high"], active=d["active"], active_high=d["active"] & d["high"],
                 near_off=(pre[:,0] >= -.1) & (pre[:,0] <= 0), far_off=pre[:,0] < -.1,
                 interior=(pre[:,0]>0) & (pre[:,0]<1), saturated=pre[:,0]>=1,
                 mapped_boundary=spatial["class_boundary"],
                 mapped_interior=spatial["boundary_testable"] & ~spatial["class_boundary"],
                 corroborated=d["peer_valid"], strict_patch=strict, strict_planar=strict & plane)
    # Signs smaller than the replay resolution do not identify a direction.
    eps = 2.e-6
    dr, dt = [arr[:,1:] - arr[:,:1] for arr in (raw,terms)]
    input_order = np.argsort(u, axis=1)
    raw_drops = np.diff(np.take_along_axis(dr, input_order, axis=1), axis=1)
    resolved_pairs = np.diff(np.take_along_axis(u, input_order, axis=1), axis=1) > eps
    reversals = (raw_drops < -eps) & resolved_pairs
    original = np.column_stack((u[:,0],abs(u[:,0]),dr[:,0],abs(dr[:,0]),dt[:,0],abs(dt[:,0]),
                                dt[:,0] < -eps,dt[:,0] > eps))
    perm = np.column_stack((u.mean(1),np.abs(u).mean(1),dr.mean(1),np.abs(dr).mean(1),
                           dt.mean(1),np.abs(dt).mean(1),(dt < -eps).mean(1),(dt > eps).mean(1)))
    result = {}
    for name, mask in masks.items():
        if not mask.any():
            result[name] = dict(rows=0)
            continue
        w = d["ordinary_weight"] if name == "ordinary" else 1/prob
        stat = paired_summary(original,perm,w,blocks,mask)
        def mean(x, valid=mask):
            return float(np.average(x[valid], weights=w[valid])) if valid.any() else None
        valid = mask & (opportunity > 1.e-6)
        directional = mask & (abs(u[:,0]) > eps) & (abs(dr[:,0]) > eps)
        live = mask & (abs(dt[:,0]) > eps)
        dext = (dt.max(1)-dt.min(1)) > eps
        stat.update(estimated_points=float(w[mask].sum()), mean_opportunity=mean(opportunity),
                    mean_alignment=mean(u[:,0]/np.maximum(opportunity,1.e-12),valid),
                    linear_approximation_mae=mean(abs(dr[:,0]-jac*u[:,0])),
                    permutation_rank_reversals=int(reversals[mask].sum()),
                    distinct_adjacent_permutations=int(resolved_pairs[mask].sum()),
                    weighted_input_negative=mean(u[:,0]<-eps),
                    raw_same_sign=mean(u[:,0]*dr[:,0]>0, directional), raw_resolved_rows=int(directional.sum()),
                    raw_slope_positive=mean(jac>0), weighted_vs_calibrated_same_sign=mean(u[:,0]*dt[:,0]>0, live),
                    calibrated_resolved_rows=int(live.sum()),
                    actual_raw_permutation_percentile=mean(((dr < dr[:,0,None]-eps).sum(1) +
                                                            .5*(abs(dr-dr[:,0,None])<=eps).sum(1))/24),
                    any_permutation_moves_term=mean(dext),
                    any_permutation_reduces_term=mean(dt.min(1) < -eps),
                    any_permutation_increases_term=mean(dt.max(1) > eps),
                    mean_most_negative_term_delta=mean(dt.min(1)),mean_most_positive_term_delta=mean(dt.max(1)))
        result[name] = stat

    # Independent previous-scan evidence: test the direction of all six pair corrections.
    # Headroom is defined by the original ranking within the fixed shortlist and the observed peer target.
    peer_results = {}
    for kind, target, available in (("physical", geom, d["peer_valid"]),
                                  ("class_and_physical", joint, d["peer_valid"] & (d["peer_label"]>=0)
                                   & (counts[d["peer_label"]] > 0))):
        a,b = PAIRS
        y = target[:,a] - target[:,b]
        order0, order1 = s0[:,b]-s0[:,a],s1[:,b]-s1[:,a]
        correction = -(centered[:,a]-centered[:,b])
        perm_accuracy = np.zeros_like(y)
        for permute in PERM.tolist():
            reassigned = s0 + centered[:,permute]
            perm_accuracy += ((reassigned[:,b] - reassigned[:,a]) * y > 0) / len(PERM)
        pair_results = {}
        for region, selected in (("all", available), ("strict", available & strict),
                                 ("active", available & d["active"]), ("high",available & d["high"])):
            for strength, thresh in (("resolved",1.e-6),("separated",.1)):
                mask = selected[:,None] & (abs(y)>thresh)
                wf = np.broadcast_to((1/prob)[:,None], mask.shape)
                if not mask.any():
                    continue
                before, after = order0*y > 0, order1*y > 0
                originally_wrong = mask & ~before
                originally_right = mask & before
                def fraction(x, selected):
                    return float(np.average(x[selected], weights=wf[selected])) if selected.any() else None
                item = dict(centers=int(mask.any(1).sum()), pairs=int(mask.sum()),
                            effective_pair_weight=float(wf[mask].sum()), correct_before=fraction(before,mask),
                            correct_after=fraction(after,mask), helpful_direction=fraction(correction*y>0,mask),
                            already_correct_pairs=int(originally_right.sum()), initially_wrong_pairs=int(originally_wrong.sum()),
                            repaired=fraction(after,originally_wrong), spoiled=fraction(~after,originally_right))
                # A per-point sum with pair-count weight preserves exactly the same pair-level estimand.
                n = mask.sum(1)
                score = lambda flags: (flags*mask).sum(1)[:,None] / n.clip(1)[:,None]
                change = paired_summary(score(after), score(before), n/prob, blocks, n>0)
                item["after_minus_before"] = change["actual_minus_reference"]
                exact_null = paired_summary(score(after), score(perm_accuracy), n/prob, blocks, n>0)
                item["permuted_correct"] = exact_null["reference"][0]
                item["after_minus_permuted"] = exact_null["actual_minus_reference"]
                pair_results[f"{region}_{strength}"] = item
        peer_results[kind] = pair_results
    p.write_json(output, dict(contrast_checkpoint=p.digest(checkpoint),probe_frames=held_frames.tolist(),
                 columns=["signed_weighted_input","absolute_weighted_input","signed_raw","absolute_raw",
                          "signed_calibrated_term","absolute_calibrated_term","lower_term","raise_term"],
                 max_error=errors,panels=result,peer_rank=peer_results,seconds=time.perf_counter()-start,
                 rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    runs = p.ROOT/"assets/runs"
    parser.add_argument("--cohort", type=Path, default=runs/"normal-tail/cohort.npz")
    parser.add_argument("--checkpoint", type=Path, default=runs/"response-contrast/model.pt")
    parser.add_argument("--output", type=Path, default=runs/"response-contrast/routing-covariance.json")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        examine(args.cohort, args.checkpoint, args.output)
