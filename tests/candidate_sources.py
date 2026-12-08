"""Matched four-identity candidate sources on registered normal-drive returns."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.spatial.distance import cdist
from scipy.special import softmax
import torch
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normal_tail_controls import contrast, summarize
import prepare as p
import tail
import train


COHORT = p.ROOT / "assets/runs/normal-tail"
OUT = p.ROOT / "assets/runs/candidate-sources"


@torch.inference_mode()
def collect(cohort, out):
    """Use all enrollment inliers. Only the pre-head native-view backbone is needed on later scans."""
    p.configure_runtime()
    start = time.perf_counter()
    with np.load(cohort/"cohort.npz") as archive:
        frame_ids, slots, stored_ids, stored_g, target_counts = (
            archive[k] for k in ("frame", "slot", "ids", "measured", "enroll_class_counts"))
    manifest = json.loads((cohort/"cohort.json").read_text())
    if p.digest(tail.ANCHOR) != manifest["checkpoint"]:
        raise ValueError("Cohort checkpoint mismatch")
    roles, records = tail.frames()
    if roles != tuple(manifest["eligible_role_groups"]):
        raise ValueError("Cohort roles changed")
    out.mkdir(parents=True, exist_ok=True)
    model, host = train.load_model(tail.ANCHOR), p.FrozenHost()
    host.eval()
    classes = np.zeros_like(target_counts)
    mass = np.zeros(len(classes), dtype=np.int64)
    sum_g = np.zeros((len(classes), 8))
    moment1, moment2 = np.zeros(8), np.zeros(8)
    row_a = sum_a = None
    for role, frames in enumerate(roles):
        for frame in frames:
            raw = p.read_normal_record(records[frame])
            keep = np.flatnonzero(frame_ids == frame)
            idx = np.searchsorted(raw["slots"], slots[keep])
            if not np.array_equal(raw["slots"][idx], slots[keep]) or not raw["normal"][idx].all():
                raise ValueError("Original source return identity changed")
            if role == 0:
                obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
                native = obs.features
            else:
                sample = p.to_device(p.voxelize(raw["xyzi"]), "cuda")
                native = host.backbone_features(sample)
            feat = torch.nn.functional.normalize(native, dim=1).cpu().numpy()
            if sum_a is None:
                row_a = np.empty((len(slots), feat.shape[1]), dtype=np.float32)
                sum_a = np.zeros((len(classes), feat.shape[1]))
            row_a[keep] = feat[idx]
            if role:
                continue
            _, _, joint = train.full_compatibility_inputs(model, obs, context=False)
            ids = model.joint_memory(joint)[1].cpu().numpy()
            g = train.measured_support(obs.xyz)
            if not np.array_equal(ids[idx], stored_ids[keep]) or not np.array_equal(g[idx], stored_g[keep]):
                raise ValueError("Enrollment identity or geometry mismatch with original cohort")
            eligible = raw["normal"]
            points = np.flatnonzero(eligible)
            support = ids[points]
            # Each observed return enrolls once into each of four different inherited identities.
            counts = csr_matrix((np.ones(support.size, dtype=np.float64),
                                 (support.ravel(), np.repeat(np.arange(len(points)), 4))),
                                shape=(len(classes), len(points)))
            mass += np.bincount(support.ravel(), minlength=len(mass))
            sum_a += counts @ feat[points]
            geom = g[points].astype(np.float64)
            sum_g += counts @ geom
            moment1 += geom.sum(0)
            moment2 += np.square(geom).sum(0)
            lbl = tail.mapped(raw)[points]
            valid = lbl >= 0
            np.add.at(classes, (support[valid].ravel(), np.repeat(lbl[valid], 4)), 1)
        print(f"role={role} source_frames={len(frames)} elapsed={time.perf_counter()-start:.1f}",flush=True)
    if not np.array_equal(classes, target_counts) or np.any(mass == 0):
        raise ValueError("The normal reference inventory disagrees with enrollment")
    mean_a, mean_g = sum_a/mass[:, None], sum_g/mass[:, None]
    total = mass.sum()//4
    sd_g = np.sqrt(moment2/total - np.square(moment1/total))
    if (sd_g <= 0).any() or (np.linalg.norm(mean_a, axis=1) == 0).any():
        raise ValueError("Degenerate bank scale")
    np.savez(out/"sources.npz", frame=frame_ids, slot=slots, appearance=row_a, a=mean_a, g=mean_g,
             sd_g=sd_g, mass=mass)
    p.write_json(out/"collection.json", dict(checkpoint=manifest["checkpoint"], n_enrolled=int(total),
                 n_identities=len(mass), min_enrolled=int(mass.min()), max_enrolled=int(mass.max()),
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(), seconds=time.perf_counter()-start,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))



ROUTES = ("joint", "appearance", "geometry", "complementary")


def complementary_ids(appearance_two, geometry_four):
    keep = ~(geometry_four[:, :, None] == appearance_two[:, None, :]).any(2)
    new_geometry = geometry_four[keep & (keep.cumsum(1) <= 2)].reshape(-1, 2)
    return np.concatenate((appearance_two, new_geometry), 1)


def shortlist(data, source):
    """Common 512-ID bank. Fixed tie order, four IDs, absolute chord and standardized physical RMS."""
    a = source["appearance"]
    a_center = source["a"]
    a_center = a_center / np.linalg.norm(a_center, axis=1, keepdims=True)
    g = data["measured"].astype(np.float64) / source["sd_g"]
    g_center = source["g"] / source["sd_g"]
    n = len(a)
    ids = np.empty((n, len(ROUTES), 4), dtype=np.int16)
    distance = np.empty((*ids.shape, 2), dtype=np.float32)
    for start in range(0, n, 512):
        sl = slice(start, min(n, start+512))
        da = cdist(a[sl], a_center)
        dg = cdist(g[sl], g_center)/np.sqrt(g.shape[1])
        ak = np.argsort(da, axis=1, kind="stable")[:, :4]
        gk = np.argsort(dg, axis=1, kind="stable")[:, :4]
        both = complementary_ids(ak[:, :2], gk)
        bank_ids = np.stack((data["ids"][sl], ak, gk, both), 1)
        row = np.arange(len(da))[:, None, None]
        ids[sl] = bank_ids
        distance[sl] = np.stack((da[row, bank_ids], dg[row, bank_ids]), -1)
    if (np.diff(np.sort(ids, axis=2), axis=2) <= 0).any() or not np.isfinite(distance).all():
        raise ValueError("Every route needs four different finite candidates")
    return ids, distance


def fit_router(distance, target, weights):
    """A shared two-distance categorical mixture fit; all four routes have equal design weight."""
    weights = np.broadcast_to((weights/weights.sum())[:, None]/len(ROUTES), target.shape[:2])
    d = np.square(distance.astype(np.float64))

    def objective(coef):
        route = softmax(-(d @ coef), axis=2)
        mix = (route*target).sum(2)
        posterior = route * target / mix[:, :, None]
        value = np.sum(weights * -np.log(mix)) + 0.0001 * (coef @ coef)
        grad = np.einsum("nr,nrk,nrkc->c", weights, posterior-route, d) + 0.0002*coef
        return value, grad
    fit = minimize(objective, np.ones(2), jac=True, method="L-BFGS-B", bounds=[(0,None)]*2,
                   options=dict(ftol=1.e-13, gtol=1.e-8, maxiter=100))
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Router optimization failed: {fit.message}")
    return fit.x, int(fit.nit)


def compare(cohort, out):
    start = time.perf_counter()
    keys = ("frame", "slot", "split", "ids", "measured", "label", "semantic", "ordinary", "ordinary_weight",
            "peer_label", "peer_valid", "peer_measured", "wrong", "high", "active", "boundary")
    with np.load(cohort/"cohort.npz") as archive:
        d = {k:archive[k] for k in keys}
        counts, global_counts = archive["enroll_class_counts"], archive["enroll_global_class_counts"]
        # The complete union inclusion design also uses flags outside the reported strata.
        d.update({k: archive[k] for k in tail.STRATA if k not in d})
    with np.load(out/"sources.npz") as archive:
        src = {k:archive[k] for k in archive.files}
    if any(not np.array_equal(src[k], d[k]) for k in ("slot", "frame")):
        raise ValueError("Feature cache and cohort identity mismatch")
    frames = json.loads((cohort/"cohort.json").read_text())["frames"]
    pi = tail.inclusion_probability(d, frames)
    prof = train.enrolled_class_profiles(counts, global_counts).numpy().astype(np.float64)
    ids, distance = shortlist(d, src)
    np.savez_compressed(out/"candidates.npz", frame=d["frame"], slot=d["slot"], routes=ROUTES,
                        ids=ids, absolute_distance=distance)
    label = d["label"]
    fit = (d["split"] == 1) & d["ordinary"] & (label >= 0) & (global_counts[label] > 0)
    target = prof[ids[fit], label[fit, None, None]]
    coef, iterations = fit_router(distance[fit], target, d["ordinary_weight"][fit])

    held = d["split"] == 2
    hids = ids[held]
    routing = softmax(-(np.square(distance[held].astype(np.float64)) @ coef), axis=2)
    pred = np.einsum("nrk,nrkc->nrc", routing, prof[hids])
    peer = d["peer_label"][held]
    y = label[held]
    blocks = (d["frame"][held]-219)//20
    if not np.array_equal(np.unique(blocks), np.arange(5)) or not np.allclose(pred.sum(2), 1., atol=1.e-6):
        raise ValueError("Held population or categorical readout changed")
    regions = dict(ordinary=d["ordinary"][held], host_error=d["wrong"][held],
                   host_correct=(y == d["semantic"][held]), high=d["high"][held],
                   active=d["active"][held], active_high=d["active"][held] & d["high"][held],
                   boundary=d["boundary"][held],
                   ordinary_no_historical_partner=d["ordinary"][held] & ~np.isin(d["frame"][held], (219, 289, 309)))
    results = {}
    for name, region in regions.items():
        weights = d["ordinary_weight"][held] if name.startswith("ordinary") else 1/pi[held]
        summary = {}
        def record(metric, value, valid):
            v = np.broadcast_to(value, (len(y), len(ROUTES)))
            mask = region & valid
            if not mask.any():
                summary[metric] = dict(rows=0)
                return
            stat = summarize(v, weights, blocks, mask)
            reference = summarize(np.broadcast_to(v[:, :1], v.shape), weights, blocks, mask)
            summary[metric] = dict(rows=stat["rows"], estimated_population=float(sum(stat["block_mass"])),
                                   block_rows=stat["block_rows"], mean=stat["mean"],
                                   vs_joint=contrast(stat, reference))
        for target_name, lbl in (("center",y), ("peer",peer)):
            present = lbl >= 0
            true_prob = np.take_along_axis(pred, lbl.clip(0)[:, None, None], axis=2)[:, :, 0]
            best = prof[hids, lbl[:, None, None]].max(2)
            oracle = prof.max(0)[lbl, None]
            for which, flag in (("all", present), ("enrolled", present & (global_counts[lbl] > 0))):
                record(f"{target_name}_{which}_nll", -np.log(true_prob), flag)
                record(f"{target_name}_{which}_oracle_nll", -np.log(best), flag)
                record(f"{target_name}_{which}_bank_oracle_nll", -np.log(oracle), flag)
            record(f"{target_name}_accuracy", pred.argmax(2) == lbl[:, None], present)
        # The peer descriptor is measured on the complete registered previous scan.
        means = src["g"][hids]
        witness = d["peer_measured"][held]
        diff = (np.einsum("nrk,nrkc->nrc", routing, means) - witness[:, None])/src["sd_g"]
        valid = d["peer_valid"][held]
        record("physical_mse", np.square(diff).mean(2), valid)
        resid = (means - witness[:, None, None])/src["sd_g"]
        record("physical_oracle_mse", np.square(resid).mean(3).min(2), valid)
        persistence = (d["measured"][held] - witness)/src["sd_g"]
        record("physical_persistence_mse", np.square(persistence).mean(1, keepdims=True), valid)
        record("native_identity_overlap", (hids[:, :, :, None] == hids[:, 0, :][:, None, None, :]).any(3).sum(2), np.ones(len(y), bool))
        record("mean_absolute_appearance_distance", distance[held, :, :, 0].mean(2), np.ones(len(y), bool))
        record("mean_absolute_geometry_distance", distance[held, :, :, 1].mean(2), np.ones(len(y), bool))
        results[name] = summary
    p.write_json(out/"comparison.json", dict(routes=ROUTES, fit_rows=int(fit.sum()), fit_scans=int(np.unique(d["frame"][fit]).size),
                 fit_excluded_unsupported=int(((d["split"] == 1) & d["ordinary"] & (label >= 0) & (global_counts[label] == 0)).sum()),
                 distance_columns=["appearance_chord", "geometry_standardized_rms"], router_coefficients=coef.tolist(),
                 router_iterations=iterations, held=results, seconds=time.perf_counter()-start,
                 peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))



def replace_geometry(cohort, out):
    """Post hoc spatially separated donor control for the observed mixed-list oracle advantage."""
    start = time.perf_counter()
    with np.load(cohort/"cohort.npz") as z:
        held = z["split"] == 2
        d = {k:z[k][held] for k in ("slot", "frame", "range", "ordinary", "ordinary_weight", "measured",
                                       "label", *tail.STRATA)}
        profiles = train.enrolled_class_profiles(z["enroll_class_counts"], z["enroll_global_class_counts"]).numpy()
    manifest = json.loads((cohort/"cohort.json").read_text())
    design = [v for v in manifest["frames"] if v["split"] == 2]
    prob = tail.inclusion_probability(d, design)
    with np.load(out/"candidates.npz") as z:
        if not np.array_equal(z["frame"][held], d["frame"]) or not np.array_equal(z["slot"][held], d["slot"]):
            raise ValueError("Donor sources and candidate identities are not aligned")
        cids = z["ids"][held]
        real_dist = z["absolute_distance"][held, 3]
    with np.load(out/"sources.npz") as z:
        feature, centers = z["appearance"][held], z["a"]
        centers = centers / np.linalg.norm(centers, axis=1, keepdims=True)
        scales, geometry = z["sd_g"], z["g"]
    coef = json.loads((out/"comparison.json").read_text())["router_coefficients"]
    _, records = tail.frames()
    frame, label = d["frame"], d["label"]
    donors = np.full((len(frame), 8), -1, dtype=np.int32)
    # Exactly match a five-metre range band and a fine-cell occupancy band.
    cells = np.rint(np.expm1(d["measured"][:,0]))
    groups = np.searchsorted([4,16], cells, side="right")
    bands = np.floor(d["range"]/5)
    for f in np.unique(frame):
        raw = p.read_normal_record(records[int(f)])
        query = np.flatnonzero(frame == f)
        pool = query[d["ordinary"][query]]
        slot = np.searchsorted(raw["slots"], d["slot"][query])
        if not np.array_equal(raw["slots"][slot], d["slot"][query]):
            raise ValueError("Donor original-point slot mismatch")
        xyz = raw["xyzi"][slot,:3]
        separation = cdist(xyz, xyz[d["ordinary"][query]])
        legal = ((separation >= 3) & (bands[query,None] == bands[pool])
                 & (groups[query,None] == groups[pool]))
        rng = np.random.default_rng([206,int(f),8503])
        for i, mask in zip(query, legal):
            available = pool[mask]
            if len(available):
                donors[i] = rng.choice(available, size=donors.shape[1], replace=len(available)<donors.shape[1])
    good = donors[:,0] >= 0
    safe = np.maximum(donors, 0)
    gi, ai = cids[:,2], cids[:,1,:2]

    def losses(ids, dist):
        law = profiles[ids, label[:,None]]
        w = softmax(-(np.square(dist.astype(np.float64)) @ coef), axis=1)
        return np.column_stack((-np.log((w*law).sum(1)), -np.log(law.max(1))))
    actual = losses(cids[:,3], real_dist)
    shuffled = np.zeros_like(actual)
    for column in safe.T:
        ids = complementary_ids(ai, gi[column])
        da = np.linalg.norm(feature[:,None] - centers[ids], axis=2)
        dg = np.sqrt(np.square((d["measured"][:,None] - geometry[ids])/scales).mean(2))
        shuffled += losses(ids, np.stack((da,dg),2)) / safe.shape[1]
    regions = dict(ordinary=d["ordinary"], host_error=d["wrong"], high=d["high"], active=d["active"])
    report = {}
    for name,region in regions.items():
        valid = region & (label >= 0)
        weights = d["ordinary_weight"] if name == "ordinary" else 1/prob
        block = (frame-219)//20
        actual_stat = summarize(actual, weights, block, valid & good)
        donor_stat = summarize(shuffled, weights, block, valid & good)
        report[name] = dict(mapped=int(valid.sum()), matched=int((valid&good).sum()),
                            real=actual_stat["mean"], donor=donor_stat["mean"],
                            real_minus_donor=contrast(actual_stat,donor_stat))
    p.write_json(out/"donor.json", dict(donors=donors.shape[1], columns=["deployed_nll","four_oracle_nll"],
                                        seconds=time.perf_counter()-start, results=report))


def ambiguity_panel(cohort, out):
    """Test the existing source-only uncertainty flag with the fixed, previously fitted router."""
    with np.load(cohort/"cohort.npz") as archive:
        held = archive["split"] == 2
        data = {k: archive[k][held] for k in ("frame", "slot", "label", *tail.STRATA)}
        profiles = train.enrolled_class_profiles(
            archive["enroll_class_counts"], archive["enroll_global_class_counts"]).numpy()
        actual_flag = archive["host_prob"][held].max(1) < .75
        if not np.array_equal(actual_flag, data["ambiguous"]):
            raise ValueError("Stored ambiguity flag differs from the source-only rule")
    with np.load(out/"candidates.npz") as candidates:
        if any(not np.array_equal(candidates[k][held], data[k]) for k in ("frame", "slot")):
            raise ValueError("Cached candidate identities do not match the probe panel")
        indices = [list(candidates["routes"]).index(k) for k in ("joint", "complementary")]
        ids = candidates["ids"][held][:, indices]
        distance = candidates["absolute_distance"][held][:, indices].astype(np.float64)
    coefficients = json.loads((out/"comparison.json").read_text())["router_coefficients"]
    route = softmax(-(distance**2 @ coefficients), axis=2)
    law = profiles[ids, data["label"][:, None, None]]
    joint, mixed = -np.log((route * law).sum(2)).T
    gated = np.where(actual_flag, mixed, joint)
    frames = json.loads((cohort/"cohort.json").read_text())["frames"]
    weights = 1 / tail.inclusion_probability(data, [f for f in frames if f["split"] == 2])
    blocks = (data["frame"] - 219) // 20
    mapped = data["label"] >= 0
    report = {}
    for name, mask in (("ambiguous", mapped & actual_flag), ("all_mapped", mapped)):
        base = summarize(joint[:, None], weights, blocks, mask)
        switched = summarize(gated[:, None], weights, blocks, mask)
        report[name] = dict(rows=base["rows"], weighted_points=sum(base["block_mass"]),
                            block_rows=base["block_rows"], joint=base["mean"][0],
                            gated=switched["mean"][0], change=contrast(switched, base))
    p.write_json(out/"ambiguity.json", report)


def within_four(cohort, out):
    """Can source-only physical proximity pick one of the four fixed identities on an independent patch?"""
    meta = json.loads((cohort / "cohort.json").read_text())
    bank = json.loads((out / "collection.json").read_text())
    if meta["checkpoint"] != bank["checkpoint"] or bank["checkpoint"] != p.digest(tail.ANCHOR):
        raise ValueError("The cohort and physical prototypes must share their original retrieval mechanism")
    with np.load(cohort / "cohort.npz") as z:
        held = z["split"] == 2
        fields = ("frame", "ids", "measured", "peer_measured", "peer_valid", "peer_label", "attention",
                  "ordinary", "ordinary_weight", *tail.STRATA)
        d = {key: z[key][held] for key in fields}
        counts = z["enroll_global_class_counts"]
        profiles = train.enrolled_class_profiles(z["enroll_class_counts"], counts).numpy()
    with np.load(out / "sources.npz") as z:
        means, scale = z["g"][d["ids"]], z["sd_g"]
        if len(z["g"]) != len(profiles) or z["mass"].sum() != bank["n_enrolled"] * 4:
            raise ValueError("Geometry and class banks must use the same four-seat enrollment")
    # Scores below describe drawing a single identity. This makes the physical and
    # semantic comparisons well-defined for a tie, a soft route or a unique winner.
    def error_to(measurement):
        return np.square((means - measurement[:, None]) / scale).mean(2)

    distance = error_to(d["measured"])
    selected = (distance == distance.min(1, keepdims=True)).astype(float)
    selected /= selected.sum(1, keepdims=True)
    remaining = (1 - selected) / 3
    route = d["attention"].astype(float)
    route /= route.sum(1, keepdims=True)
    weights = np.stack((selected, remaining, route), axis=1)
    peer = error_to(d["peer_measured"])
    persistence = np.square((d["measured"] - d["peer_measured"]) / scale).mean(1)
    physical = np.column_stack((np.einsum("nrk,nk->nr", weights, peer), peer.min(1), persistence))
    labels = d["peer_label"]
    nll = -np.log(profiles[d["ids"], labels.clip(min=0)[:, None]].astype(float))
    semantic = np.einsum("nrk,nk->nr", weights, nll)
    frames = [r for r in meta["frames"] if r["split"] == 2]
    union_weight = 1 / tail.inclusion_probability(d, frames)
    source_frames, blocks = np.unique(d["frame"], return_inverse=True)
    if source_frames.tolist() == list(range(219, 310, 10)):
        blocks //= 2
    elif source_frames.tolist() != [319, 329, 339, 349]:
        raise ValueError("Unexpected held temporal population")
    n_blocks = int(blocks.max() + 1)
    report = {}
    for group in ("ordinary", "ambiguous", "active"):
        w = d["ordinary_weight"] if group == "ordinary" else union_weight
        mask = d[group] & d["peer_valid"]
        results = {}
        for name, values, valid in (("geometry", physical, mask), ("semantic", semantic, mask & (labels >= 0)),
                                   ("enrolled_semantic", semantic, mask & (labels >= 0) & (counts[labels.clip(min=0)] > 0))):
            stat = summarize(values, w, blocks, valid, n_blocks)
            if stat["rows"]:
                left = summarize(values[:, :1], w, blocks, valid, n_blocks)
                right = summarize(values[:, 1:2], w, blocks, valid, n_blocks)
                stat["selected_minus_remaining"] = contrast(left, right)
            results[name] = stat
        report[group] = results
    output = cohort / "within-four.json"
    if output.exists():
        raise FileExistsError(output)
    p.write_json(output, dict(groups=report, source_frames=source_frames.tolist(),
                              columns=["source_nearest", "other_three", "fixed_route"],
                              extra_geometry_columns=["peer_oracle", "source_persistence"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "compare", "donor", "ambiguity", "within-four"])
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.stage == "collect":
        collect(args.cohort, args.output)
    else:
        with threadpool_limits(limits=4):
            stages = {"compare": compare, "donor": replace_geometry, "ambiguity": ambiguity_panel, "within-four": within_four}
            stages[args.stage](args.cohort, args.output)
