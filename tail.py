"""Measure the normal verification tail on disjoint sequence-206 training and probe blocks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

import prepare as p
import train

ANCHOR = p.ROOT / "assets/runs/compatibility-anchored/model.pt"
STRATA = ("active", "boundary", "high", "discordant", "sparse", "rough", "ambiguous", "rare", "wrong")
LIMITS = (384, 192, 256, 128, 96, 96, 96, 96, 96)


def frames():
    fit, probe, _ = p.normal_populations()
    enroll, _, optim = (dict(x) for x in train.normal_fit_groups(fit))
    registration = [i for i in enroll if i < 210 and i % 10 in (2, 4, 6, 8)]
    training = [i for i in optim if i < 210 and i % 10 in (3, 6)]
    held = list(range(219, 310, 10))
    if not set(held).issubset(dict(probe)) or set(training) & set(registration):
        raise ValueError("Normal roles changed")
    return (registration, training, held), dict(fit + probe)


def mapped(raw):
    return np.where(raw["allowed"].any(1), raw["allowed"].argmax(1), -1)


def world(raw):
    return raw["xyzi"][:, :3] @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]


def patch_agreement(a, b, ta, tb, ia, ib):
    """Bidirectional coverage of actual 12-return patches in common world coordinates."""
    ad, ai = ta.query(a[ia], k=12, workers=2)
    bd, bi = tb.query(b[ib], k=12, workers=2)
    am, bm = ad <= .5, bd <= .5
    separation = np.linalg.norm(a[ai, None, :] - b[bi][:, None], axis=3)
    a_supported = (separation <= .12) & bm[:, None, :]
    b_supported = (separation <= .12) & am[:, :, None]
    ac, bc = am.sum(1), bm.sum(1)
    return ((ac >= 6) & (bc >= 6) & (3*(a_supported.any(2) & am).sum(1) >= 2*ac)
            & (3*(b_supported.any(1) & bm).sum(1) >= 2*bc))


def patch_witness(raw, second, third, rows):
    """A three-scan reciprocal point triangle and two overlapping patches, without class or plane tests."""
    a, b, c = [world(r) for r in (raw, second, third)]
    ta, tb, tc = [cKDTree(points) for points in (a, b, c)]
    db, ib = tb.query(a[rows], workers=2)
    dc, ic = tc.query(a[rows], workers=2)
    dbc, ibc = tc.query(b[ib], workers=2)
    _, iba = ta.query(b[ib], workers=2)
    _, ica = ta.query(c[ic], workers=2)
    _, icb = tb.query(c[ic], workers=2)
    good = ((db <= .15) & (dc <= .15) & (dbc <= .15) & (iba == rows) & (ica == rows)
            & (icb == ib) & (ibc == ic) & second["normal"][ib] & third["normal"][ic])
    selected = np.flatnonzero(good)
    if len(selected):
        first_check = patch_agreement(a, b, ta, tb, rows[selected], ib[selected])
        third_check = patch_agreement(a, c, ta, tc, rows[selected], ic[selected])
        good[selected] = first_check & third_check
    measured = np.zeros((len(rows), 8), dtype=np.float32)
    measured[good] = train.measured_support(second["xyzi"][:, :3])[ib[good]]
    return dict(peer_valid=good, peer_measured=measured,
                peer_label=np.where(good, mapped(second)[ib], -1).astype(np.int16),
                peer_slot=np.where(good, second["slots"][ib], -1).astype(np.int32),
                third_slot=np.where(good, third["slots"][ic], -1).astype(np.int32))


def capture(model, obs):
    blocks, parts, evidence = [], {}, {}

    def verifier_output(module, inputs, output):
        blocks.append(output)

    with model.shortlist.verifier.register_forward_hook(verifier_output):
        pred = model.predict(obs, evidence=evidence, decomposition=parts)
    pair = evidence["compatibility"]
    raw = torch.cat(blocks)
    joint = model.shortlist
    margin = (raw-joint.offset)/joint.width
    zeros = torch.zeros_like(margin)
    z = torch.stack((zeros, zeros, zeros, zeros, margin, zeros), 1)
    shift = joint.readout.output(joint.readout.features(z))[:, 2, 2]
    preclip = margin + shift
    term = parts["local_terms"][:, 2]
    if (model.extension_readout.mix[2].clamp(0, 1) != 0
            or not torch.allclose(preclip.clamp(0, 1), term, atol=1.e-6, rtol=0)):
        raise ValueError("Pre-clipping coordinate does not reproduce the active calibrated term")
    x = torch.cat((evidence["reference_context"], evidence["physical"], evidence["range"][:, None],
                   pair["distance"]), 1)
    return dict(x=x, ids=evidence["reference_ids"], host_prob=pred["logits"].softmax(1), semantic=pred["semantic"],
                score=pred["score"], term=term, preclip=preclip, A=evidence["A"], G=evidence["G"],
                range=evidence["range"], context=evidence["reference_context"], physical=evidence["physical"],
                **{k: pair[k] for k in ("distance", "query", "keys", "measured", "neighborhood", "surprise",
                                         "attention", "physical_prior")})


def sample_frame(raw, arrays, split, frame, enrollment):
    eligible = raw["normal"]
    labels = mapped(raw)
    host = arrays["semantic"].cpu().numpy()
    score, term, margin, a, g = (arrays[k].cpu().numpy() for k in ("score", "term", "preclip", "A", "G"))
    probs = arrays["host_prob"].cpu().numpy()
    physical = arrays["measured"].cpu().numpy()
    q = lambda x, level: np.quantile(x[eligible], level, method="higher")
    ah, gh = q(a,.95), q(g,.95)
    discrepancy = ((a >= ah) & (g < q(g,.5))) | ((g >= gh) & (a < q(a,.5)))
    signed = labels >= 0
    # Define rarity from true enrollment class frequency, then address the frozen host's
    # predicted rare class. Analyze true rare-class and host-error coverage separately.
    rare_lookup = enrollment < .01 * enrollment.sum()
    flags = dict(active=term > 0, boundary=(margin >= -.1) & (margin <= 0),
                 high=score >= q(score,.99), discordant=discrepancy, sparse=physical[:,0] <= np.log(3)+1.e-6,
                 rough=physical[:,7] >= q(physical[:,7],.95), ambiguous=probs.max(1)<.75,
                 rare=rare_lookup[host], wrong=signed & (host != labels))
    rng = np.random.default_rng([206, frame, 4191])
    rng_rows = np.flatnonzero(eligible)
    ordinary = np.zeros(len(eligible), bool)
    ordinary[rng.choice(rng_rows, size=min(1024,len(rng_rows)), replace=False)] = True
    keep = ordinary.copy()
    sizes = []
    for flag, cap in zip(STRATA, LIMITS):
        pool = np.flatnonzero(eligible & flags[flag])
        sizes.append(len(pool))
        if split and len(pool):
            keep[rng.choice(pool, min(cap, len(pool)), replace=False)] = True
    rows = np.flatnonzero(keep)
    summary = dict(frame=frame, eligible=int(len(rng_rows)), ordinary=int(ordinary.sum()), selected=len(rows),
                   strata=dict(zip(STRATA, sizes)), high_active=int((eligible & flags["active"] & flags["high"]).sum()),
                   mapped=int((signed & eligible).sum()), rare_gt=int((signed & eligible & rare_lookup[labels]).sum()),
                   score_q99=float(q(score,.99)))
    data = {k:v[rows].cpu().numpy() for k,v in arrays.items()}
    for k in ("label", "semantic"):
        data[k] = (labels[rows] if k == "label" else data[k]).astype(np.int16)
    data.update(ordinary=ordinary[rows], ordinary_weight=np.full(len(rows), len(rng_rows)/ordinary.sum()),
                split=np.full(len(rows),split,np.int8), frame=np.full(len(rows),frame,np.int16),
                slot=raw["slots"][rows].astype(np.int32), **{k:v[rows] for k,v in flags.items()})
    return rows, data, summary


def inclusion_probability(data, frame_report):
    """Exact union inclusion for independent fixed-size draws within overlapping strata."""
    result = np.zeros(len(data["frame"]))
    for record in frame_report:
        take = data["frame"] == record["frame"]
        miss = np.full(take.sum(), 1-record["ordinary"]/record["eligible"])
        if record["split"]:
            for flag, cap in zip(STRATA, LIMITS):
                count = record["strata"][flag]
                if count:
                    miss[data[flag][take]] *= 1-min(cap, count)/count
        result[take] = 1-miss
    if np.any(result <= 0):
        raise ValueError("Every row requires positive inclusion")
    return result


def geometrical_checks(data, records, frames):
    """Assess whether an already corroborated patch also passes planar and ambiguity checks."""
    from witness import witness_planes

    size = len(data["frame"])
    confident, plane = np.zeros(size, bool), np.zeros(size, bool)
    for frame in frames:
        take = np.flatnonzero((data["frame"] == frame) & data["peer_valid"])
        if not len(take):
            continue
        raw = [p.read_normal_record(records[frame-j]) for j in range(3)]
        coords = [world(r) for r in raw]
        trees = [cKDTree(x) for x in coords]
        slots = [data[k][take] for k in ("slot", "peer_slot", "third_slot")]
        src = [np.searchsorted(r["slots"], ids) for r, ids in zip(raw, slots)]
        if not all(np.array_equal(r["slots"][i], ids) for r,i,ids in zip(raw,src,slots)):
            raise ValueError("Registered raw slots lost")
        normals, flags = zip(*(witness_planes(x, tree, rows) for x,tree,rows in zip(coords,trees,src)))
        old_plane = flags[0] & flags[1] & flags[2]
        ratio = np.ones(len(take), bool)
        for a,b in ((0,1),(1,2),(0,2)):
            for i,j in ((a,b),(b,a)):
                dist, ids = trees[j].query(coords[i][src[i]], k=2, workers=2)
                ratio &= (dist[:,0] < .8*dist[:,1]) & (ids[:,0] == src[j])
            delta = coords[a][src[a]]-coords[b][src[b]]
            old_plane &= ((np.abs((normals[a]*normals[b]).sum(1)) >= .95)
                          & (np.abs((delta*normals[a]).sum(1)) <= .035)
                          & (np.abs((delta*normals[b]).sum(1)) <= .035))
        confident[take], plane[take] = ratio, old_plane
    return confident, plane


def boundary_visibility(data, records, held):
    """Separate an annotated semantic boundary and earlier foreground coverage from sparse/rough geometry."""
    masks = {k:np.zeros(len(data["frame"]),bool) for k in ("boundary_testable","class_boundary","ray_testable","foreground","narrow_testable","narrow_foreground")}
    population = {k:0 for k in masks}
    for f in held:
        raw, prev = p.read_normal_record(records[f]), p.read_normal_record(records[f-1])
        xyz = raw["xyzi"][:, :3]
        labels = mapped(raw)
        neighbors, distance = train.other_neighbors(xyz, 8)
        usable = (distance <= .5) & (labels[neighbors] >= 0)
        can_label = (labels >= 0) & (usable.sum(1) >= 3)
        class_edge = can_label & (((labels[neighbors] != labels[:,None]) & usable).sum(1) >= 2)
        previous_xyz = prev["xyzi"][:, :3].astype(np.float64)
        projected = (world(raw)-prev["pose"][:3,3]) @ prev["pose"][:3,:3]
        expected = np.linalg.norm(projected,axis=1)
        measured = np.linalg.norm(previous_xyz,axis=1)
        rays = previous_xyz/measured[:,None]
        direction = projected/expected[:,None].clip(min=1.e-8)
        dist, near = cKDTree(rays).query(direction,k=8,workers=2)
        # A narrow three-ray test has extremely limited angular coverage at the actual
        # beam spacing. Retain its denominator. The eight-ray test also requires the
        # measured rays to surround the projection in the local tangent plane.
        narrow = (dist[:,2] <= 2*np.sin(np.deg2rad(.2)/2)) & (expected > 0)
        narrow_front = narrow & (measured[near[:,:3]] < expected[:,None]-.5).all(1)
        horizontal = np.stack((-direction[:,1],direction[:,0],np.zeros(len(direction))),axis=1)
        horizontal /= np.linalg.norm(horizontal,axis=1)[:,None].clip(min=1.e-10)
        vertical = np.cross(direction,horizontal)
        atan = np.arctan2(np.einsum("nij,nj->ni",rays[near],vertical),
                          np.einsum("nij,nj->ni",rays[near],horizontal))
        angles = np.sort(atan,axis=1)
        gaps = np.diff(angles,axis=1).max(1)
        surrounded = np.maximum(gaps,angles[:,0]+2*np.pi-angles[:,-1]) < np.pi
        testable = (dist[:,-1] <= 2*np.sin(np.deg2rad(.60)/2)) & surrounded & (expected > 0)
        range8 = measured[near]
        in_front = testable & (range8 < expected[:,None]-.5).all(1) & (np.ptp(range8,axis=1)<=.5)
        arrays = dict(boundary_testable=can_label,class_boundary=class_edge,ray_testable=testable,
                      foreground=in_front,narrow_testable=narrow,narrow_foreground=narrow_front)
        take = np.flatnonzero(data["frame"] == f)
        rows = np.searchsorted(raw["slots"],data["slot"][take])
        if not np.array_equal(raw["slots"][rows],data["slot"][take]):
            raise ValueError("Held range projection lost source slots")
        for k,mask in arrays.items():
            population[k] += int((mask & raw["normal"]).sum())
            masks[k][take] = mask[rows]
    return masks,population


def summarize(path):
    with np.load(path/"cohort.npz") as archive:
        needed = (*STRATA, "label","semantic","peer_label","peer_valid","split","frame","slot","peer_slot",
                  "third_slot","ordinary","physical_prior")
        data = {k:archive[k] for k in needed}
        enrollment = archive["enroll_global_class_counts"]
    frame_report = json.loads((path/"cohort.json").read_text())["frames"]
    groups, records = frames()
    prob = inclusion_probability(data, frame_report)
    conf, plane = geometrical_checks(data, records, groups[2])
    visibility,population_visibility = boundary_visibility(data, records, groups[2])
    same = data["label"] == data["peer_label"]
    mapped_both = (data["label"] >= 0) & (data["peer_label"] >= 0)
    rare = enrollment < .01*enrollment.sum()
    data["rare_truth"] = (data["label"] >= 0) & rare[data["label"]]
    data["high_and_active"] = data["high"] & data["active"]
    data["missed_rare_truth"] = data["rare_truth"] & ~data["rare"]
    details = []
    for split in (1, 2):
        summary = [r for r in frame_report if r["split"] == split]
        strata = {}
        for flag in ("ordinary",*STRATA,"high_and_active","rare_truth"):
            rows = (data["split"] == split) & data[flag]
            paired = rows & data["peer_valid"]
            both = paired & mapped_both
            key = flag if flag in STRATA else ({"high_and_active":"high_active","rare_truth":"rare_gt","ordinary":"eligible"}[flag])
            count = sum(r["strata"][key] if key in STRATA else r[key] for r in summary)
            # The ordinary probability sample is its own design, whereas other flags use
            # the union estimator, including when the 'ordinary' draw also contributed.
            weights = (np.array([next(x["eligible"]/x["ordinary"] for x in summary if x["frame"]==f)
                                 for f in data["frame"][rows]]) if flag=="ordinary" else 1/prob[rows])
            verified = data["peer_valid"][rows]
            strata[flag] = dict(population=int(count),observed=int(rows.sum()),paired=int(paired.sum()),
                ordinary_design_or_union_weighted_pair_fraction=(float(np.average(verified,weights=weights))
                                                                 if len(verified) else None),
                mapped=int((rows & (data["label"]>=0)).sum()), actual_rare=int((rows & data["rare_truth"]).sum()),
                actual_rare_outside_host_rare=int((rows & data["missed_rare_truth"]).sum()),
                actual_rare_host_wrong=int((rows & data["rare_truth"] & data["wrong"]).sum()), mapped_pairs=int(both.sum()),
                same_label=int((both & same).sum()), peer_supported_host_error=int((both & same & data["wrong"]).sum()))
            if split==2:
                strata[flag].update(unambiguous=int((paired & conf).sum()),
                    unambiguous_not_planar=int((paired & conf & ~plane).sum()),
                    unambiguous_mapped_pairs=int((both & conf).sum()),
                    unambiguous_same_label=int((both & conf & same).sum()),
                    **{key:int((rows & values).sum()) for key,values in visibility.items()},
                    foreground_with_patch=int((paired & visibility["foreground"]).sum()))
        details.append(strata)
    p.write_json(path/"summary.json",dict(fit=details[0],held=details[1],held_full_visibility=population_visibility))


@torch.inference_mode()
def collect(output, checkpoint, extend=None):
    groups, records = frames()
    p.configure_runtime()
    started = time.perf_counter()
    model, host = train.load_model(checkpoint), p.FrozenHost()
    out = Path(output)
    chunks, report = [], []
    enroll = np.zeros((512, model.classes), dtype=np.int64)
    global_counts = np.zeros(model.classes, dtype=np.int64)
    if extend is not None:
        source = json.loads((extend / "cohort.json").read_text())
        if source["checkpoint"] != p.digest(checkpoint) or list(groups) != source["eligible_role_groups"]:
            raise ValueError("Extension requires the original sampler, model and enrolled population")
        with np.load(extend / "cohort.npz") as original:
            enroll = original["enroll_class_counts"]
            global_counts = original["enroll_global_class_counts"]
        later = [i for i, _ in p.normal_populations()[1] if i > max(groups[2])]
        if later != [319, 329, 339, 349]:
            raise ValueError("The fixed four later probe frames changed")
        groups = ([], [], later)
    out.mkdir(exist_ok=False, parents=True)
    for split, group in enumerate(groups):
        for f in group:
            raw = p.read_normal_record(records[f])
            obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            arrays = capture(model, obs)
            label = mapped(raw)
            if split == 0:
                good = raw["normal"] & (label >= 0)
                ids = arrays["ids"][good].cpu().numpy()
                np.add.at(enroll, (ids.ravel(), np.repeat(label[good], 4)), 1)
                global_counts += np.bincount(label[good], minlength=model.classes)
            rows, data, stats = sample_frame(raw, arrays, split, f, global_counts)
            del arrays, obs
            if split:
                extra = patch_witness(raw, p.read_normal_record(records[f-1]), p.read_normal_record(records[f-2]), rows)
            else:
                extra = dict(peer_valid=np.zeros(len(rows),bool), peer_measured=np.zeros((len(rows),8),np.float32),
                             peer_label=np.full(len(rows),-1,np.int16), peer_slot=np.full(len(rows),-1,np.int32),
                             third_slot=np.full(len(rows),-1,np.int32))
            data.update(extra)
            stats["split"] = split
            stats["witnessed"] = int(data["peer_valid"].sum())
            chunks.append(data)
            report.append(stats)
            print(f"split={split} frame={f} selected={len(rows)} active={stats['strata']['active']} registered={stats['witnessed']}",flush=True)
    joined = {k:np.concatenate([b[k] for b in chunks]) for k in chunks[0]}
    if len(np.unique(np.column_stack((joined["frame"],joined["slot"])),axis=0)) != len(joined["slot"]):
        raise ValueError("Nonunique sampled identity")
    if len(enroll) != 512 or (enroll.sum(0) != global_counts*4).any():
        raise ValueError("Global and enrolled semantic evidence disagree")
    joined.update(enroll_class_counts=enroll, enroll_global_class_counts=global_counts)
    np.savez_compressed(out/"cohort.npz", **joined)
    p.write_json(out/"cohort.json",dict(frames=report,checkpoint=p.digest(checkpoint),
                 seconds=time.perf_counter()-started,eligible_role_groups=groups,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def label_coverage(path):
    """Audit eligible source labels by fixed role before frame 210, using no probe or calibration scans."""
    groups, _ = frames()
    fit = [(i,r) for i,r in p.normal_populations()[0] if i < 210]
    enrolled, selected = set(groups[0]), set(groups[1])
    vocabulary = [p.LABELS[k] for k in (10,11,15,18,20,30,31,32,40,44,48,49,50,51,70,71,72,80,81)]
    cohorts = {}
    for index, (name, entries) in enumerate(zip(("enrollment","scale","optimizer"),train.normal_fit_groups(fit))):
        for frame, record in entries:
            key = name if index == 1 else name + ("_used" if frame in (enrolled if index == 0 else selected) else "_remaining")
            raw = p.read_normal_record(record)
            y = mapped(raw)
            eligible = raw["normal"]
            if not np.all(eligible[y>=0]):
                raise ValueError("Unexpected mapped label outside binary normal population")
            counts = np.bincount(y[eligible & (y>=0)],minlength=len(vocabulary)).tolist()
            counts.append(int((eligible & (y<0)).sum()))
            if sum(counts) != eligible.sum():
                raise ValueError("Normal eligibility count differs from the label inventory")
            distance = np.linalg.norm(raw["xyzi"][:,:3],axis=1)
            ignored = (distance>=2.5) & (distance<=50) & ~eligible
            cohorts.setdefault(key,[]).append(dict(frame=frame,counts=counts,ignored=int(ignored.sum())))
    label_names = [*vocabulary,"unmapped-inlier"]
    result = dict(labels=label_names,cohorts={})
    for key, entries in cohorts.items():
        counts = np.asarray([x["counts"] for x in entries])
        result["cohorts"][key] = dict(counts=counts.sum(0).tolist(),frames_present=(counts>0).sum(0).tolist(),
                                     ignore_count=sum(x["ignored"] for x in entries),
                                     ignore_frames=sum(x["ignored"]>0 for x in entries),frames=entries)
    with np.load(path/"cohort.npz") as data:
        expected = data["enroll_global_class_counts"]
        if not np.array_equal(result["cohorts"]["enrollment_used"]["counts"][:-1],expected):
            raise ValueError("Eligible class counts differ from the actual enrolled profile evidence")
    if sum(len(x) for x in cohorts.values()) != len(fit) or len(fit)!=189:
        raise ValueError("Early normal fit role coverage differs from the manifest")
    p.write_json(path/"label-coverage.json",result)


@torch.inference_mode()
def readout_check(cohort_path, parent_path, candidate_path, destination, calibration_report=None):
    """Use frozen parent thresholds to count paired alarm changes on all held normal returns."""
    if destination.exists():
        raise FileExistsError(destination)
    report = json.loads((cohort_path/"cohort.json").read_text())
    if p.digest(parent_path) != report["checkpoint"]:
        raise ValueError("The cohort requires its original fixed parent")
    threshold = None
    if calibration_report is not None:
        # Only the normal sequence-201 calibration fields and checkpoint identity enter.
        cal = json.loads(calibration_report.read_text())
        if cal["checkpoint"] != report["checkpoint"] or cal["calibration"]["points"] != 2304711:
            raise ValueError("Expected the same normal-calibrated parent")
        threshold = float(cal["calibration"]["sampled_q99"])
    with np.load(cohort_path/"cohort.npz") as data:
        held = data["split"] == 2
        retained = {k:data[k][held] for k in ("frame","slot","score","term","ordinary","peer_valid")}
    p.configure_runtime()
    parent, candidate = train.load_model(parent_path), train.load_model(candidate_path)
    host = p.FrozenHost()
    groups, records = frames()
    frame_reports = []
    totals = {}

    def count(exposed, old, new):
        return {k:int(np.count_nonzero(mask & exposed)) for k,mask in
                (("eligible",np.ones(len(old),bool)),("before",old),("after",new),
                 ("entered",~old & new),("left",old & ~new))}

    started = time.perf_counter()
    for frame in groups[2]:
        raw = p.read_normal_record(records[frame])
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        old_tensors = capture(parent, obs)
        a, c, margin = (old_tensors[k].cpu().numpy() for k in ("score","term","preclip"))
        del old_tensors
        parts = {}
        pred = candidate.predict(obs, decomposition=parts)
        b, d = pred["score"].cpu().numpy(), parts["local_terms"][:,2].cpu().numpy()
        if not np.array_equal(pred["slots"],obs.ids) or not torch.equal(pred["logits"],obs.logits):
            raise ValueError("Changed native output on held normal observations")
        del pred, parts
        sampled = retained["frame"] == frame
        rows = np.searchsorted(obs.ids, retained["slot"][sampled])
        if (not np.array_equal(obs.ids[rows],retained["slot"][sampled])
                or not np.array_equal(a[rows], retained["score"][sampled])
                or not np.array_equal(c[rows], retained["term"][sampled])):
            raise ValueError("Parent replay differs from the observed normal cohort")
        eligible = raw["normal"]
        cutoff = np.quantile(a[eligible], .99, method="higher")
        active = c > 0
        high = a >= cutoff
        ordinary, witnessed = np.zeros(len(a),bool), np.zeros(len(a),bool)
        ordinary[rows] = retained["ordinary"][sampled]
        witnessed[rows] = retained["peer_valid"][sampled]
        subgroups = dict(all=eligible, ordinary=ordinary, active=active, boundary=(margin >= -.1) & (margin <= 0),
                         high=high, active_high=active & high, active_only=active & ~high, high_only=high & ~active,
                         sampled_witness=witnessed)
        outcomes = dict(verifier_active=(active,d>0), parent_frame_threshold=(a>cutoff,b>cutoff))
        if threshold is not None:
            outcomes["parent_calibration_threshold"] = (a>threshold,b>threshold)
        changes = {k:{tag:count(eligible & mask,old,new) for tag,(old,new) in outcomes.items()}
                   for k,mask in subgroups.items()}
        for k,rag in changes.items():
            for tag,entry in rag.items():
                agg = totals.setdefault(k,{}).setdefault(tag,{key:0 for key in entry})
                for key,value in entry.items():
                    agg[key] += value
        frame_reports.append(dict(frame=frame,threshold=float(cutoff),changes=changes,
                                  parent_mean=float(a[eligible].mean(dtype=np.float64)),
                                  candidate_mean=float(b[eligible].mean(dtype=np.float64))))
    p.write_json(destination,dict(parent=report["checkpoint"],candidate=p.digest(candidate_path),
                 sequence201_q99=threshold,score_tie_policy="strictly greater than frozen parent threshold",
                 totals=totals,frames=frame_reports,seconds=time.perf_counter()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--checkpoint",type=Path,default=ANCHOR)
    parser.add_argument("--summary", action="store_true", help="Measure additional cross-scan ambiguity and plane evidence on the enrolled cohort")
    parser.add_argument("--readout-check", type=Path, help="Compare a trained checkpoint to the collection parent")
    parser.add_argument("--report", type=Path, help="Fresh output path for a paired readout comparison")
    parser.add_argument("--calibration-report", type=Path, help="Optional original sequence-201 threshold and checkpoint record")
    parser.add_argument("--label-coverage", action="store_true", help="Audit the pre-210 fit-label populations")
    parser.add_argument("--extend", type=Path, help="Capture the later probe frames using the original cohort's enrollment")
    args = parser.parse_args()
    if args.extend and (args.summary or args.readout_check or args.label_coverage):
        parser.error("Extension captures a new held-only cohort")
    if args.label_coverage:
        if args.summary or args.readout_check:
            parser.error("Choose one cohort analysis")
        label_coverage(args.output)
    elif args.readout_check:
        if args.report is None or args.summary:
            parser.error("Readout comparison requires --report and is separate from cohort summary")
        readout_check(args.output,args.checkpoint,args.readout_check,args.report,args.calibration_report)
    elif args.summary:
        summarize(args.output)
    else:
        collect(args.output,args.checkpoint,args.extend)
