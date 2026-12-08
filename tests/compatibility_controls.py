"""Matched, normal-only tests of real key identities and structured physical coefficients."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train
import witness


def next_scan_classes(arrays):
    fit, probe, _ = p.normal_populations()
    records = dict(fit + probe)
    labels = np.full(len(arrays["slot"]), -1, dtype=np.int64)
    for frame in np.unique(arrays["second_frame"]):
        raw = p.read_normal_record(records[frame])
        selected = np.flatnonzero(arrays["second_frame"] == frame)
        slots = arrays["second_slot"][selected]
        rows = np.searchsorted(raw["slots"], slots)
        if not np.array_equal(raw["slots"][rows], slots) or not raw["normal"][rows].all():
            raise ValueError("Lost normal target slot")
        allowed = raw["allowed"][rows]
        if (allowed.sum(1) > 1).any():
            raise ValueError("Ambiguous mapped category")
        labels[selected] = np.where(allowed.any(1), allowed.argmax(1), -1)
    return labels


def inputs(mechanisms, witness_path):
    arrays = witness.confirmation_inputs(witness_path / "observations.npz", witness_path / "confirmation.npz")
    fit = arrays["split"] == 0
    parts = []
    for name, keep in (("fit", fit), ("confirmation", ~fit)):
        with np.load(mechanisms / f"{name}.npz") as src:
            for key in ("frame", "slot"):
                if not np.array_equal(src[key][:, 0], arrays[key][keep]):
                    raise ValueError(f"Verifier and witness {key} mismatch")
            parts.append((src["x"][:, 0], src["ids"][:, 0]))
    x, ids = map(np.concatenate, zip(*parts))
    saved = torch.load(train.APPEARANCE_SOURCE, map_location="cpu", weights_only=True)["model"]
    verifier = train.TemplateVerifier(x.shape[1] - 13)
    verifier.load_state_dict({k: saved["shortlist.verifier." + k] for k in verifier.state_dict()})
    with torch.no_grad():
        bank = verifier.template_keys().numpy()
    keys = bank[ids]
    # A common scalar scale retains the learned key geometry and avoids low-variance feature blow-up.
    key_mean = keys[fit].mean((0, 1), dtype=np.float64)
    keys = (keys - key_mean) / np.maximum(np.std(keys[fit] - key_mean), 1.e-6)
    raw = witness.sector_features(arrays)
    n, k, d = raw["n"], raw["k"], raw["distance"]
    y, mask = arrays["y"], arrays["mask"]
    count, _, _, _ = witness.count_probabilities(n, k, y, mask, fit)
    # Unsigned distances in meters. Center mean and RMS within measured fit sector/count cells.
    moments = np.stack([d.sum(-1) / n.clip(min=1), np.sqrt((d*d).sum(-1) / n.clip(min=1))], -1)
    cell = (n * (n+1) // 2 + k) * 4 + np.arange(4)
    use = mask & fit[:, None]
    freq = np.bincount(cell[use], minlength=60)
    for j in range(2):
        sums = np.bincount(cell[use], weights=moments[..., j][use], minlength=60)
        moments[..., j] -= (sums / freq.clip(min=1))[cell]
    moments[freq[cell] == 0] = 0
    moments /= moments[use].std(0).clip(min=1.e-6)
    a = arrays["a"]
    observed = np.column_stack((x, arrays["g"], a, n, k, d.reshape(len(d), -1), moments.reshape(len(d), -1)))

    def standard(values):
        fit_values = values[fit].astype(np.float64)
        return (values - fit_values.mean(0)) / fit_values.std(0).clip(min=1.e-4)

    def tensor(values):
        return torch.from_numpy(values.astype(np.float32))

    data = tuple(map(tensor, (standard(observed), standard(x[:, -4:]), keys, moments,
                              np.log(count) - np.log1p(-count), np.log(a.clip(min=1.e-7)), y)))
    return (*data, torch.from_numpy(mask), torch.from_numpy(next_scan_classes(arrays))), fit, arrays["frame"]


def panel(sector, semantic, y, mask, label, frame):
    geo = F.binary_cross_entropy_with_logits(sector, y, reduction="none")
    observed = label >= 0
    cat = F.cross_entropy(semantic, label, ignore_index=-1, reduction="none")
    pred = semantic.argmax(1)
    rows = torch.ones(len(y), dtype=torch.bool)
    def summarize(rows):
        valid = rows & observed
        sectors = rows[:, None] & mask
        return [int(sectors.sum()), float(geo[sectors].double().sum()), int(valid.sum()),
                float(cat[valid].double().sum())]
    totals = summarize(rows)
    classes = torch.bincount(label[observed], minlength=semantic.shape[1])
    correct = torch.bincount(label[observed & (pred == label)], minlength=semantic.shape[1])
    return dict(geometry=totals[1]/totals[0], category=totals[3]/totals[2],
                macro_recall=(correct[classes>0].double()/classes[classes>0]).mean().item(),
                classes=classes.tolist(), correct=correct.tolist(),
                by_block=[summarize(torch.from_numpy(frame // 70 == i)) for i in np.unique(frame // 70)])


def paired_differences(methods):
    blocks = {name: np.mean([s["by_block"] for s in seeds.values()], axis=0)
              for name, seeds in methods.items()}
    n = len(next(iter(blocks.values())))
    draws = np.asarray(list(itertools.product(range(n), repeat=n)))
    pairs = (("implicit_physical", "implicit_generic"), ("keyed_physical", "keyed_generic"),
             ("keyed_physical", "implicit_physical"), ("keyed_generic", "implicit_generic"))
    differences = {}
    for lhs, rhs in pairs:
        a, b = blocks[lhs], blocks[rhs]
        if not np.array_equal(a[:, ::2], b[:, ::2]):
            raise ValueError("Paired denominators differ")
        entry = {}
        for col, outcome in ((0, "geometry"), (2, "category")):
            mass, delta = a[:, col], (a-b)[:, col+1]
            approx = delta[draws].sum(1)/mass[draws].sum(1)
            entry[outcome] = dict(change=delta.sum()/mass.sum(), by_block=(delta/mass).tolist(),
                                  interval=np.quantile(approx, [.025, .975]).tolist())
        differences[lhs + "_minus_" + rhs] = entry
    return differences


def run(mechanisms, witness_path, destination):
    if destination.exists():
        raise FileExistsError(destination)
    tic = time.monotonic()
    data, fit, frame = inputs(mechanisms, witness_path)
    fit_ids = torch.from_numpy(np.flatnonzero(fit))
    test = tuple(x[~fit] for x in data)
    results = dict(fit=len(fit_ids), test=len(test[0]), fit_classes=torch.bincount(
        data[-1][fit & (data[-1].numpy()>=0)], minlength=data[5].shape[1]).tolist(),
        baseline=panel(*test[4:], frame[~fit]), methods={})
    for seed in (206, 207, 208):
        gen = torch.Generator().manual_seed(seed)
        batches = fit_ids[torch.randint(len(fit_ids), (240, 128), generator=gen)]
        for keyed in (False, True):
            for physical in (False, True):
                model = train.fit_witness_verifier(data, batches, seed, keyed=keyed, physical=physical)
                with torch.no_grad():
                    output = model(*test[:6])
                    scored = panel(*output, *test[6:], frame[~fit])
                method = ("keyed" if keyed else "implicit") + ("_physical" if physical else "_generic")
                results["methods"].setdefault(method, {})[seed] = scored
                results["parameters"] = sum(x.numel() for x in model.parameters())
    results["paired"] = paired_differences(results["methods"])
    results["seconds"] = time.monotonic() - tic
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for name, seeds in results["methods"].items():
        print(name, {k: np.mean([s[k] for s in seeds.values()]) for k in ("geometry", "category", "macro_recall")})


def detector_control(pairs, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    tic = time.monotonic()
    with np.load(pairs) as saved:
        split, frame = saved["split"], saved["frame"]
        fit, held = split == 0, split == 1
        if (not np.all(fit | held) or not fit.any() or not held.any()
                or set(frame[fit]) & set(frame[held])):
            raise ValueError("Overlapping or invalid correspondence split")
        ids, future = saved["ids"], saved["future"]
        distance, measured = saved["distance"], saved["measured"]
        target, keys = saved["target"], saved["keys"]
        row_ids = np.column_stack((frame, saved["slot"]))
        if (len(np.unique(row_ids, axis=0)) != len(frame)
                or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
                or (np.diff(distance, axis=1) < -1.e-6).any()):
            raise ValueError("Duplicated registered centers or invalid four ordered references")
        # All ordered absolute log distances, all inputs to the physical comparison,
        # and the same query/context are observable without supplying a reference key.
        center = np.column_stack((saved["query"], saved["context"], saved["neighborhood"], measured, distance))
    count, slots = distance.shape
    center = np.broadcast_to(center[:, None], (count, slots, center.shape[1]))
    rank = np.broadcast_to(np.eye(slots), (count, slots, slots))
    obs = np.concatenate((center, distance[:, :, None], rank), axis=2)
    obs = (obs - obs[fit].mean((0, 1))) / obs[fit].std((0, 1)).clip(min=1.e-4)
    key_mean = keys[fit].astype(np.float64).mean((0, 1))
    keys = (keys - key_mean) / np.maximum(np.std(keys[fit] - key_mean), 1.e-6)
    obs, keys, target = (torch.as_tensor(x, dtype=torch.float32) for x in (obs, keys, target))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
    bank = state["shortlist.verifier.compatibility.profiles"].numpy()[ids]
    scale = state["shortlist.verifier.compatibility.scale"].numpy()
    def physical_match(x):
        return torch.from_numpy(np.exp(-.5 * (((x[:, None] - bank)/scale)**2).mean(2)))
    if not torch.allclose(physical_match(future), target, atol=2.e-7, rtol=1.e-6):
        raise ValueError("Enrolled profiles do not reproduce the actual recorded target")
    y = target[held].double()
    by_frame = frame[held]
    def score(q):
        q = q.double().clamp(1.e-12, 1-1.e-12)
        loss = F.binary_cross_entropy(q, y, reduction="none").mean(1)
        error = q - y
        return dict(bce=loss.mean().item(), mse=error.square().mean().item(),
                    within_set_mse=(error-error.mean(1, keepdim=True)).square().mean().item(),
                    frame_bce={str(f): loss[by_frame == f].mean().item() for f in np.unique(by_frame)})
    results = dict(fit=int(fit.sum()), held=int(held.sum()), physical=score(physical_match(measured)[held]),
                   rank_prior=score(target[fit].mean(0).expand_as(y)), methods={},
                   target_mean=float(y.mean()), within_set_target_variance=float(y.var(1, correction=0).mean()),
                   fit_template_count=int(np.unique(ids[fit]).size), held_template_count=int(np.unique(ids[held]).size))
    fit_ids = torch.from_numpy(np.flatnonzero(fit))
    for seed in (206, 207, 208):
        gen = torch.Generator().manual_seed(seed)
        batches = fit_ids[torch.randint(len(fit_ids), (80, 128), generator=gen)]
        for keyed in (False, True):
            model = train.fit_profile_control(obs, keys, target, batches, seed, keyed=keyed)
            with torch.no_grad():
                result = score(model(obs[held], keys[held], keyed).sigmoid())
            results["methods"].setdefault("keyed" if keyed else "implicit", {})[seed] = result
            results["parameters"] = sum(x.numel() for x in model.parameters())
    results["seconds"] = time.monotonic()-tic
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="study", required=True)
    verifier = cmd.add_parser("witness")
    verifier.add_argument("mechanisms", type=Path)
    verifier.add_argument("witness_path", type=Path)
    profile = cmd.add_parser("detector")
    profile.add_argument("pairs", type=Path)
    profile.add_argument("checkpoint", type=Path)
    for run_type in (verifier, profile):
        run_type.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.study == "detector":
            detector_control(args.pairs, args.checkpoint, args.output)
        else:
            run(args.mechanisms, args.witness_path, args.output)
