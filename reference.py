"""Reconstruct and audit the historical SERVE reference in an isolated checkout.

Run with python -P and the pinned source directory first on PYTHONPATH (README).
No archived module is imported by ATGFormer. The serialized reference contains
inactive training heads whose original bytes are unavailable.
"""

import argparse
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import prepare as p
import train as detector

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "assets/runs/serve"
PAPER = "6469daaf7464824283cb52978fb7dea0a1104fac"
TRACE = "d0cfb627585e8955307a8f82fbcaae6f7e93e3ff"
PROTOTYPES = "f1f66f414308cebbc4d338b8d5e47d0d0ef0b8ed"


def check_space(peak):
    if "microsoft" in Path("/proc/sys/kernel/osrelease").read_text().lower():
        free = int(
            subprocess.check_output(
                [
                    "/mnt/c/Program Files/PowerShell/7/pwsh.exe",
                    "-NoProfile",
                    "-Command",
                    "(Get-Volume -DriveLetter E).SizeRemaining",
                ]
            )
        )
        if free < 10_000_000_000 + peak:
            raise RuntimeError(f"Insufficient E space ({free} bytes free)")
    p.disk_check(peak)


def normal_subset(queries):
    """The historical 128-frame STU 206 inventory, in original local order."""
    scans = {
        (s, f): (x, y)
        for s, f, _, x, y in json.loads(
            gzip.decompress((ROOT / "assets/stu.json.gz").read_bytes())
        )
    }
    data = Path(os.environ.get("STU_ROOT", Path.home() / "Data/STU")) / "train/206"
    records = []
    for f in np.linspace(0, 448, 128, dtype=int).tolist():
        x, y = scans[206, f]
        records.append(
            dict(
                source="normal_stu",
                scene="206",
                frame=f,
                scan=str(data / f"velodyne/{f:06}.bin"),
                label=str(data / f"labels/{f:06}.label"),
                scan_sha256=x,
                label_sha256=y,
                pose=np.eye(4).tolist(),
                subset="train",
            )
        )
    return p.NormalScans(records, queries=queries, seed=206)


def geometry(host):
    """Restore the missing normal geometry head from its two training objectives.

    Stage one normalized each encoder tap on the CPU before caching. Stage two
    recomputed the selected taps on the GPU. These are numerically distinct.
    """
    from torch.nn.functional import normalize

    data = normal_subset(4096)
    frames = np.linspace(0, 127, 16, dtype=int)
    groups = []
    for f in frames:
        sample = data[int(f)]
        ids = sample["queries"].numpy()
        features, valid = detector.descriptors(sample["xyzi"].numpy()[:, :3])
        if len(ids) != 4096 or not valid[ids].all():
            raise ValueError("Historical FPFH target population changed")
        sample = p.to_device(sample, "cuda")
        raw, context = detector.geometry_context(host, sample, ids, (1, 2, 3))
        _, deep = detector.geometry_context(host, sample, ids, 4)
        groups.append((raw[ids].cpu(), context, deep, torch.from_numpy(features[ids])))
    x, c, deep, target = [torch.cat(rows).cuda().float() for rows in zip(*groups)]
    x, c, deep = [normalize(v, dim=1) for v in (x, c, deep)]
    inputs = torch.cat((x, c), 1)
    fit = np.arange(len(x)).reshape(16, -1)[::2].ravel()
    torch.manual_seed(206)
    head = detector.SpatialGeometryHead(
        normalize(deep[fit].mean(0), dim=0), normalize(x[fit].mean(0), dim=0)
    ).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001)
    rng = np.random.default_rng(206)
    for step in range(256):
        ids = rng.choice(fit, 512, replace=False)
        loss = detector.angular_distribution_loss(
            head.decoder(head(inputs[ids])), target[ids], "cumulative"
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    if loss.item() != 0.00859183631837368:
        raise ValueError("Normal angular pretraining failed to replay")
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.0001, eps=1e-6)
    rng = np.random.default_rng(206)
    for step in range(64):
        group = 2 * (step % 8)
        sample = p.to_device(data[int(frames[group])], "cuda")
        block = np.arange(4096 * group, 4096 * (group + 1))
        ids = rng.choice(block, 512, replace=False)
        take = sample["queries"][ids % 4096].cpu().numpy()
        raw, ctx = detector.geometry_context(
            host, sample, take, (1, 2, 3), detach=False
        )
        v = torch.cat((normalize(raw[take], dim=1), normalize(ctx, dim=1)), 1)
        loss = detector.geometric_relation_loss(head(v), target[ids])
        opt.zero_grad()
        # Frozen-host gradient balance from the original normal-only fit.
        (22.679363250732422 * loss).backward()
        opt.step()
    state = {k: v.cpu() for k, v in head.state_dict().items()}
    path = OUTPUT / "multiscale_normal_head-head.pt"
    torch.save(state, path)
    if (
        p.digest(path)
        != "014c5901351f81cb1d964919450f79a054e38eb52c4e305a881bbe427428252e"
    ):
        raise ValueError("The fitted normal geometry head differs from the archive")
    print("Recovered the exact archived normal geometry head")
    path.unlink()
    return state


def initialize():
    """Populate the active dependencies of the old prototype trainer."""
    model = detector.SERVE(
        memory_size=512,
        appearance_memory_selection="uniform",
        geometry_memory_selection="class_range",
        geometry_retrieval="nearest",
        output_recipe="spatial",
        anomaly_head="legacy",
    )
    path = ROOT / "assets/host.pt"
    if (
        p.digest(path)
        != "f895d4ccef45774b438e8fb60467eca8b19906bd42255463597a34bbc2d566b0"
    ):
        raise ValueError("Host changed")
    host = torch.load(path, map_location="cpu", weights_only=True)
    host["hypotheses.queries"] = host.pop("queries")
    missing, extra = model.appearance.load_state_dict(host, strict=False)
    if extra or any(
        not k.startswith("hypotheses.") and k not in ("calibration", "calibrated")
        for k in missing
    ):
        raise ValueError("Incomplete appearance host")
    model.cuda().eval().requires_grad_(False)
    model.geometry.load_state_dict(geometry(model.appearance))
    data = normal_subset(512)
    appearances, labels = [], []
    for f in p.FIT_FRAMES:
        sample = p.to_device(data[f], "cuda")
        eligible = torch.where(sample["allowed"].sum(1) == 1)[0].cpu().numpy()
        rng = np.random.default_rng([206, f, 7301])
        selected = np.sort(rng.choice(eligible, 512, replace=False))
        appearances.append(
            model.encode(sample, torch.as_tensor(selected, device="cuda"))[
                "appearance"
            ].cpu()
        )
        labels.append(sample["allowed"][selected].long().argmax(1).cpu())
    # Later fitting overwrites the other banks, the fusion head and calibration.
    model.appearance_memory.fit(torch.cat(appearances), torch.cat(labels), 206)
    p.INITIAL.parent.mkdir(exist_ok=True)
    with p.INITIAL.open("xb") as stream:
        torch.save({"model": model.cpu().state_dict()}, stream)


def fit_memories():
    experiment = detector.Experiment(normal_subset(512))
    experiment.warmup()
    for step in range(10240):
        experiment.step(step, 0)
        if getattr(experiment, "stop_reason", None):
            break
    if (
        step != 10239
        or experiment.stable_windows != 2
        or (experiment.counts == 0).any()
    ):
        raise ValueError("Normal prototype occupancy or convergence changed")
    experiment.finish()
    with (OUTPUT / "memory.pt").open("xb") as stream:
        torch.save(experiment.model.state_dict(), stream)


@torch.no_grad()
def fit_support():
    fit = detector.NeighborFit(p.stu_normal_split())
    fit.load_retained(
        torch.load(OUTPUT / "memory.pt", map_location="cpu", weights_only=True)
    )
    if not all(
        (
            fit.needs_context_fit,
            fit.needs_view_fit,
            fit.needs_support_fit,
            fit.needs_fine_fit,
        )
    ):
        raise ValueError("Unexpected normal memory state")
    fit.warmup()
    fit.fit_context()
    fit.fit_view_scale()
    # The portable refit entry uses missing modules to decide what to fit.
    # Unfitted conditional and shape tensors must not appear in this file.
    intermediate = {
        k: v
        for k, v in fit.model.state_dict().items()
        if not k.startswith(("conditional.", "fine_support."))
    }
    with (p.ROOT / "intermediate.pt").open("xb") as stream:
        torch.save(intermediate, stream)
    fit.fit_support(128, 64)
    fit.fit_fine_support()
    with (p.ROOT / "model.pt").open("xb") as stream:
        torch.save(fit.model.state_dict(), stream)


def verify(model, config):
    frame = config["verification_frame"]
    path = OUTPUT / "frame.scores"
    prediction = detector.predict(model, p.DATA_ROOT / frame["scan"])
    prediction.tofile(path)
    p.check_frame(path, config)
    path.unlink()
    return prediction


def score(model):
    """Use the original native-file predictor without eligibility or target inputs."""
    records = sorted(
        (s, f, n, h)
        for s, f, n, h, _ in json.loads(
            gzip.decompress((ROOT / "assets/stu.json.gz").read_bytes())
        )
        if s not in (201, 206)
    )
    total = sum(row[2] for row in records)
    source = dict(
        checkpoint=p.digest(p.ROOT / "model.pt"),
        source=p.digest(detector.__file__),
        scans=p.digest(ROOT / "assets/stu.json.gz"),
    )
    output = OUTPUT / "scores.npy"
    partial = OUTPUT / "scores.partial.npy"
    state = OUTPUT / "prediction.json"
    saved = json.loads(state.read_text()) if state.is_file() else {}
    if saved and saved["source"] != source:
        raise ValueError("Mismatched reference prediction state")
    start = saved.get("completed", 0)
    if output.exists():
        if start != len(records):
            raise ValueError("Unidentified reference scores")
        return
    offset = sum(row[2] for row in records[:start])
    check_space((total - offset) * 4 + 100_000_000)
    scores = np.lib.format.open_memmap(
        partial, "r+" if start else "w+", dtype="<f4", shape=(total,)
    )
    begin = time.monotonic()
    for i in range(start, len(records)):
        seq, frame, n, sha = records[i]
        path = p.DATA_ROOT / f"val/{seq}/velodyne/{frame:06}.bin"
        if p.digest(path) != sha:
            raise ValueError(f"Unexpected scan {path}")
        vector = detector.predict(model, path)
        if (
            vector.shape != (n,)
            or vector.dtype != np.float32
            or not np.isfinite(vector).all()
        ):
            raise ValueError(f"Invalid prediction for {path}")
        scores[offset : offset + n] = vector
        offset += n
        if (i + 1) % 25 == 0 or i + 1 == len(records) or i == start:
            scores.flush()
            info = dict(
                source=source,
                completed=i + 1,
                seconds=saved.get("seconds", 0) + time.monotonic() - begin,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(),
            )
            temp = state.with_suffix(".tmp")
            temp.write_text(json.dumps(info, indent=2) + "\n")
            temp.replace(state)
            print(
                f"Reference {i + 1}/{len(records)} in {info['seconds']:.1f}s, peak GPU {info['peak_gpu_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
            if (i + 1) % 250 == 0:
                check_space(4 * (total - offset))
    del scores
    partial.replace(output)


@torch.inference_mode()
def trace(model):
    """Archive the instrumented historical forward on every actual Dev return."""
    directory = OUTPUT / "dev"
    directory.mkdir(exist_ok=True)
    keys = np.loadtxt(ROOT / "assets/dev.txt", dtype=int)
    inventory = {
        (s, f): (n, h)
        for s, f, n, h, _ in json.loads(
            gzip.decompress((ROOT / "assets/stu.json.gz").read_bytes())
        )
    }
    run = dict(
        checkpoint=p.digest(p.ROOT / "model.pt"),
        source=p.digest(detector.__file__),
        scans=p.digest(ROOT / "assets/dev.txt"),
    )
    state = directory / "source.json"
    if state.exists() and json.loads(state.read_text()) != run:
        raise ValueError("Trace inputs changed")
    state.write_text(json.dumps(run, indent=2) + "\n")
    begin = time.monotonic()
    for i, (s, f) in enumerate(keys):
        out = directory / f"{s}-{f}.npz"
        if out.exists():
            continue
        if i % 48 == 0:
            check_space((len(keys) - i) * 22_000_000)
        path = p.DATA_ROOT / f"val/{s}/velodyne/{f:06}.bin"
        n, sha = inventory[s, f]
        if p.digest(path) != sha:
            raise ValueError("Scan mismatch")
        actual, sample = detector.prepare_input(path)
        evidence = {}
        result = model.predict(sample, evidence=evidence)
        evidence.update(
            {
                k: result[k]
                for k in ("semantic", "confidence", "score", "raw_appearance_score")
            }
        )
        arrays = {k: v.detach().cpu().numpy() for k, v in evidence.items()}
        if len(actual) != n or any(
            len(z) != actual.sum() or not np.isfinite(z).all() for z in arrays.values()
        ):
            raise ValueError(f"Invalid evidence for {path}")
        if (
            arrays["reference_ids"].min() < 0
            or arrays["reference_ids"].max() >= 512
            or np.any(np.diff(np.sort(arrays["reference_ids"], axis=1), axis=1) == 0)
        ):
            raise ValueError("Invalid template identities")
        arrays["reference_ids"] = arrays["reference_ids"].astype(np.int16)
        arrays["semantic"] = arrays["semantic"].astype(np.int8)
        temp = out.with_suffix(".partial.npz")
        np.savez(temp, slots=np.flatnonzero(actual).astype(np.int32), **arrays)
        temp.replace(out)
        if (i + 1) % 8 == 0 or i == 0:
            print(
                f"Trace {i + 1}/{len(keys)} in {time.monotonic() - begin:.1f}s, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"initial": initialize, "memory": fit_memories, "support": fit_support}
    parser.add_argument("action", choices=[*stages, "verify", "score", "trace"])
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(p.ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    expected = {"trace": TRACE, "memory": PROTOTYPES}.get(args.action, PAPER)
    if revision != expected or Path(detector.__file__).resolve().parent != p.ROOT:
        raise RuntimeError("Use the isolated paper checkout as documented")
    subprocess.run(
        [
            "git",
            "-C",
            str(p.ROOT),
            "diff",
            "--exit-code",
            "HEAD",
            "--",
            "prepare.py",
            "train.py",
            *([] if expected == PROTOTYPES else ["vendor"]),
        ],
        check=True,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    p.seed_all(206)
    with threadpool_limits(limits=4):
        if args.action in stages:
            return stages[args.action]()
        model = detector.load_model(p.ROOT / "model.pt")
        config = json.loads((p.ROOT / "config.json").read_text())
        verify(model, config)
        if args.action == "score":
            score(model)
        elif args.action == "trace":
            trace(model)


if __name__ == "__main__":
    main()
