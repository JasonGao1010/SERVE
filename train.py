"""Continuous conditional normal templates for LiDAR returns."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import cKDTree

import prepare as p
import nuscenes_data as nu

KIND = "continuous-template"
DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/continuous/model.pt"


def directions(xyz):
    x = xyz.astype(np.float64)
    depth = np.linalg.norm(x, axis=1)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Expected positive finite ranges")
    return np.round(x / depth[:, None], 6), np.log(depth)


def angular_context(xyz, rows, device, reference=None):
    """Summarize disjoint angular regions excluding the entire target ray.

    Morton order on the unit sphere gives one binary hierarchy per scan.
    Every other direction appears exactly once, in the sibling of an
    ancestor of the query leaf. Grouping never reads the target range.
    For an independent view, hide its nearest registered direction.
    """
    axes, log_range = directions(xyz)
    observed, depth = (axes, log_range) if reference is None else directions(reference)
    rays, inverse = np.unique(observed, axis=0, return_inverse=True)
    # Interleave the 21 bits needed for [-1,1] at six decimal places.
    grid = np.rint((1 + rays) * 1e6).astype(np.int64)
    code = np.zeros(len(grid), np.int64)
    for bit in range(21):
        for axis in range(3):
            code |= ((grid[:, axis] >> bit) & 1) << (3 * bit + axis)
    order = code.argsort()
    selected = (
        inverse[rows] if reference is None else cKDTree(rays).query(axes[rows])[1]
    )
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    index = torch.as_tensor(rank[selected], device=device)
    target = torch.as_tensor(axes[rows], dtype=torch.float32, device=device)
    avg = np.bincount(inverse, weights=depth) / np.bincount(inverse)
    sums = torch.as_tensor(
        np.column_stack((rays, avg, avg**2, np.ones(len(rays))))[order], device=device
    )
    levels = []
    while len(sums) > 1:
        if len(sums) % 2:
            sums = F.pad(sums, (0, 0, 0, 1))
        levels.append(sums[index ^ 1])
        index = index // 2
        sums = sums[::2] + sums[1::2]
    if not levels:
        levels.append(sums.new_zeros((len(rows), 6)))
    regions = torch.stack(levels, 1)
    n = regions[:, :, 5:]
    mean = regions[:, :, :5] / n.clamp_min(1)
    std = (mean[:, :, 4:] - mean[:, :, 3:4].square()).clamp_min(0).sqrt()
    data = torch.cat(
        (mean[:, :, :3] - target[:, None], mean[:, :, 3:4], std, n.log1p()), 2
    )
    return (
        target,
        data.float(),
        torch.as_tensor(log_range[rows], device=device, dtype=torch.float32),
    )


def observations(obs, rows, reference=None):
    axis, regions, z = angular_context(obs.xyz, rows, obs.features.device, reference)
    return (
        axis,
        regions,
        torch.cat((z[:, None], obs.features[rows], obs.logits[rows]), 1),
    )


def orthogonal(matrix, shift=0):
    """Rectangular cosine basis with distinct ordered channels, no random seed."""
    m, n = matrix.shape
    size = max(m, n)
    i = (torch.arange(m, dtype=torch.float64) + shift) % size
    j = torch.arange(n, dtype=torch.float64)
    basis = torch.cos((math.pi / size) * i[:, None] * (j + 0.5)) * math.sqrt(2 / size)
    basis[i == 0] /= math.sqrt(2)
    matrix.copy_(basis)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x):
        return x + self.net(x)


def density(innovation, scale, shape, explain=False):
    """Integrate a Gamma(shape, shape) precision shared by A and G.

    The triangular residual transform has unit determinant. The posterior
    precision is Gamma(shape + D/2, shape + squared_error/2). Expected
    conditional costs and its KL to the prior add up to the marginal NLL.
    """
    d = innovation.shape[1]
    squared = (innovation / scale).square()
    energy = squared.sum(1, dtype=torch.float64) / 2
    shape = shape.double()
    post = shape + d / 2
    rate = shape + energy
    constant = scale.log() + math.log(2 * math.pi) / 2
    score = (
        constant.sum(1, dtype=torch.float64)
        + torch.lgamma(shape)
        - torch.lgamma(post)
        + (d / 2) * shape.log()
        + post * torch.log1p(energy / shape)
    )
    if not explain:
        return score
    # Keep the accounting identity in double to limit cancellation in KL.
    a, b, h = post, rate, shape
    precision = a / b
    cost = (
        constant.double()
        + (squared.double() * precision[:, None] - (a.digamma() - b.log())[:, None]) / 2
    )
    kl = (
        (a - h) * a.digamma()
        - a.lgamma()
        + h.lgamma()
        + h * (b / h).log()
        + a * (h / b - 1)
    )
    return score, torch.stack((cost[:, 1:].sum(1), cost[:, 0], kl), 1), precision


class SERVE(nn.Module):
    """A context-generated distribution over continuous normal returns."""

    def __init__(self, features, classes, width=256, depth=6):
        super().__init__()
        self.config = dict(features=features, classes=classes, width=width, depth=depth)
        self.classes = classes
        d = 1 + features + classes
        self.region = nn.Sequential(nn.Linear(9, 64), nn.GELU(), nn.Linear(64, 65))
        self.context = nn.Sequential(
            nn.Linear(67, width),
            *[Residual(width) for _ in range(depth)],
            nn.LayerNorm(width),
        )
        # Predict location, scale, physical-to-appearance slopes and tail shape.
        self.parameters_head = nn.Linear(width, 3 * d)
        self.register_buffer("lower", torch.tril_indices(d - 1, d - 1, -1))
        self.coupling = nn.Parameter(torch.zeros(self.lower.shape[1]))
        with torch.no_grad():
            for i, (name, v) in enumerate(self.named_parameters()):
                if v.ndim == 1:
                    v.fill_(1 if name.endswith("weight") else 0)
                else:
                    orthogonal(v, i)
                    if ".net.3." in name:
                        v.div_(math.sqrt(depth))

    def template(self, axis, regions):
        x = self.region(
            torch.cat((axis[:, None].expand(-1, regions.shape[1], -1), regions), 2)
        )
        valid = regions[:, :, 5] > 0
        valid[:, 0] |= ~valid.any(1)
        weights = x[:, :, 0].masked_fill(~valid, -torch.inf).softmax(1)
        pooled = (weights[:, :, None] * x[:, :, 1:]).sum(1)
        h = self.context(torch.cat((axis, pooled), 1))
        loc, width, relation = self.parameters_head(h).chunk(3, 1)
        base = (regions[:, :, 3] * weights).sum(1)
        center = torch.cat((loc[:, :1] + base[:, None], loc[:, 1:]), 1)
        # shape > 1 ensures finite prior predictive variance.
        return (
            center,
            F.softplus(width) + torch.finfo(width.dtype).eps,
            relation[:, 1:],
            1 + F.softplus(relation[:, 0]),
        )

    def forward(self, batch, allowed=None, explain=False):
        axis, regions, y = batch
        center, scale, slope, shape = self.template(axis, regions)
        g = y[:, :1] - center[:, :1]
        conditional = center[:, 1:] + g * slope
        a = y[:, 1:] - conditional
        lower = a.new_zeros((a.shape[1], a.shape[1]))
        lower[self.lower[0], self.lower[1]] = self.coupling
        innovation = torch.cat((g, a + F.linear(a, lower)), 1)
        result = density(innovation, scale, shape, explain)
        if explain:
            score, parts, precision = result
            return dict(
                score=score,
                components=parts,
                precision=precision,
                expected=center,
                scale=scale,
                shape=shape,
                appearance_given_range=conditional,
            )
        if allowed is None:
            return result
        # Conditional categorical likelihood is evaluated only on mapped points.
        logits = conditional[:, -self.classes :]
        mapped = allowed.any(1)
        label = (
            -logits[mapped]
            .log_softmax(1)
            .masked_fill(~allowed[mapped], -torch.inf)
            .logsumexp(1)
            .sum()
        )
        return result.sum(), label

    def predict(self, obs, *, evidence=None):
        batch = observations(obs, np.arange(len(obs.ids)))
        chunks = []
        for block in blocks(batch):
            if evidence is None:
                chunks.append(dict(score=self(block)))
            else:
                chunks.append(self(block, explain=True))
        score = torch.cat([x["score"] for x in chunks])
        if evidence is not None:
            evidence.update(
                {
                    k: torch.cat([x[k] for x in chunks])
                    for k in chunks[0]
                    if k != "score"
                }
            )
        return dict(
            score=score, logits=obs.logits, semantic=obs.logits.argmax(1), slots=obs.ids
        )


def blocks(batch):
    """Bound activation memory. Never sample or discard the last partial block."""
    return zip(*(x.split(16384) for x in batch))


def stu_batch(host, record):
    raw = p.read_normal_record(record)
    rows = np.flatnonzero(raw["normal"])
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not len(rows) or not np.array_equal(obs.ids, raw["slots"]):
        raise ValueError("Invalid training slot correspondence")
    return (
        observations(obs, rows),
        torch.as_tensor(raw["allowed"][rows], device=obs.features.device),
        0,
    )


def external_batch(host, item, mapping, static):
    current, adjacent = (nu.read(scan, mapping) for scan in item)
    rows, registered = nu.registered(current, adjacent, static)
    obs = p.adapted_observations(host, current.points, np.arange(len(current.points)))
    batch = observations(obs, current.rows)
    targets = mapping[current.labels[current.rows]]
    if len(rows):
        # The second observation supplies context only. Keep current, measured
        # targets. Pad empty regions for scans with different tree depths.
        other = observations(obs, rows, registered)
        left, right = batch[1], other[1]
        levels = max(left.shape[1], right.shape[1])

        def pad(x):
            return F.pad(x, (0, 0, 0, levels - x.shape[1]))

        batch = (
            torch.cat((batch[0], other[0])),
            torch.cat((pad(left), pad(right))),
            torch.cat((batch[2], other[2])),
        )
        targets = np.concatenate((targets, mapping[current.labels[rows]]))
    return batch, torch.as_tensor(targets, device=obs.features.device), len(rows)


def population(stage, host):
    if stage == "adapt":
        return p.normal_populations()[0], lambda item: stu_batch(host, item[1])
    scenes, mapping, static = nu.training_scenes()
    pairs = [
        (scan, sequence[j + 1 if j + 1 < len(sequence) else j - 1])
        for sequence in scenes
        for j, scan in enumerate(sequence)
    ]
    return pairs, lambda item: external_batch(host, item, mapping, static)


def objective(model, sample, backward):
    batch, labels, extra = sample
    n = len(labels)
    total = labels.new_zeros(2, dtype=torch.float64)
    if not n or any(len(x) != n for x in batch):
        raise ValueError("Missing observations or targets")
    for axis, regions, y, allowed in blocks((*batch, labels)):
        loss = torch.stack(model((axis, regions, y), allowed))
        total += loss.detach().double()
        if backward:
            (loss.sum() / n).backward()
    if not total.isfinite().all():
        raise ValueError("Nonfinite objective")
    return np.array([n, extra, *total.tolist()])


@torch.no_grad()
def validation(model, host):
    model.eval()
    count, _, joint, semantic = sum(
        objective(model, stu_batch(host, r), False)
        for _, r in p.normal_populations()[1]
    )
    model.train()
    return dict(count=int(count), nll=joint / count, semantic=semantic / count)


def save(path, model, stage, **state):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(
            dict(
                kind=KIND,
                host=p.HOST_SHA,
                config=model.config,
                model=model.state_dict(),
                stage=stage,
                **state,
            ),
            tmp,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(saved, device):
    if saved.get("kind") != KIND or saved["host"] != p.HOST_SHA:
        raise ValueError(
            "Expected a continuous-template checkpoint with the fixed host"
        )
    model = SERVE(**saved["config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


def initialize(host, record):
    raw = p.read_normal_record(record)
    features, logits = host(raw["xyzi"])
    return SERVE(features.shape[1], logits.shape[1]).cuda()


def check(args, host):
    """Exercise the actual data and backward paths without creating an optimizer."""
    model = initialize(host, p.normal_populations()[0][0][1])
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    reach = set()
    report = dict(steps=0, parameters=sum(v.numel() for v in initial.values()))
    torch.cuda.reset_peak_memory_stats()
    for stage in ("pretrain", "adapt"):
        items, draw = population(stage, host)
        history = []
        order = np.random.default_rng(args.seed).permutation(len(items))
        for idx in order[: args.check]:
            start = time.perf_counter()
            model.zero_grad(set_to_none=True)
            sample = draw(items[idx])
            torch.cuda.synchronize()
            ready = time.perf_counter()
            n, extra, joint, semantic = objective(model, sample, True)
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            torch.cuda.synchronize()
            history.append(
                dict(
                    index=int(idx),
                    points=int(n - extra),
                    registered=int(extra),
                    nll=joint / n,
                    semantic=semantic / n,
                    gradient_norm=norm.item(),
                    seconds=time.perf_counter() - start,
                    input_seconds=ready - start,
                )
            )
            print(stage, history[-1], flush=True)
            reach.update(
                k
                for k, v in model.named_parameters()
                if v.grad is not None and v.grad.abs().max().item() > 0
            )
        report[stage] = dict(history=history, scans=len(items))
    if reach != initial.keys() or any(
        not torch.equal(v, initial[k]) for k, v in model.named_parameters()
    ):
        raise ValueError(
            f"Unexpected update or disconnected gradients: {initial.keys() - reach}"
        )
    report.update(
        gradient_tensors=len(reach), peak_cuda_bytes=torch.cuda.max_memory_allocated()
    )
    save(args.destination / "initial.pt", model, "initial", steps=0)
    p.write_json(args.destination / "check.json", report)


def train(args, host):
    """One step per complete scan. Resume at a scan boundary in the same stream."""
    dest = args.destination
    stage = args.stage
    if args.resume:
        checkpoint = dest / "last.pt"
    else:
        checkpoint = args.checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    required = "initial" if stage == "pretrain" else "pretrain"
    if saved.get("stage") != (stage if args.resume else required) or (
        not args.resume and "optimizer" in saved
    ):
        raise ValueError("Invalid stage transition")
    model = restore(saved, "cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    epoch = index = steps = 0
    best = None
    totals = np.zeros(4)
    history = []
    elapsed = 0.0
    if args.resume:
        if (saved["seed"], saved["lr"], saved["epochs"]) != (
            args.seed,
            args.lr,
            args.epochs,
        ) or saved["finished"]:
            raise ValueError(
                "Resume requires the original seed, learning rate and unfinished stream"
            )
        optimizer.load_state_dict(saved["optimizer"])
        epoch, index, steps = saved["epoch"], saved["index"], saved["steps"]
        best, history, elapsed = saved["best"], saved["history"], saved["seconds"]
        totals = np.array(saved["totals"])
    items, draw = population(stage, host)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def persist(finished):
        state = dict(
            epoch=epoch,
            index=index,
            steps=steps,
            seed=args.seed,
            epochs=args.epochs,
            lr=args.lr,
            best=best,
            history=history,
            seconds=elapsed + time.perf_counter() - start,
            totals=totals.tolist(),
            finished=finished,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        )
        save(dest / "last.pt", model, stage, optimizer=optimizer.state_dict(), **state)
        p.write_json(dest / "fit.json", state)

    if not args.resume:
        before = validation(model, host)
        history.append(dict(epoch=0, probe=before))
        print("Initial probe", before, flush=True)
        if stage == "adapt":
            best = before["nll"]
            save(dest / "model.pt", model, stage, steps=0)
        persist(False)
    while epoch < args.epochs:
        order = np.random.default_rng([args.seed, epoch]).permutation(len(items))
        while index < len(items):
            optimizer.zero_grad(set_to_none=True)
            totals += objective(model, draw(items[order[index]]), True)
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            index += 1
            steps += 1
            if steps % 100 == 0 or index == len(items):
                print(
                    stage,
                    epoch + 1,
                    index,
                    len(items),
                    "NLL",
                    totals[2] / totals[0],
                    "gradient",
                    norm.item(),
                    flush=True,
                )
                persist(False)
        probe = validation(model, host)
        epoch += 1
        history.append(
            dict(
                epoch=epoch,
                probe=probe,
                points=int(totals[0] - totals[1]),
                registered=int(totals[1]),
                nll=totals[2] / totals[0],
                semantic=totals[3] / totals[0],
            )
        )
        print(history[-1], flush=True)
        improved = best is None or probe["nll"] < best
        if improved:
            best = probe["nll"]
            save(dest / "model.pt", model, stage, steps=steps)
        totals.fill(0)
        index = 0
        finished = not improved or epoch == args.epochs
        persist(finished)
        if finished:
            return


@torch.inference_mode()
def predict_scan(model, scan, output, native_output):
    p.check_inference_path(scan)
    points = np.frombuffer(scan.read_bytes(), dtype="<f4").reshape(-1, 4)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite, nonempty XYZI data")
    ids = np.flatnonzero(np.any(points[:, :3] != 0, axis=1))
    scores = np.zeros(len(points), "<f4")
    if not len(ids):
        raise ValueError("Scan contains no observed returns")
    if native_output and (
        native_output.exists() or native_output.resolve() == output.resolve()
    ):
        raise FileExistsError(native_output)
    obs = p.adapted_observations(p.FrozenHost(), points[ids], ids)
    evidence = {}
    result = model.predict(obs, evidence=evidence if native_output else None)
    scores[ids] = result["score"].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    with output.open("xb") as stream:
        scores.tofile(stream)
    if native_output:
        with native_output.open("xb") as stream:
            np.savez(
                stream,
                slots=ids,
                slot_count=len(points),
                logits=result["logits"].cpu().numpy(),
                semantic=result["semantic"].cpu().numpy(),
                score=scores[ids],
                **{k: v.cpu().numpy() for k, v in evidence.items()},
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train"):
        cmd = commands.add_parser(name)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--seed", type=int, default=207)
        if name == "check":
            cmd.add_argument("--check", type=int, default=8, metavar="SCANS")
        else:
            cmd.add_argument("--stage", required=True, choices=("pretrain", "adapt"))
            source = cmd.add_mutually_exclusive_group(required=True)
            source.add_argument("--checkpoint", type=Path)
            source.add_argument("--resume", action="store_true")
            cmd.add_argument("--lr", type=float, default=1e-4)
            cmd.add_argument("--epochs", type=int, default=1)
    predict = commands.add_parser("predict")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    predict.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.command == "predict":
        predict_scan(
            load_model(args.checkpoint), args.scan, args.output, args.native_output
        )
    else:
        if args.command == "check" and not 1 <= args.check <= 315:
            parser.error("Select between 1 and 315 backward checks")
        if args.command == "train" and (
            args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0
        ):
            parser.error("Expected positive epochs and learning rate")
        p.configure_runtime()
        p.disk_check(300_000_000, args.destination)
        if not getattr(args, "resume", False):
            args.destination.mkdir(parents=True, exist_ok=False)
        host = p.FrozenHost()
        (check if args.command == "check" else train)(args, host)
