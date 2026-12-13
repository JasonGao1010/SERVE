"""Normal-only joint verification of observed appearance and LiDAR returns."""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

import prepare as p

DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/normal/initial.pt"
KIND = "conditional-templates"
TEMPLATES = 512
WIDTH, DEPTH, HEADS = 256, 15, 16


def partitions():
    """Five disjoint enrollment blocks across sequence 206. Probe and calibration are never fit."""
    fit, probe, _ = p.normal_populations()
    enrollment, optimizer = [], []
    for frame, record in fit:
        (enrollment if (frame // 10) % 7 == 0 else optimizer).append((frame, record))
    return enrollment, optimizer, probe


def rays(xyz, rows):
    """Only angular coordinates can select context. Exclude every return on the query ray."""
    coordinates = xyz.astype(np.float64)
    depth = np.linalg.norm(coordinates, axis=1)
    if not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Expected positive finite ranges")
    directions, inverse = np.unique(np.round(coordinates / depth[:, None], 6), axis=0, return_inverse=True)
    log_depth = np.log(depth)
    ids = inverse[rows]
    if len(directions) == 1:
        return np.zeros((len(rows), 15), np.float32), log_depth[rows], False
    # Use near and wide angular neighborhoods on the unit sphere, across the azimuth seam.
    count = min(32, len(directions) - 1)
    distance, indices = cKDTree(directions).query(directions[ids], k=count + 1, workers=p.THREADS)
    if not np.array_equal(indices[:, 0], ids):
        raise ValueError("Target direction was not excluded")
    mean = np.bincount(inverse, weights=log_depth) / np.bincount(inverse)
    neighbors = mean[indices[:, 1:]]
    parts = [directions[ids]]
    for size in (8, 32):
        z = neighbors[:, :size]
        delta = directions[indices[:, 1 : size + 1]] - directions[ids, None]
        # Mean, spread and angular slope moments have no access to the target log range.
        residual = z - z.mean(1, keepdims=True)
        slope = (delta * residual[:, :, None]).mean(1)
        parts.extend([z.mean(1), z.std(1), distance[:, min(size, count)], slope])
    return np.column_stack(parts).astype(np.float32), log_depth[rows], True


def observations(obs, rows):
    context, target, available = rays(obs.xyz, rows)
    device = obs.features.device

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    # The native representation is observed evidence, never a predictor of the held-out range.
    appearance = torch.cat((obs.features[rows], obs.logits[rows]), 1)
    return appearance, tensor(context), tensor(target), available


def draw(host, frame, record):
    raw = p.read_normal_record(record)
    rows = p.normal_queries(frame, raw)
    obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
    if not np.array_equal(obs.ids[rows], raw["slots"][rows]) or not raw["normal"][rows].all():
        raise ValueError("Misaligned or ineligible training query")
    return (
        observations(obs, rows),
        torch.as_tensor(raw["allowed"][rows], device=obs.features.device),
        obs.ids[rows],
    )


def split_clusters(x, labels, total):
    """Deterministic divisive clustering. Keep admissible label sets intact.

    Split the group with most residual variation at the median along its
    highest-variance coordinate. No random centers or teacher assignments.
    """
    _, group = np.unique(labels, axis=0, return_inverse=True)
    groups = [np.flatnonzero(group == j) for j in range(group.max() + 1)]
    if not len(groups) <= total <= len(x):
        raise ValueError("Invalid template capacity")

    def variation(index):
        return x[index].var(0, dtype=np.float64) * len(index)

    variances = [variation(index) for index in groups]
    while len(groups) < total:
        costs = [v.sum() if len(i) > 1 else -1 for v, i in zip(variances, groups)]
        j = int(np.argmax(costs))
        idx = groups[j]
        order = idx[np.argsort(x[idx, variances[j].argmax()], kind="stable")]
        left, right = np.array_split(order, 2)
        groups[j] = left
        groups.append(right)
        variances[j] = variation(left)
        variances.append(variation(right))
    return groups


def normal_statistics(appearance, context, target, allowed, source, count=TEMPLATES):
    """Estimate a joint dictionary and the associated conditional return law on fit scans."""

    def standardize(x):
        location = x.mean(0)
        scale = x.std(0, unbiased=False)
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return (x - location) / scale, location, scale

    a, am, asd = standardize(appearance)
    c, cm, csd = standardize(context)
    # Residual in log metres relative to nearby rays. A fitted noise floor
    # keeps planar neighborhoods with identical ranges numerically well posed.
    floor = (target - context[:, 3]).abs().median().clamp_min(torch.finfo(target.dtype).eps)
    residual = (target - context[:, 3]) / torch.hypot(context[:, 4], floor)
    design = torch.cat((a / math.sqrt(a.shape[1]), c / math.sqrt(c.shape[1]), residual.asinh()[:, None]), 1)
    x = design.cpu().numpy()
    groups = split_clusters(x, allowed.cpu().numpy(), count)
    ids = np.empty(len(x), np.int64)
    landmarks = []
    for j, index in enumerate(groups):
        ids[index] = j
        block = x[index]
        landmarks.append(index[((block - block.mean(0)) ** 2).sum(1).argmin()])
    group = torch.as_tensor(ids, device=a.device)
    n = torch.bincount(group, minlength=count).float()

    def average(value):
        return torch.zeros((count, value.shape[1]), device=a.device).index_add_(0, group, value) / n[:, None]

    app, ctx, offset = average(a), average(c), average(residual[:, None])

    def width(values, centers):
        error = (values - centers[group]).square().mean(1, keepdim=True)
        # One pooled observation regularizes rare templates.
        return (
            ((average(error) * n[:, None] + error.mean()) / (n[:, None] + 1))
            .clamp_min(torch.finfo(a.dtype).eps)
            .sqrt()
        )

    profiles = average(allowed.float())
    profiles = profiles / profiles.sum(1, keepdim=True).clamp_min(1)
    return dict(
        app_mean=am,
        app_scale=asd,
        context_mean=cm,
        context_scale=csd,
        noise=floor,
        app=app,
        context=ctx,
        offset=offset,
        spread=width(residual[:, None], offset),
        radius=width(a, app),
        mass=n / n.sum(),
        profiles=profiles,
        sources=torch.as_tensor(source[landmarks], device=a.device),
        counts=n.long(),
    )


@torch.no_grad()
def enroll(host):
    samples = []
    for i, (frame, record) in enumerate(partitions()[0]):
        (a, c, z, available), mask, slots = draw(host, frame, record)
        if not available:
            raise ValueError("Enrollment requires surrounding observations")
        samples.append(
            (a.cpu(), c.cpu(), z.cpu(), mask.cpu(), np.column_stack((np.full_like(slots, frame), slots)))
        )
        if (i + 1) % 9 == 0:
            print("Enrollment scans", i + 1, flush=True)
    a, c, z, labels, source = zip(*samples)
    data = normal_statistics(
        torch.cat(a), torch.cat(c), torch.cat(z), torch.cat(labels), np.concatenate(source)
    )
    return {k: v.cpu() for k, v in data.items()}


def orthogonal(matrix, shift=0):
    """Rectangular cosine basis with distinct ordered channels, no random seed."""
    m, n = matrix.shape
    size = max(m, n)
    i = (torch.arange(m, dtype=torch.float64) + shift) % size
    j = torch.arange(n, dtype=torch.float64)
    basis = torch.cos((math.pi / size) * i[:, None] * (j + 0.5)) * math.sqrt(2 / size)
    basis[i == 0] /= math.sqrt(2)
    matrix.copy_(basis)


def squared_distance(x, y):
    return (x.square().sum(1, keepdim=True) + y.square().sum(1) - 2 * x @ y.T).clamp_min(0)


def explain(log_prior, appearance, geometry):
    """Exact variational identity for the same log partition used in deployment."""
    joint = log_prior - appearance - geometry
    score = -joint.logsumexp(1)
    log_q = joint + score[:, None]
    q = log_q.exp()
    parts = torch.stack(((q * appearance).sum(1), (q * geometry).sum(1), (q * (log_q - log_prior)).sum(1)), 1)
    return score, parts, q


class SERVE(nn.Module):
    """A shared template is a hypothesis about both appearance and measured range."""

    def __init__(self, statistics):
        super().__init__()
        for key, value in statistics.items():
            self.register_buffer(key, value)
        self.classes = self.profiles.shape[1]
        d = self.app.shape[1]
        c = self.context.shape[1]
        self.appearance_encoder = nn.Linear(d, WIDTH)
        self.geometry_encoder = nn.Linear(c + 2, WIDTH)
        self.template_encoder = nn.Linear(self.classes, WIDTH)
        self.context_encoder = nn.Sequential(
            nn.Linear(c, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
        )
        # A,T,G communicate within each real normal template. Across templates
        # the scene selects an explanation by a single normalized distribution.
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                WIDTH, HEADS, 3 * WIDTH, dropout=0.0, activation="gelu", batch_first=True, norm_first=True
            )
            for _ in range(DEPTH)
        )
        self.appearance_shift = nn.Linear(WIDTH, d, bias=False)
        self.context_key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ray_key = nn.Linear(WIDTH, 2 * WIDTH, bias=False)
        self.initialize()
        # Cosines alone can change relative odds by at most exp(2). A free
        # bilinear metric preserves the initial scores without that bound.
        self.routing = nn.Parameter(torch.eye(WIDTH))

    @torch.no_grad()
    def initialize(self):
        # Overwrite every constructor draw. Norms start at unit gain and
        # layer-dependent orthogonal projections break head/depth symmetry.
        for i, (name, v) in enumerate(self.named_parameters()):
            if v.ndim == 1:
                v.fill_(1 if name.endswith("weight") else 0)
            else:
                orthogonal(v, i)
                if "out_proj" in name or "linear2" in name:
                    v.div_(math.sqrt(2 * DEPTH))

    def dictionary(self):
        physical = torch.cat((self.context, self.offset.asinh(), self.spread.log()), 1)
        x = torch.stack(
            (
                self.appearance_encoder(self.app),
                self.template_encoder(self.profiles),
                self.geometry_encoder(physical),
            ),
            1,
        )
        for layer in self.layers:
            x = layer(x)
        a, t, g = x.unbind(1)
        centers = self.app + self.radius * self.appearance_shift(F.layer_norm(a, (WIDTH,))) / math.sqrt(WIDTH)
        keys = F.normalize(self.context_key(t))
        loc, scale = self.ray_key(g).chunk(2, 1)
        return centers, keys, F.normalize(loc), F.normalize(scale)

    def conditional(self, context, dictionary, available):
        # Context contains no center features, native predictions or center ranges.
        _, keys, location, scale = dictionary
        c = (context - self.context_mean) / self.context_scale
        query = F.normalize(self.context_encoder(c))
        prior = (
            self.mass.log()
            - squared_distance(c, self.context) / (2 * c.shape[1])
            + (query @ self.routing) @ keys.T
        )
        if not available:
            prior = self.mass.log().expand_as(prior)
        base = context[:, 3:4]
        width = torch.hypot(context[:, 4:5], self.noise)
        mu = base + width * (self.offset.T + self.spread.T * (query @ location.T))
        sigma = width * self.spread.T * (query @ scale.T).exp()
        return prior.log_softmax(1), mu, sigma

    def energies(self, appearance, context, target, available, dictionary):
        prior, mu, sigma = self.conditional(context, dictionary, available)
        a = (appearance - self.app_mean) / self.app_scale
        distance = squared_distance(a, dictionary[0]) / (a.shape[1] * self.radius.T.square())
        # Native class support is observed, never used to predict geometry.
        # For unmapped templates use the observed native distribution at enrollment.
        profile = torch.where(
            self.profiles.sum(1, keepdim=True) > 0,
            self.profiles,
            (self.app * self.app_scale + self.app_mean)[:, -self.classes :].softmax(1),
        )
        affinity = appearance[:, -self.classes :].softmax(1) @ profile.T
        ea = torch.log1p(distance) - affinity.clamp_min(torch.finfo(a.dtype).tiny).log()
        # Relative Student-t(3) density costs exclude the scale of the peak.
        # The proper training likelihood below keeps the scale normalizer.
        eg = (
            2 * torch.log1p(((target[:, None] - mu) / sigma).square() / 3)
            if available
            else torch.zeros_like(ea)
        )
        return prior, ea, eg, sigma

    def predict(self, obs, *, evidence=None):
        a, c, z, available = observations(obs, np.arange(len(obs.ids)))
        dictionary = self.dictionary()
        values = []
        trace = []
        for x, h, y in zip(a.split(4096), c.split(4096), z.split(4096)):
            prior, ea, eg, _ = self.energies(x, h, y, available, dictionary)
            score, parts, q = explain(prior, ea, eg)
            values.append(score)
            if evidence is not None:
                mass, ids = q.max(1)
                trace.append((parts, ids, mass, self.sources[ids]))
        if evidence is not None:
            evidence.update(
                {
                    k: torch.cat(v)
                    for k, v in zip(
                        ("components", "template", "responsibility", "source_frame_slot"), zip(*trace)
                    )
                }
            )
        return dict(score=torch.cat(values), logits=obs.logits, semantic=obs.logits.argmax(1), slots=obs.ids)

    def losses(self, batch, allowed):
        a, c, z, available = batch
        if not available:
            raise ValueError("Range supervision needs context")
        prior, ea, eg, sigma = self.energies(a, c, z, available, self.dictionary())
        joint = prior - ea - eg
        # Every inlier contributes normal support. Fine labels constrain
        # the posterior only where the allowed set has enrolled members.
        admissible = (allowed.float() @ self.profiles.T) > 0
        mapped = allowed.any(1)
        if (mapped & ~admissible.any(1)).any():
            raise ValueError("No template for a supervised class")
        log_q = joint.log_softmax(1)
        label = (
            -log_q[mapped].masked_fill(~admissible[mapped], -torch.inf).logsumexp(1).sum() / len(a)
            if mapped.any()
            else joint.new_zeros(())
        )
        density = prior - eg - sigma.log() - math.log(math.pi * math.sqrt(3) / 2)
        return dict(
            support=-joint.logsumexp(1).mean(), semantic=label, range_nll=-density.logsumexp(1).mean()
        )


def save_model(path, model, seed, steps, optimizer=None):
    tmp = path.with_suffix(".tmp")
    try:
        torch.save(
            dict(
                kind=KIND,
                model=model.state_dict(),
                host=p.HOST_SHA,
                seed=seed,
                steps=steps,
                optimizer=None if optimizer is None else optimizer.state_dict(),
            ),
            tmp,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def restore(saved, device):
    if saved.get("kind") != KIND or saved["host"] != p.HOST_SHA:
        raise ValueError("Expected an independent conditional-template checkpoint for the fixed host")
    state = saved["model"]
    model = SERVE({k: v for k, v in state.items() if "." not in k})
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


def run(args):
    p.configure_runtime()
    dest = args.destination
    if (
        args.steps < 0
        or not math.isfinite(args.seconds)
        or args.seconds <= 0
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or args.check < 0
        or (args.steps and args.check)
    ):
        raise ValueError(
            "Use nonnegative steps, a positive learning rate and time limit, and --steps 0 for checks"
        )
    p.disk_check(300_000_000, dest)
    dest.mkdir(parents=True, exist_ok=False)
    host = p.FrozenHost()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = restore(saved, "cuda")
        completed = saved["steps"]
        if completed and args.seed != saved["seed"]:
            raise ValueError("Resume the original draw stream")
    else:
        start = time.perf_counter()
        model = SERVE(enroll(host)).cuda()
        completed = 0
        save_model(dest / "initial.pt", model, args.seed, 0)
        print("Enrollment seconds", time.perf_counter() - start, flush=True)
    if not args.steps and not args.check:
        return
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    if completed:
        optimizer.load_state_dict(saved["optimizer"])
    fit = partitions()[1]
    history = []
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    gradients = {k: 0.0 for k in initial}
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(completed, completed + (args.check or args.steps)):
        if history and not args.check and time.perf_counter() - start >= args.seconds:
            break
        epoch, index = divmod(step, len(fit))
        order = np.random.default_rng([args.seed, epoch]).permutation(len(fit))
        frame, record = fit[order[index]]
        before = time.perf_counter()
        with torch.no_grad():
            batch, allowed, _ = draw(host, frame, record)
        torch.cuda.synchronize()
        ready = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        terms = model.losses(batch, allowed)
        loss = sum(terms.values())
        if not loss.isfinite():
            raise ValueError("Nonfinite training loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if not args.check:
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - before
        magnitudes = torch.stack([v.grad.norm() for v in model.parameters()]).tolist()
        for name, value in zip(initial, magnitudes, strict=True):
            gradients[name] = max(gradients[name], value)
        history.append(
            dict(
                frame=frame,
                queries=len(allowed),
                mapped=int(allowed.any(1).sum()),
                seconds=elapsed,
                input_seconds=ready - before,
                gradient_norm=norm.item(),
                **{k: v.item() for k, v in terms.items()},
            )
        )
        if len(history) == 1 or len(history) % 16 == 0:
            print("Backward checks" if args.check else "Updates", len(history), history[-1], flush=True)
    updates = {k: (v.detach() - initial[k]).norm().item() for k, v in model.named_parameters()}
    if args.check:
        if any(updates.values()) or not all(gradients.values()):
            raise ValueError("Backward check requires unchanged weights and gradient reach")
    else:
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("Nonfinite model parameters")
        save_model(dest / "model.pt", model, args.seed, completed + len(history), optimizer)
    report = dict(
        history=history,
        gradients=gradients,
        updates=updates,
        steps=0 if args.check else len(history),
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        parameters=sum(v.numel() for v in model.parameters()),
    )
    p.write_json(dest / ("check.json" if args.check else "fit.json"), report)
    print("Completed", report["steps"], "updates in", report["seconds"], "seconds")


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
    if native_output and (native_output.exists() or native_output.resolve() == output.resolve()):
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
    train = commands.add_parser(
        "train", help="Enroll from normal observations or continue a standalone model"
    )
    train.add_argument("destination", type=Path, nargs="?", default=p.ROOT / "assets/runs/candidate")
    train.add_argument("--checkpoint", type=Path)
    train.add_argument("--seed", type=int, default=207)
    train.add_argument(
        "--steps", type=int, default=270, help="Additional updates. Zero for enrollment or checks."
    )
    train.add_argument(
        "--check", type=int, default=0, metavar="DRAWS", help="Backward passes without updates"
    )
    train.add_argument("--seconds", type=float, default=1800)
    train.add_argument("--lr", type=float, default=1e-4)
    score = commands.add_parser("evaluate")
    score.add_argument("destination", type=Path)
    score.add_argument("--parent", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    for command in (score, predict):
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.command == "train":
        run(args)
    elif args.command == "evaluate":
        p.evaluate(load_model(args.checkpoint), args.checkpoint, args.destination, args.parent)
    else:
        predict_scan(load_model(args.checkpoint), args.scan, args.output, args.native_output)
