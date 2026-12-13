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

KIND = "shared-support"
DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/cdf/model.pt"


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


def outer_context(features, indices, valid):
    """Keep the neighbor reduction intact and bound the gather by query rows."""
    return torch.cat(
        [
            (features[ids] * mask[:, :, None]).sum(1)
            / mask.sum(1, keepdim=True).clamp_min(1)
            for ids, mask in blocks((indices, valid))
        ]
    )


def observations(obs, rows):
    """Measure a local surface before scoring. No scores are spatially filtered.

    The patch includes the query and logarithmically many metric neighbors
    (a connectivity-scale neighborhood, not an estimated object boundary).
    Surface scatter is a conditioning variable. No direction of normality
    is assumed for nonplanarity. Features come from the disjoint outer
    neighborhood to avoid using the same point's semantic representation
    to explain away its low support.
    """
    xyz = obs.xyz
    device = obs.features.device
    if not len(xyz) or not len(rows):
        raise ValueError("Empty surface")
    radius = np.linalg.norm(xyz[rows].astype(np.float64), axis=1)
    if not np.all(np.isfinite(radius) & (radius > 0)):
        raise ValueError("Invalid return range")
    count = min(len(xyz), 1 + math.ceil(math.log(len(xyz))))
    size = min(len(xyz), count * 2)
    ids = cKDTree(xyz).query(xyz[rows], k=list(range(1, size + 1)), workers=p.THREADS)[
        1
    ]
    # Put the query in the inner patch even in the presence of exact ties.
    missing = ~(ids[:, :count] == np.asarray(rows)[:, None]).any(1)
    ids[missing, count - 1] = np.asarray(rows)[missing]
    index = torch.as_tensor(ids[:, :count], device=device)
    points = torch.as_tensor(xyz, device=device, dtype=torch.float64)[index]
    delta = points - points.mean(1, keepdim=True)
    cov = delta.transpose(1, 2) @ delta / count
    # Batched CUDA eigensolvers for tiny matrices can synchronize per patch.
    eigen = np.linalg.eigvalsh(cov.cpu().numpy())
    scatter = torch.as_tensor(eigen[:, 0].clip(min=0) ** 0.5, device=device)
    logits = obs.logits.double()
    strongest = logits.amax(1)
    contrast = strongest - logits.mean(1)
    marks = torch.stack((contrast[index].mean(1), strongest[index].mean(1)), 1)
    geometry = np.column_stack((xyz[rows] / radius[:, None], np.log(radius)))
    if size > count:
        outer = torch.as_tensor(ids[:, count:], device=device)
        valid = outer != torch.as_tensor(rows, device=device)[:, None]
        context = outer_context(obs.features, outer, valid)
    else:
        context = obs.features.new_zeros((len(rows), obs.features.shape[1]))
    x = torch.cat(
        (
            torch.as_tensor(geometry, device=device, dtype=torch.float32),
            scatter[:, None].float(),
            context,
        ),
        1,
    )
    return x, marks, obs.logits[rows]


def moments(x, marks, logits, allowed):
    """Accumulate class masses and joint second moments over normal queries."""
    mask = allowed | ~allowed.any(1, keepdim=True)
    weights = logits.double().masked_fill(~mask, -torch.inf).softmax(1)
    block = torch.cat((weights, x.double(), marks.double()), 1)
    gram = block.T @ block
    k = weights.shape[1]
    gram[:k, :k] = torch.diag(weights.sum(0))
    return gram


class SERVE(nn.Module):
    """Conditional joint CDF of observed surface support, mixed over semantic templates."""

    def __init__(self, features, classes, references, width=256, depth=6):
        super().__init__()
        self.config = dict(
            features=features,
            classes=classes,
            references=references,
            width=width,
            depth=depth,
        )
        self.classes = classes
        d = features + 5
        self.register_buffer("center", torch.zeros(d))
        self.register_buffer("unit", torch.ones(d))
        self.register_buffer(
            "thresholds", torch.zeros(references, 2, dtype=torch.float64)
        )
        self.register_buffer("axis", torch.zeros(2, dtype=torch.float64))
        self.gate = nn.Linear(d, classes)
        self.location = nn.Parameter(torch.zeros(classes, 1))
        self.log_scale = nn.Parameter(torch.zeros(classes, 1))

        # Two deterministic residual branches start with zero correction.
        # The output predicts class odds and conditional location/scale per class.
        def branch():
            return nn.Sequential(
                nn.Linear(d, width),
                *[Residual(width) for _ in range(depth)],
                nn.LayerNorm(width),
                nn.Linear(width, classes * 3),
            )

        self.plus = branch()
        self.minus = branch()
        with torch.no_grad():
            self.gate.weight.zero_()
            self.gate.bias.zero_()
            for i, (name, v) in enumerate(self.plus.named_parameters()):
                if v.ndim == 1:
                    v.fill_(1 if name.endswith("weight") else 0)
                else:
                    orthogonal(v, i)
                    if ".net.3." in name:
                        v.div_(math.sqrt(depth))
            self.minus.load_state_dict(self.plus.state_dict())

    @torch.no_grad()
    def install(self, gram, thresholds):
        """Pooled within-class LDA gate, moment-matched logistic marginals."""
        k = self.classes
        gram = gram.cpu().double()
        count = gram.diagonal()[:k]
        if not (count > 0).all():
            raise ValueError("Missing normal class mass")
        prior = count / count.sum()
        avg = gram[:k, k:] / count[:, None]
        mu = avg[:, :-2]
        center = prior @ mu
        second = gram[k:-2, k:-2] / count.sum()
        unit = (second.diag() - center.square()).clamp_min(0).sqrt()
        unit[unit == 0] = 1
        within = (second - mu.T @ (mu * prior[:, None])) / unit[:, None] / unit[None, :]
        standardized = (mu - center) / unit
        # Use physical context for the initial prior. Native surroundings
        # are correlated with the event, so let held-out comparisons test
        # their incremental value during joint training.
        weight = torch.zeros_like(standardized)
        weight[:, :5] = torch.linalg.lstsq(
            within[:5, :5], standardized[:, :5].T, driver="gelsd"
        ).solution.T
        self.gate.weight.copy_(weight)
        self.gate.bias.copy_(prior.log() - 0.5 * (standardized * weight).sum(1))
        self.center.copy_(center)
        self.unit.copy_(unit)
        # Contrast and absolute support share the same winning logit.
        # Measure their common direction in native log units once, using
        # every fit return. Orient it toward increasing support and keep
        # this event definition fixed during conditional learning.
        mean_marks = avg[:, -2:]
        population = prior @ mean_marks
        second_marks = gram[-2:, -2:] / count.sum()
        cov = second_marks - torch.outer(population, population)
        axis = torch.linalg.eigh(cov).eigenvectors[:, -1]
        axis = axis * axis[0].sign()
        if not (axis > 0).all():
            raise ValueError("No common direction of normal support")
        self.axis.copy_(axis)
        locations = mean_marks @ axis
        self.location.copy_(locations[:, None])
        variance = axis @ second_marks @ axis - prior @ locations.square()
        if not (variance > 0).all():
            raise ValueError("Degenerate normal marks")
        self.log_scale.copy_((variance * 3).sqrt().log() - math.log(math.pi))
        self.thresholds.copy_(thresholds)
        if not all(torch.isfinite(v).all() for v in self.state_dict().values()):
            raise ValueError("Nonfinite initialization")

    def template(self, x):
        z = (x - self.center) / self.unit
        change = (self.plus(z) - self.minus(z)).reshape(len(x), self.classes, 3)
        prior = (self.gate(z) + change[:, :, 0]).double().log_softmax(1)
        scale = self.log_scale.double().exp()
        location = self.location.double() + scale * change[:, :, 1:2]
        width = scale * F.softplus(change[:, :, 2:].double()) / math.log(2)
        return prior, location, width

    def forward(self, batch, allowed=None, *, threshold=None, explain=False):
        x, marks, _ = batch
        prior, location, width = self.template(x)
        query = marks if threshold is None else threshold
        level = (query * self.axis).sum(1, keepdim=True)
        z = (level[:, None, :] - location) / width
        log_pass = F.logsigmoid(z)
        joint = prior + log_pass.sum(2)
        score = -joint.logsumexp(1)
        if allowed is not None:
            if threshold is None:
                raise ValueError("Comparison needs an independent threshold")
            fail = F.logsigmoid(-z.squeeze(2))
            event = (marks * self.axis).sum(1) <= level[:, 0]
            observed = torch.where(event[:, None], joint, prior + fail)
            nll = -observed.logsumexp(1)
            mask = allowed | ~allowed.any(1, keepdim=True)
            label = -observed.log_softmax(1).masked_fill(~mask, -torch.inf).logsumexp(1)
            return nll.sum(), label.sum()
        if not explain:
            return score
        posterior = joint.log_softmax(1)
        r = posterior.exp()
        costs = torch.cat(
            (
                -(r[:, :, None] * log_pass).sum(1),
                (r * (posterior - prior)).sum(1, keepdim=True),
            ),
            1,
        )
        return dict(
            score=score,
            components=costs,
            marks=marks,
            projected=marks * self.axis,
            normal_weights=prior.exp(),
            support=log_pass.exp(),
            posterior=r,
            template=r.argmax(1),
            responsibility=r.amax(1),
        )

    def predict(self, obs, *, evidence=None):
        batch = observations(obs, np.arange(len(obs.ids)))
        chunks = [self(b, explain=evidence is not None) for b in blocks(batch)]
        if evidence is None:
            score = torch.cat(chunks)
        else:
            data = {key: torch.cat([v[key] for v in chunks]) for key in chunks[0]}
            score = data.pop("score")
            evidence.update(data)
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
    batch = observations(obs, rows)
    targets = raw["allowed"][rows]
    return batch, torch.as_tensor(targets, device=obs.features.device)


def epoch_order(size, seed, epoch):
    return np.random.default_rng([seed, epoch]).permutation(size)


def objective(model, sample, backward, *, fit_index=None, epoch=0, seed=p.SEED):
    batch, labels = sample
    n = len(labels)
    total = labels.new_zeros(2, dtype=torch.float64)
    if not n or any(len(x) != n for x in batch):
        raise ValueError("Missing observations or targets")
    # Independent comparison levels from other fit scans. Probe draws are
    # fixed across epochs and never use probe marks as thresholds.
    refs = model.thresholds
    if fit_index is not None:
        refs = torch.cat((refs[:fit_index], refs[fit_index + 1 :]))
    rng = np.random.default_rng(
        [seed, epoch, 0 if fit_index is None else fit_index + 1]
    )
    levels = refs[rng.integers(len(refs), size=n)]
    for x, marks, logits, allowed, level in blocks((*batch, labels, levels)):
        loss = torch.stack(model((x, marks, logits), allowed, threshold=level))
        total += loss.detach().double()
        if backward:
            (loss.sum() / n).backward()
    if not total.isfinite().all():
        raise ValueError("Nonfinite objective")
    return np.array([n, *total.tolist()])


@torch.no_grad()
def validation(model, host):
    model.eval()
    count, joint, semantic = sum(
        objective(model, stu_batch(host, r), False)
        for _, r in p.normal_populations()[1]
    )
    model.train()
    return dict(
        count=int(count), nll=float(joint / count), semantic=float(semantic / count)
    )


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
    if (
        saved.get("kind") != KIND
        or saved["host"] != p.HOST_SHA
        or saved.get("stage") not in ("initial", "stu")
        or (saved["stage"] == "initial" and saved.get("steps") != 0)
    ):
        raise ValueError("Expected an STU detector checkpoint with the fixed host")
    model = SERVE(**saved["config"])
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval()


def load_model(path=DEFAULT_CHECKPOINT, *, device="cuda"):
    p.configure_runtime()
    return restore(torch.load(path, map_location="cpu", weights_only=True), device)


@torch.no_grad()
def initialize(host):
    fit = p.normal_populations()[0]
    gram = 0
    anchors = []
    count = 0
    for i, (_, record) in enumerate(fit):
        (x, marks, logits), allowed = stu_batch(host, record)
        gram = gram + moments(x, marks, logits, allowed)
        # One equal-mass quadrature node per fit scan. Stratify the
        # within-scan rank across scans. All points contribute to the fit.
        anchors.append(marks[((2 * i + 1) * len(marks)) // (2 * len(fit))].clone())
        count += len(x)
        if (i + 1) % 25 == 0:
            print("Normal statistics", i + 1, flush=True)
    model = SERVE(x.shape[1] - 5, logits.shape[1], len(fit)).to(x.device)
    model.install(gram, torch.stack(anchors))
    return model, count


@torch.no_grad()
def beam_probe(model, host):
    """Paper-style resolution diagnostic, restricted to the first normal probe.

    Independently re-encode four interleaved views and scatter using the
    original slots. This holds identity fixed, not field of view matching.
    """
    frame, record = p.normal_populations()[1][0]
    raw = p.read_normal_record(record)
    if raw["slot_count"] != 128 * 1024:
        raise ValueError("Unrecognized STU probe layout")
    slots = raw["slots"]
    scores = np.full(raw["slot_count"], np.nan)

    accounting = {}

    def score(ids, native=False):
        obs = p.adapted_observations(host, raw["xyzi"][ids], slots[ids])
        evidence = {} if native else None
        out = model.predict(obs, evidence=evidence)
        if native:
            difference = evidence["components"].sum(1) - out["score"]
            torch.testing.assert_close(
                evidence["components"].sum(1), out["score"], rtol=1e-6, atol=1e-5
            )
            accounting["max_abs_error"] = difference.abs().max().item()
        if not np.array_equal(out["slots"], slots[ids]) or not torch.equal(
            obs.logits, out["logits"]
        ):
            raise ValueError("Native identity changed under beam thinning")
        return out["score"].cpu().numpy()

    native = score(np.arange(len(slots)), native=True)
    for phase in range(4):
        ids = np.flatnonzero((slots // 1024) % 4 == phase)
        if not np.isnan(scores[slots[ids]]).all():
            raise ValueError("Duplicate probe observation")
        scores[slots[ids]] = score(ids)
    thin = scores[slots]
    if not np.isfinite(native).all() or not np.isfinite(thin).all():
        raise ValueError("Missing or nonfinite paired score")
    normal = raw["normal"]
    delta = thin[normal] - native[normal]
    return dict(
        frame=frame,
        accounting=accounting,
        observed=len(slots),
        eligible=int(normal.sum()),
        mean_native=float(native[normal].mean()),
        mean_thin=float(thin[normal].mean()),
        median_absolute_shift=float(np.median(np.abs(delta))),
        score_correlation=float(np.corrcoef(native[normal], thin[normal])[0, 1]),
    )


@torch.no_grad()
def normal_probe(model, host):
    """Pair the intact context with within-frame channel permutations.

    Keep targets, comparison levels and all other channels fixed. These
    interventions test conditional prediction, not anomaly performance.
    """
    result = []
    for frame, r in p.normal_populations()[1]:
        sample = stu_batch(host, r)
        (x, marks, logits), labels = sample
        n, nll, ce = objective(model, sample, False)
        ids = np.random.default_rng([p.SEED, frame]).permutation(len(x))
        controls = {}
        for name, cols in (
            ("physical", slice(None, 5)),
            ("appearance", slice(5, None)),
        ):
            shuffled = x.clone()
            shuffled[:, cols] = x[ids, cols]
            _, loss, semantic = objective(
                model, ((shuffled, marks, logits), labels), False
            )
            controls[name] = dict(nll=loss / n, semantic=semantic / n)
        data = [model(b, explain=True) for b in blocks(sample[0])]
        scores = torch.cat([b["score"] for b in data])
        costs = torch.cat([b["components"] for b in data])
        torch.testing.assert_close(scores, costs.sum(1))
        if not scores.isfinite().all():
            raise ValueError("Nonfinite normal score")
        # Partition the most extreme normal scores using the strict
        # benchmark budget for diagnostics only, never deployment.
        tail = costs[scores.topk(math.ceil(n / 10000)).indices]
        result.append(
            dict(
                frame=frame,
                points=int(n),
                nll=nll / n,
                semantic=ce / n,
                mean_score=scores.mean().item(),
                shuffled=controls,
                tail_components=tail.sum(0).tolist(),
                tail_points=len(tail),
            )
        )
    return result


def score_gradients(model, sample):
    """Check the actual readout independently of the training loss."""
    x, marks, logits = next(blocks(sample[0]))
    x = x.detach().requires_grad_()
    marks = marks.detach().requires_grad_()
    score = model((x, marks, logits))
    dx, dm, *grads = torch.autograd.grad(score.mean(), (x, marks, *model.parameters()))
    if not all(
        g.isfinite().all() and g.abs().max() > 0 for g in (dx[:, :5], *dm.T, *grads)
    ):
        raise ValueError("Nonfinite or disconnected deployment path")
    return dict(
        points=len(x),
        tensors=len(grads),
        physical=dx[:, :5].norm().item(),
        appearance=dx[:, 5:].norm().item(),
        marks=dm.norm(dim=0).tolist(),
    )


def check(args, host):
    """Exercise the actual data and backward paths without creating an optimizer."""
    start = time.perf_counter()
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if saved["stage"] != "initial" or saved["steps"] != 0:
            raise ValueError("Expected a zero-update checkpoint")
        model = restore(saved, "cuda").train()
        count = saved.get("coordinate_points")
    else:
        model, count = initialize(host)
    elapsed = time.perf_counter() - start
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    reach = set()
    report = dict(
        steps=0,
        coordinate_points=count,
        coordinate_seconds=elapsed if not args.checkpoint else None,
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        parameters=sum(v.numel() for v in initial.values()),
    )
    torch.cuda.reset_peak_memory_stats()
    fit = p.normal_populations()[0]
    history = []
    order = epoch_order(len(fit), args.seed, 0)
    for idx in order[: args.check]:
        start = time.perf_counter()
        model.zero_grad(set_to_none=True)
        sample = stu_batch(host, fit[idx][1])
        torch.cuda.synchronize()
        ready = time.perf_counter()
        n, joint, semantic = objective(
            model, sample, True, fit_index=int(idx), seed=args.seed
        )
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        torch.cuda.synchronize()
        history.append(
            dict(
                index=int(idx),
                points=int(n),
                nll=joint / n,
                semantic=semantic / n,
                gradient_norm=norm.item(),
                seconds=time.perf_counter() - start,
                input_seconds=ready - start,
            )
        )
        print("STU", history[-1], flush=True)
        reach.update(
            k
            for k, v in model.named_parameters()
            if v.grad is not None and v.grad.abs().max().item() > 0
        )
    report.update(
        history=history, scans=len(fit), score_gradients=score_gradients(model, sample)
    )
    if reach != initial.keys() or any(
        not torch.equal(v, initial[k]) for k, v in model.named_parameters()
    ):
        raise ValueError(
            f"Unexpected update or disconnected gradients: {initial.keys() - reach}"
        )
    report.update(
        gradient_tensors=len(reach), peak_cuda_bytes=torch.cuda.max_memory_allocated()
    )
    report["beam_probe"] = beam_probe(model.eval(), host)
    if not args.checkpoint:
        save(
            args.destination / "initial.pt",
            model,
            "initial",
            steps=0,
            coordinate_points=count,
        )
    report["probe"] = normal_probe(model, host)
    p.write_json(args.destination / "check.json", report)


def train(args, host):
    """One step per complete scan. Resume at a scan boundary in the same stream."""
    dest = args.destination
    stage = "stu"
    if args.resume:
        checkpoint = dest / "last.pt"
    else:
        checkpoint = args.checkpoint
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("stage") != (stage if args.resume else "initial") or (
        not args.resume and ("optimizer" in saved or saved["steps"] != 0)
    ):
        raise ValueError("Expected a zero-update initialization or STU resume state")
    model = restore(saved, "cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    epoch = index = steps = 0
    best = None
    totals = np.zeros(3)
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
    fit = p.normal_populations()[0]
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
        best = before
        save(dest / "model.pt", model, stage, steps=0)
        persist(False)
    while epoch < args.epochs:
        order = epoch_order(len(fit), args.seed, epoch)
        while index < len(order):
            optimizer.zero_grad(set_to_none=True)
            totals += objective(
                model,
                stu_batch(host, fit[order[index]][1]),
                True,
                fit_index=int(order[index]),
                epoch=epoch,
                seed=args.seed,
            )
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            index += 1
            steps += 1
            if steps % 100 == 0 or index == len(order):
                print(
                    stage,
                    epoch + 1,
                    index,
                    len(order),
                    "NLL",
                    totals[1] / totals[0],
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
                stu_points=int(totals[0]),
                nll=float(totals[1] / totals[0]),
                semantic=float(totals[2] / totals[0]),
            )
        )
        print(history[-1], flush=True)
        # A better semantic classifier alone must never promote a checkpoint
        # with worse conditional event probabilities.
        improved = (
            probe["nll"] < best["nll"]
            and probe["nll"] + probe["semantic"] < best["nll"] + best["semantic"]
        )
        if improved:
            best = probe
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
            cmd.add_argument("--checkpoint", type=Path)
            cmd.add_argument("--check", type=int, default=8, metavar="SCANS")
        else:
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
