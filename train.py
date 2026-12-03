"""AGFormer model and normal-only two-stage training on STU."""
import argparse
import copy
import math
import os
import tempfile
import time
from importlib.metadata import version
import json
import inspect
import hashlib
import itertools
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

import prepare as p
from vendor.litept.model import LitePT
from vendor.litept.serialization.default import encode

VARIANTS = ("agformer", "appearance", "geometry", "independent", "concat")
CLASSES = len(set(p.STU_NORMAL_SEMANTICS.values()))


class Encoder(LitePT):
    """Decoder semantics and local sparse-convolution features on the same voxels."""

    def __init__(self):
        super().__init__(shuffle_orders=False, fp32_attention=True)

    def forward(self, sample):
        # The decoder mutates the skip Point. Capture its tensor before unpooling.
        local = []
        hook = self.enc.enc0.register_forward_hook(lambda module, args, point: local.append(point.feat))
        try:
            voxels = sample["voxel_xyzi"]
            decoded = super().forward(dict(coord=voxels[:, :3], feat=voxels,
                                           grid_coord=sample["grid"], grid_size=p.GRID_SIZE,
                                           offset=voxels.new_tensor([len(voxels)], dtype=torch.long)))
        finally:
            hook.remove()
        return decoded.feat, local[0]


class JointAttention(nn.Module):
    """One softmax over both modalities within Morton-ordered spatial windows."""
    window = 16

    def __init__(self, width):
        super().__init__()
        self.qkv = nn.Linear(width, 3 * width)
        self.position = nn.Linear(3, 4, bias=False)
        self.proj = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def attend(self, tokens, xyz):
        batch, size, _, width = tokens.shape
        flat = tokens.reshape(batch, 2 * size, width)
        q, k, v = self.qkv(flat).reshape(batch, 2 * size, 3, 4, width // 4).permute(2, 0, 3, 1, 4)
        # Per-head bias b(|x_i - x_j|) in sensor-frame meters, shared by A/G.
        bias = self.position((xyz[:, :, None] - xyz[:, None, :]).abs()).permute(0, 3, 1, 2)
        bias = bias.repeat_interleave(2, -1).repeat_interleave(2, -2)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        h = h.transpose(1, 2).reshape_as(flat)
        return self.norm(flat + self.proj(h)).reshape(batch * size, 2 * width)

    def forward(self, a, g, sample):
        code = encode(sample["grid"], depth=max(1, int(sample["grid"].max()).bit_length()))
        order = code[sample["inverse"]].argsort(stable=True)
        tokens = torch.stack((a, g), dim=1)[order]
        xyz = sample["xyzi"][order, :3]
        blocks = []
        for start in range(0, len(order), 128 * self.window):
            end = min(start + 128 * self.window, len(order))
            stop = end - (end - start) % self.window
            for left, right, size in ((start, stop, self.window), (stop, end, end - stop)):
                if right > left:
                    args = (tokens[left:right].reshape(-1, size, 2, a.shape[1]),
                            xyz[left:right].reshape(-1, size, 3))
                    blocks.append(checkpoint(self.attend, *args, use_reentrant=False)
                                  if torch.is_grad_enabled() else self.attend(*args))
        return torch.cat(blocks)[order.argsort()]


class ConditionalFlow(nn.Module):
    """Alternating affine couplings, feature-to-base direction and exact log determinant."""

    def __init__(self, dim):
        super().__init__()
        self.classes = nn.Embedding(CLASSES, 12)
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(dim // 2 + 12, 32), nn.SiLU(),
                                                  nn.Linear(32, dim)) for _ in range(4))

    def forward(self, z):
        x = z[:, None].expand(-1, CLASSES, -1)
        c = self.classes.weight.expand(len(z), -1, -1)
        logdet = z.new_zeros(len(z), CLASSES)
        for coupling in self.layers:
            a, b = x.chunk(2, dim=-1)
            logscale, shift = coupling(torch.cat((a, c), dim=-1)).chunk(2, dim=-1)
            logscale = logscale.tanh()
            x = torch.cat((b * logscale.exp() + shift, a), dim=-1)
            logdet = logdet + logscale.sum(-1)
        return logdet - .5 * (x.square() + math.log(2 * math.pi)).sum(-1)


class ClassGaussian(nn.Module):
    """Independent coordinates within a class, with learned means and log scales."""
    def __init__(self, width):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(CLASSES, width))
        self.log_scale = nn.Parameter(torch.zeros(CLASSES, width))

    def forward(self, z):
        residual = (z[:, None] - self.mean) * (-self.log_scale).exp()
        return -.5 * (residual.square() + 2*self.log_scale + math.log(2*math.pi)).sum(-1)


class AGFormer(nn.Module):
    def __init__(self, variant="agformer", *, legacy_single=False):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown AGFormer variant {variant}")
        self.variant = variant
        self.encoder = Encoder()
        if variant != "geometry":
            self.appearance = nn.Linear(72, 16)
        if variant != "appearance":
            self.geometry = nn.Linear(36 + 3, 16)
        if variant == "independent":
            self.flows = nn.ModuleList([ConditionalFlow(16), ConditionalFlow(16)])
        else:
            single = variant in ("appearance", "geometry")
            width = 16 if single and not legacy_single else 32
            self.output = nn.Linear(16 if single else 32, width)
            self.flow = ConditionalFlow(width)
        if variant == "agformer":
            self.attention = JointAttention(16)
            # Replace the density after initialization so all shared parameters
            # and the training RNG match the original joint model at each seed.
            self.flow = ClassGaussian(32)

    def represent(self, sample, taps):
        decoded, local = taps
        inverse = sample["inverse"]
        if self.variant != "geometry":
            a = self.appearance(decoded)[inverse]
        if self.variant != "appearance":
            g = self.geometry(torch.cat((local[inverse], sample["offset"]), -1))
        if self.variant == "appearance":
            return self.output(a)
        if self.variant == "geometry":
            return self.output(g)
        if self.variant == "agformer":
            return self.output(self.attention(a, g, sample))
        both = torch.cat((a, g), -1)
        return both if self.variant == "independent" else self.output(both)

    def likelihood(self, z):
        if self.variant == "independent":
            # p(A,G|k) = p(A|k) p(G|k), with no cross-modal transform.
            a, g = z.chunk(2, dim=-1)
            return self.flows[0](a) + self.flows[1](g)
        return self.flow(z)

    def forward(self, sample):
        z = self.represent(sample, self.encoder(sample))
        return torch.cat([self.likelihood(chunk) for chunk in z.split(512)])

    @torch.inference_mode()
    def predict(self, sample):
        best, semantic = self(sample).max(1)
        return dict(score=-best, semantic=semantic)


def initialize(model):
    if p.digest(p.INITIAL) != p.INITIAL_SHA:
        raise ValueError("Pretrained encoder source changed")
    state = torch.load(p.INITIAL, map_location="cpu", weights_only=True)["model"]
    prefix = "appearance.backbone."
    model.encoder.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})


def gradients(model, sample, labels, teacher, semantic_weight, retain_weight, taps=None):
    """Exact full-scan mean over labeled returns with bounded flow activation memory."""
    if taps is None:
        taps = model.encoder(sample)
    elif teacher is not None or any(t.requires_grad for t in model.encoder.parameters()):
        raise ValueError("Cached taps require a frozen encoder")
    valid = labels >= 0
    z = model.represent(sample, taps)[valid]
    truth = labels[valid]
    if not len(z):
        raise ValueError("No fine-class supervision in this scan")
    # Accumulate dL/dz for disjoint point chunks, then backpropagate through
    # the whole spatial graph once. Each chunk uses the full scan denominator.
    dz = torch.empty_like(z)
    objective = z.new_zeros(())
    for offset in range(0, len(z), 512):
        leaf = z[offset:offset + 512].detach().requires_grad_()
        logits = model.likelihood(leaf)
        y = truth[offset:offset + 512]
        nll = -logits.gather(1, y[:, None]).sum()
        loss = (nll + semantic_weight * F.cross_entropy(logits, y, reduction="sum")) / len(z)
        loss.backward()
        dz[offset:offset + len(leaf)] = leaf.grad
        objective += loss.detach()
    retain = z.new_zeros(())
    if teacher is not None:
        with torch.no_grad():
            anchors = teacher(sample)
        retain = sum(F.mse_loss(x, target) for x, target in zip(taps, anchors)) * retain_weight
        torch.autograd.backward((z, retain), (dz, None))
    else:
        z.backward(dz)
    return objective + retain.detach()


def inputs(raw):
    return p.to_device(p.voxelize(raw["xyzi"]), "cuda")


@torch.inference_mode()
def calibrate(model, records):
    scores = []
    for record in records:
        raw = p.read_normal_record(record)
        score = model.predict(inputs(raw))["score"].cpu().numpy()
        scores.append(score[raw["normal"]])
    values = np.concatenate(scores)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Calibration requires finite normal scores")
    return float(np.quantile(values, .99, method="higher"))


class FrozenTaps:
    """Lossless, per-scan voxel taps. Original inputs and labels remain authoritative."""
    def __init__(self, encoder, root):
        if encoder.training or any(t.requires_grad for t in encoder.parameters()):
            raise ValueError("Cache needs a frozen evaluation-mode encoder")
        fingerprint = hashlib.sha256()
        for k,t in encoder.state_dict().items():
            fingerprint.update(k.encode())
            fingerprint.update(t.detach().cpu().contiguous().numpy().tobytes())
        for file in sorted((p.ROOT/"vendor/litept").rglob("*.py")):
            fingerprint.update(file.read_bytes())
        for value in (inspect.getsource(type(encoder)), inspect.getsource(p.voxelize),
                      inspect.getsource(inputs), inspect.getsource(p.read_normal_record), p.GRID_SIZE,
                      torch.__version__, torch.version.cuda, torch.backends.cudnn.version(),
                      version("spconv-cu118"), version("cumm-cu118"), version("torch_scatter"),
                      torch.cuda.get_device_name(), torch.backends.cuda.matmul.allow_tf32,
                      torch.backends.cudnn.allow_tf32, torch.get_default_dtype()):
            fingerprint.update(repr(value).encode())
        self.directory = root / fingerprint.hexdigest()

    def path(self, record):
        return self.directory / (p.identity(record) + ".pt")

    @torch.no_grad()
    def populate(self, encoder, records):
        missing = [r for r in records if not self.path(r).is_file()]
        if not missing:
            return
        # One 72+36 channel FP32 pair per occupied voxel, bounded by raw slots.
        # Each new file is linked into place on the same volume, with no copy.
        def bound(r):
            return 432 * (p.data_path(r["scan"]).stat().st_size // 16) + 65536
        remaining = sum(map(bound, missing))
        p.disk_check(remaining, self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        for i, record in enumerate(missing):
            if i % 8 == 0:
                p.disk_check(remaining, self.directory)
            sample = inputs(p.read_normal_record(record))
            taps = [t.detach().cpu().contiguous().clone() for t in encoder(sample)]
            if [tuple(t.shape) for t in taps] != [(len(sample["grid"]), d) for d in (72,36)]:
                raise ValueError("Changed encoder taps require a new cache size estimate")
            if any(t.dtype != torch.float32 or not t.isfinite().all() for t in taps):
                raise ValueError("Expected finite FP32 encoder features")
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                path = Path(tmp.name)
            try:
                torch.save(taps, path)
                try:
                    os.link(path, self.path(record))
                except FileExistsError:
                    pass
            finally:
                path.unlink(missing_ok=True)
            remaining -= bound(record)

    def load(self, record):
        return tuple(t.cuda() for t in torch.load(self.path(record), mmap=True, weights_only=True))


@torch.inference_mode()
def normal_diagnostics(model, records):
    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    nll = 0.
    gram = None
    class_sums = None
    norm_sum = 0.
    for record in records:
        raw = p.read_normal_record(record)
        valid = raw["fine"] >= 0
        truth = raw["fine"][valid].astype(np.int64)
        sample = inputs(raw)
        z = model.represent(sample, model.encoder(sample))[torch.from_numpy(valid).cuda()]
        if not len(z):
            continue
        logits = torch.cat([model.likelihood(chunk) for chunk in z.split(512)])
        values = z.double()
        if gram is None:
            gram = values.new_zeros(z.shape[1], z.shape[1])
            class_sums = values.new_zeros(CLASSES, z.shape[1])
        gram += values.T @ values
        class_sums.index_add_(0, torch.from_numpy(truth).cuda(), values)
        norm_sum += values.norm(dim=1).sum().item()
        nll -= logits.gather(1, torch.from_numpy(truth).cuda()[:,None]).double().sum().item()
        pred = logits.argmax(1).cpu().numpy()
        confusion += np.bincount(CLASSES*truth+pred, minlength=CLASSES**2).reshape(CLASSES, CLASSES)
    union = confusion.sum(0) + confusion.sum(1) - confusion.diagonal()
    count = int(confusion.sum())
    if not count:
        raise ValueError("Normal diagnostics require at least one mapped point")
    center = class_sums.sum(0) / count
    covariance = gram / count - torch.outer(center, center)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    variance = eigenvalues.sum().item()
    positive = eigenvalues[eigenvalues > 0]
    proportions = positive / positive.sum() if len(positive) else positive
    rank = (-torch.dot(proportions, proportions.log())).exp().item() if len(positive) else 0.
    support = confusion.sum(1)
    present = support > 0
    weights = torch.from_numpy(support[present]).to(class_sums)
    means = class_sums[torch.from_numpy(present).cuda()] / weights[:, None]
    between = ((means-center).square().sum(1) * weights).sum().item() / count
    return dict(scans=len(records), points=count, nll=float(nll/count),
                miou=float(np.mean(confusion.diagonal()[union>0]/union[union>0])),
                latent=dict(dim=len(center), mean_norm=norm_sum/count, total_variance=variance,
                            effective_rank=rank, between_class_variance_fraction=between/variance if variance else None))


def model_revision(expected=None):
    """Allow unrelated commits while requiring the recorded model and preprocessing source."""
    revision = (subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=p.ROOT, text=True).strip()
                if expected is None else expected)
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Invalid model source revision")
    if subprocess.run(["git", "diff", "--quiet", revision, "--", "train.py", "prepare.py", "vendor/litept"],
                      cwd=p.ROOT).returncode:
        raise ValueError(f"Model source differs. Evaluate in a worktree at {revision}; commit model edits before training.")
    return revision


def train(args):
    wall_start = time.monotonic()
    revision = model_revision()
    screen = args.screen
    timed = screen or args.confirm
    if timed and (args.frozen_epochs is not None or args.joint_epochs is not None):
        raise ValueError("Screening uses the fixed time budget")
    if not timed and (not args.frozen_epochs or not args.joint_epochs or min(args.frozen_epochs, args.joint_epochs) < 1):
        raise ValueError("Both training stages require at least one epoch")
    if not all(math.isfinite(x) and x > 0 for x in (args.head_lr, args.joint_lr)):
        raise ValueError("Learning rates must be finite and positive")
    if not all(math.isfinite(x) and x >= 0 for x in (args.semantic_weight, args.retain_weight)):
        raise ValueError("Loss weights must be finite and nonnegative")
    scope = "screen" if screen else "dev-full"
    if args.output.exists() or (args.output.parent / scope).exists():
        raise FileExistsError(args.output)
    manifest = p.screen_population() if screen else p.development_population(p.load_manifest(p.VALIDATION, "val"))
    if args.reference is None:
        raise ValueError("Training trials require --reference to the original baseline normal cohort")
    if args.reference:
        metadata = json.loads((args.reference / "result.json").read_text())
        if (metadata.get("protocol") != "stu206-cohort-v2" or metadata.get("checkpoint_sha256") != p.BASELINE_SHA
                or not (args.reference/"normal_wrong.npy").is_file()):
            raise ValueError("Expected the original baseline STU 206 diagnostic cohort")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p.seed_all(args.seed)
    torch.set_num_threads(p.THREADS)
    fit, normal_val, calibration = p.stu_normal_split()
    model = AGFormer(args.variant)
    initialize(model)
    model.cuda()
    # Deterministic pretrained BN statistics and serialization for both sides
    # of the retention loss. Evaluation mode permits all encoder gradients.
    model.encoder.eval()
    cache = None
    if screen:
        model.encoder.requires_grad_(False)
        cache = FrozenTaps(model.encoder, p.ROOT / "assets/runs/frozen-taps")
        cache.populate(model.encoder, fit)
    initial_diagnostics = normal_diagnostics(model.eval(), normal_val)
    model.train()
    model.encoder.eval()
    teacher = copy.deepcopy(model.encoder).requires_grad_(False) if args.retain_weight and not screen else None
    counts = np.zeros(CLASSES, dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    visits = set()
    steps = [0, 0]
    torch.cuda.synchronize()
    start = time.monotonic()
    stages = [(False, args.frozen_epochs)]
    if not screen:
        stages.append((True, args.joint_epochs))
    for joint, epochs in stages:
        model.encoder.requires_grad_(joint)
        optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                                      lr=args.joint_lr if joint else args.head_lr)
        deadline = start + (p.SCREEN_SECONDS if screen else p.CONFIRM_SECONDS * (1 if joint else .5))
        for epoch in (itertools.count() if timed else range(epochs)):
            for idx in rng.permutation(len(fit)):
                raw = p.read_normal_record(fit[idx])
                labels = raw["fine"].astype(np.int64)
                valid = labels >= 0
                if not valid.any():
                    continue
                if idx not in visits:
                    visits.add(idx)
                    counts += np.bincount(labels[valid], minlength=CLASSES)
                optimizer.zero_grad(set_to_none=True)
                loss = gradients(model, inputs(raw), torch.from_numpy(labels).cuda(),
                                 teacher if joint else None, args.semantic_weight, args.retain_weight,
                                 cache.load(fit[idx]) if cache is not None else None)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training objective")
                optimizer.step()
                steps[int(joint)] += 1
                if timed:
                    torch.cuda.synchronize()
                    if time.monotonic() >= deadline:
                        break
            if timed and time.monotonic() >= deadline:
                break
            print(f"{'joint' if joint else 'frozen'} epoch {epoch+1}/{epochs}", flush=True)
    torch.cuda.synchronize()
    training_seconds = time.monotonic() - start
    if any(steps[int(joint)] == 0 for joint, _ in stages):
        raise RuntimeError("No supervised optimizer update in a training stage")
    if screen:
        # Deployment calibration uses all 682 records in a full-budget run.
        calibration = [calibration[(2*j+1)*len(calibration)//16] for j in range(8)]
    diagnostics = normal_diagnostics(model.eval(), normal_val)
    threshold = calibrate(model, calibration)
    payload = dict(format="agformer-2", source_commit=revision, variant=args.variant, model=model.state_dict(),
                   initial_normal_validation=initial_diagnostics, normal_validation=diagnostics, threshold=threshold, class_counts=counts.tolist(),
                   settings={k:v for k,v in vars(args).items() if k not in ("output", "reference")},
                   steps=steps, training_seconds=training_seconds, calibration_scans=len(calibration))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        torch.save(payload, path)
        os.link(path, args.output)
    finally:
        path.unlink(missing_ok=True)
    from serve.evaluate import evaluate
    destination = args.output.parent / scope
    result = evaluate(model, manifest, destination, reference=args.reference)
    result.update(initial_normal_validation=initial_diagnostics, normal_validation=diagnostics, level="L1" if screen else "L2" if args.confirm else "L3",
                  budget=p.trial_budget(vars(args)),
                  training_seconds=training_seconds, steps=steps, seed=args.seed,
                  parameters=sum(t.numel() for t in model.parameters()),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  checkpoint_sha256=p.digest(args.output),
                  commit=revision, total_seconds=time.monotonic()-wall_start,
                  runtime=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                               cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                               packages={name: version(name) for name in ("spconv-cu118","torch_scatter","numpy","scikit-learn")}))
    p.write_json(destination / "result.json", result)
    print(f"{scope}_AP: {result['metrics']['AP']:.6f}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--variant", choices=VARIANTS, default="agformer")
    cli.add_argument("--frozen-epochs", type=int)
    cli.add_argument("--joint-epochs", type=int)
    cli.add_argument("--head-lr", type=float, default=.001)
    cli.add_argument("--joint-lr", type=float, default=.0001)
    cli.add_argument("--semantic-weight", type=float, default=1.)
    cli.add_argument("--retain-weight", type=float, default=1.)
    levels = cli.add_mutually_exclusive_group()
    levels.add_argument("--confirm", action="store_true", help="Run the 30-minute Dev-Full confirmation protocol")
    levels.add_argument("--screen", action="store_true", help="Run a fixed-budget trial and evaluate the screening population")
    cli.add_argument("--seed", type=int, default=p.SEED)
    cli.add_argument("--reference", type=Path, help="Baseline evaluation directory for fixed ID-Wrong groups")
    train(cli.parse_args())
