"""AGFormer model and normal-only two-stage training on STU."""
import argparse
import copy
import math
import os
import tempfile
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


class AGFormer(nn.Module):
    def __init__(self, variant="agformer"):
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
            self.output = nn.Linear(16 if variant in ("appearance", "geometry") else 32, 32)
            self.flow = ConditionalFlow(32)
        if variant == "agformer":
            self.attention = JointAttention(16)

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


def gradients(model, sample, labels, teacher, semantic_weight, retain_weight):
    """Exact full-scan mean over labeled returns with bounded flow activation memory."""
    taps = model.encoder(sample)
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


def train(args):
    if min(args.frozen_epochs, args.joint_epochs) < 1:
        raise ValueError("Both training stages require at least one epoch")
    if not all(math.isfinite(x) and x > 0 for x in (args.head_lr, args.joint_lr,
                                                      args.semantic_weight, args.retain_weight)):
        raise ValueError("Learning rates and loss weights must be finite and positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    fit, calibration = p.stu_normal_split()
    model = AGFormer(args.variant)
    initialize(model)
    model.cuda()
    # Deterministic pretrained BN statistics and serialization for both sides
    # of the retention loss. Evaluation mode permits all encoder gradients.
    model.encoder.eval()
    teacher = copy.deepcopy(model.encoder).requires_grad_(False)
    counts = np.zeros(CLASSES, dtype=np.int64)
    rng = np.random.default_rng(p.SEED)
    for joint, epochs in ((False, args.frozen_epochs), (True, args.joint_epochs)):
        model.encoder.requires_grad_(joint)
        optimizer = torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],
                                      lr=args.joint_lr if joint else args.head_lr)
        for epoch in range(epochs):
            for idx in rng.permutation(len(fit)):
                raw = p.read_normal_record(fit[idx])
                labels = raw["fine"].astype(np.int64)
                valid = labels >= 0
                if not valid.any():
                    continue
                if not joint and epoch == 0:
                    counts += np.bincount(labels[valid], minlength=CLASSES)
                optimizer.zero_grad(set_to_none=True)
                loss = gradients(model, inputs(raw), torch.from_numpy(labels).cuda(),
                                 teacher if joint else None, args.semantic_weight, args.retain_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training objective")
                optimizer.step()
            print(f"{'joint' if joint else 'frozen'} epoch {epoch+1}/{epochs}", flush=True)
    threshold = calibrate(model.eval(), calibration)
    payload = dict(format="agformer-1", variant=args.variant, model=model.state_dict(),
                   threshold=threshold, class_counts=counts.tolist(),
                   settings={k:v for k,v in vars(args).items() if k != "output"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        torch.save(payload, path)
        os.link(path, args.output)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--variant", choices=VARIANTS, default="agformer")
    cli.add_argument("--frozen-epochs", type=int, required=True)
    cli.add_argument("--joint-epochs", type=int, required=True)
    cli.add_argument("--head-lr", type=float, default=.001)
    cli.add_argument("--joint-lr", type=float, default=.0001)
    cli.add_argument("--semantic-weight", type=float, default=1.)
    cli.add_argument("--retain-weight", type=float, default=1.)
    train(cli.parse_args())
