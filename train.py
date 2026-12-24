"""Run SERVE inference, validation or the final normal-only fitting stages."""

import argparse
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import prepare as p
from prepare import SEED, to_device, voxelize
from src.model import (
    Model,
    calibration,
    neighbor_design,
    paired_context_permutation,
    retrieval_score,
    ridge_predict,
)


class NeighborFit:
    """Predict the central joint representation from surrounding normal scene composition."""

    def __init__(self, split, *, refit_context=False):
        self.refit_context = refit_context
        self.fitting, self.calibration = split
        self.model = Model().cuda().eval().requires_grad_(False)

    def load_retained(self, weights):
        missing, extra = self.model.load_state_dict(weights, strict=False)
        context_keys = {"neighbor_weight", "neighbor_bias", "neighbor_quantiles"}
        conditional_keys = {"conditional." + k for k in self.model.conditional.state_dict()}
        missing_conditional = set(missing) & conditional_keys
        if missing_conditional and missing_conditional != conditional_keys:
            raise ValueError("Incomplete conditional reference state")
        fine_keys = {"fine_support." + k for k in self.model.fine_support.state_dict()}
        missing_fine = set(missing) & fine_keys
        if missing_fine and missing_fine != fine_keys:
            raise ValueError("Incomplete local feature support state")
        self.needs_fine_fit = bool(missing_fine)
        absent = set(missing) - {"view_affine"} - conditional_keys - fine_keys
        if extra or (absent and absent != context_keys):
            raise ValueError("Unexpected source for surrounding normal context")
        self.needs_context_fit = bool(absent) or self.refit_context
        self.needs_support_fit = bool(missing_conditional) or self.needs_context_fit
        self.needs_view_fit = "view_affine" in missing

    @torch.no_grad()
    def warmup(self):
        sample = to_device(self.fitting[0], "cuda")
        self.model.encode(sample, sample["queries"])

    def collect(self, dataset, frames, calibrating, *, references=False):
        designs, targets = [], []
        reference_ids, distances, classes, frame_ids = [], [], [], []
        for j in range(frames):
            frame = (2 * j + 1) * len(dataset) // (2 * frames)
            sample = dataset[frame]
            rng = np.random.default_rng([SEED, frame, 941])
            observed = None
            if calibrating:
                slots = rng.choice(sample["slot_count"], min(512, sample["slot_count"]), replace=False)
                ids = np.flatnonzero(sample["normal"].numpy() & np.isin(sample["slots"].numpy(), slots))
            else:
                eligible = np.flatnonzero(sample["allowed"].sum(1).numpy() == 1)
                if j % 2 == 0:
                    # Withhold complete central cells before encoding the surrounding scene.
                    xyz = sample["xyzi"][:, :3].numpy()
                    cells = np.floor(xyz / 0.75).astype(np.int64)
                    parity = cells[:, 0] % 2 + 2 * (cells[:, 1] % 2) + 4 * (cells[:, 2] % 2)
                    observed = parity != (j // 2) % 8
                    eligible = eligible[~observed[eligible]]
                ids = rng.choice(eligible, min(len(eligible), 1536), replace=False)
            if not len(ids):
                continue
            sample = to_device(sample, "cuda")
            encoded = self.model.encode(sample, torch.as_tensor(ids, device="cuda"))
            context_encoded = encoded
            if observed is not None:
                cropped = voxelize(sample["xyzi"].cpu().numpy()[observed])
                context_encoded = self.model.encode(to_device(cropped, "cuda"))
            designs.append(neighbor_design(sample, context_encoded, ids, observed))
            if references:
                joint = self.model.joint_features(encoded["appearance"], encoded["geometry"])
                _, idx = self.model.joint_memory(joint, references=True)
                reference_ids.append(idx.cpu())
                distances.append(torch.linalg.vector_norm(sample["xyzi"][ids, :3], dim=1).cpu())
                if calibrating:
                    classes.append(encoded["semantic"].argmin(1).cpu())
                frame_ids.append(torch.full((len(ids),), frame, dtype=torch.long))
            if not references or calibrating:
                targets.append(
                    torch.cat([F.normalize(encoded[key], dim=1) for key in ("appearance", "geometry")], dim=1)
                    .cpu()
                    .numpy()
                )
        if references:
            observations = (
                torch.from_numpy(np.concatenate(designs)).float().cuda(),
                torch.cat(distances).cuda(),
                torch.cat(reference_ids).cuda(),
                torch.cat(frame_ids).cuda(),
            )
            if calibrating:
                return (
                    *observations,
                    torch.cat(classes).cuda(),
                    torch.from_numpy(np.concatenate(targets)).cuda(),
                )
            return observations
        return np.concatenate(designs), np.concatenate(targets)

    @torch.no_grad()
    def step(self, step, elapsed):
        loss = self.fit_context()
        if self.needs_view_fit:
            self.fit_view_scale()
            self.stop_reason = "Completed sequence-held-out paired Appearance calibration"
        if self.needs_support_fit:
            loss = self.fit_support(128, 64)
            self.stop_reason = (
                "Completed conditional joint reference fit, normal probe stopping and calibration"
            )
        if self.needs_fine_fit:
            loss = self.fit_fine_support()
            self.stop_reason = "Completed local shape encoding, scene-conditioned local/joint support fit and normal calibration"
        return loss

    def fine_rows(self, dataset, frames, *, pairing=False, calibrating=False):
        rows = []
        for j in range(frames):
            frame = (2 * j + 1) * len(dataset) // (2 * frames)
            sample = dataset[frame]
            rng = np.random.default_rng([SEED, frame, 941])
            if calibrating:
                slots = rng.choice(sample["slot_count"], min(512, sample["slot_count"]), replace=False)
                ids = np.flatnonzero(sample["normal"].numpy() & np.isin(sample["slots"].numpy(), slots))
            elif pairing:
                eligible = np.flatnonzero(sample["allowed"].sum(1).numpy() == 1)
                ids = rng.choice(eligible, min(1536, len(eligible)), replace=False)
            else:
                ids = sample["queries"].numpy()
                if not (sample["allowed"][ids].sum(1) == 1).all():
                    raise ValueError("Local normal classes require singleton labels")
            if not len(ids):
                continue
            sample = to_device(sample, "cuda")
            idx = torch.as_tensor(ids, device="cuda")
            e = self.model.encode(sample, idx)
            a, b = e["shallow"], e["alternate_shallow"]
            f = torch.full_like(idx, frame)
            if not pairing:
                values = (a, b, sample["allowed"][idx].long().argmax(1), f)
            else:
                local = self.model.fine_support.local_id(a, b)
                joint = self.model.joint_features(e["appearance"], e["geometry"])
                dist, refs = self.model.joint_memory(joint, references=True)
                c = torch.as_tensor(neighbor_design(sample, e, ids), device="cuda", dtype=torch.float32)
                r = sample["xyzi"][idx, :3].norm(dim=1)
                scene, w = self.model.conditional.surprise(c, r, refs, weights=True)
                values = (local, refs, w, self.model.conditional.range_band(r))
                if calibrating:
                    target = torch.cat([F.normalize(e[k], dim=1) for k in ("appearance", "geometry")], 1)
                    quiet = self.model.neighbor_residual(c, target) <= self.model.neighbor_quantiles[3]
                    quiet &= (scene <= self.model.conditional.quantiles[3]) & (
                        dist <= self.model.score_quantiles[3, 3]
                    )
                    values += (quiet, e["semantic"].argmin(1), f)
            rows.append([v.cpu() for v in values])
        return [torch.cat(v).cuda() for v in zip(*rows)]

    def fit_fine_support(self, fit_frames=160, pair_frames=96, calibration_frames=64):
        head = self.model.fine_support
        loss = head.fit(*self.fine_rows(self.fitting, fit_frames))
        data = self.fine_rows(self.fitting, pair_frames, pairing=True)
        head.fit_pairing(*data)
        fit_count = len(data[0])
        del data
        k, refs, w, bands, quiet, cls, frames = self.fine_rows(
            self.calibration, calibration_frames, pairing=True, calibrating=True
        )
        score = head.pairing_surprise(k, refs, w, bands)
        q = torch.from_numpy(np.quantile(score.cpu().numpy(), [0.25, 0.5, 0.75, 0.99])).to(score.device)
        if not q.isfinite().all() or q[2] <= q[0] or q[3] <= 0:
            raise ValueError("Degenerate local/joint pairing calibration")
        head.quantiles.copy_(q)
        perm = paired_context_permutation(frames, cls, bands)
        wrong = head.pairing_surprise(k[perm], refs, w, bands)
        valid = quiet & (k != k[perm])
        print(
            "Local/joint fit/calibration queries",
            fit_count,
            len(k),
            "quantiles",
            q.tolist(),
            "held-out log probability gain",
            -score.mean().item(),
            "changed quiet pairs",
            int(valid.sum()),
            "matched/mismatched above q99",
            int((valid & (score > q[3])).sum()),
            int((valid & (wrong > q[3])).sum()),
            flush=True,
        )
        return loss

    def fit_support(self, fit_frames, calibration_frames):
        x, r, ids, frames = self.collect(self.fitting, fit_frames, False, references=True)
        loss = self.model.conditional.fit(x, r, ids, frames)
        fit_rows = len(x)
        del x, r, ids, frames
        c, d, refs, frames, classes, target = self.collect(
            self.calibration, calibration_frames, True, references=True
        )
        score = self.model.conditional.surprise(c, d, refs)
        q = torch.from_numpy(np.quantile(score.cpu().numpy(), [0.25, 0.5, 0.75, 0.99])).to(score.device)
        if not q.isfinite().all() or q[2] <= q[0] or q[3] <= 0:
            raise ValueError("Degenerate conditional support calibration")
        self.model.conditional.quantiles.copy_(q)
        # Only rearrange contexts of real inliers within a frame, predicted
        # class and physical range band. The target and its exact reference
        # distances stay fixed. Singleton strata provide no test of pairing.
        idx = paired_context_permutation(frames, classes, self.model.conditional.range_band(d))
        changed = (c != c[idx]).any(1)
        if not changed.any():
            raise ValueError("No distinct normal contexts for the pairing control")
        mismatch = self.model.conditional.surprise(c[idx], d, refs)
        linear_q99 = self.model.neighbor_quantiles[3]
        quiet = changed & (self.model.neighbor_residual(c, target) <= linear_q99)
        quiet &= self.model.neighbor_residual(c[idx], target) <= linear_q99
        logits, prior = self.model.conditional.logits(c, d)
        info = (F.log_softmax(logits, 1) - prior).gather(1, refs).mean()
        print(
            "Conditional reference fit/calibration queries",
            fit_rows,
            len(c),
            "quantiles",
            q.tolist(),
            "held-out log probability gain per reference",
            info.item(),
            flush=True,
        )
        print(
            "Within-frame/class/range changed pairs",
            int(changed.sum()),
            "matched/mismatched mean surprise",
            score[changed].mean().item(),
            mismatch[changed].mean().item(),
            "linear-inactive pairs",
            int(quiet.sum()),
            "matched/mismatched above normal q99",
            int((quiet & (score > q[3])).sum()),
            int((quiet & (mismatch > q[3])).sum()),
            flush=True,
        )
        return loss

    def fit_view_scale(self):
        # Transport the new radius into the native distance units in which the
        # retained downstream range correction and frame composition operate.
        native, paired, ambiguity, ranges = [], [], [], []
        for j in range(64):
            frame = (2 * j + 1) * len(self.calibration) // 128
            sample = self.calibration[frame]
            rng = np.random.default_rng([SEED, frame, 941])
            slots = rng.choice(sample["slot_count"], min(512, sample["slot_count"]), replace=False)
            ids = np.flatnonzero(sample["normal"].numpy() & np.isin(sample["slots"].numpy(), slots))
            if not len(ids):
                continue
            encoded = self.model.encode(to_device(sample, "cuda"), torch.as_tensor(ids, device="cuda"))
            appearance = encoded["appearance"]
            ranges.extend(np.linalg.norm(sample["xyzi"][ids, :3].numpy().astype(np.float64), axis=1))
            ambiguity.extend(self.model.semantic_ambiguity(encoded["semantic"]).cpu().numpy())
            native.extend(self.model.appearance_memory(appearance)[:, 0].cpu().numpy())
            distances = self.model.paired_distances(appearance, encoded["alternate_appearance"])
            paired.extend(retrieval_score(distances, self.model.appearance_memory.retrieval))
        q = np.quantile(np.column_stack((native, paired)), [0.25, 0.5, 0.75], axis=0)
        widths = q[2] - q[0]
        if not np.isfinite(q).all() or min(widths) <= 0:
            raise ValueError("Invalid paired Appearance distance calibration")
        scale = widths[0] / widths[1]
        self.model.view_affine.copy_(torch.tensor([scale, q[1, 0] - scale * q[1, 1]], dtype=torch.float64))
        # Propagate the change through the range correction. The paired ratio
        # estimates the change in spread on identical normal points per band.
        quant = self.model.score_quantiles.cpu().numpy()
        semantic = (np.asarray(ambiguity) - quant[0, 1]) / (quant[0, 2] - quant[0, 0])
        old = semantic + (np.asarray(native) - quant[1, 1]) / (quant[1, 2] - quant[1, 0])
        new = semantic + (np.asarray(paired) * scale + self.model.view_affine[1].item() - quant[1, 1]) / (
            quant[1, 2] - quant[1, 0]
        )
        before = calibration(np.asarray(ranges), old, "physical")
        after = calibration(np.asarray(ranges), new, "physical")
        ratio = np.asarray(after["scales"]) / before["scales"]
        self.model.range_scales.mul_(torch.from_numpy(ratio).to(self.model.range_scales))
        print("Paired/native normal range scale ratios", ratio.tolist(), flush=True)
        print(
            "Paired Appearance calibration",
            len(native),
            "queries; native/paired quartiles",
            q.tolist(),
            flush=True,
        )

    def fit_context(self):
        if not self.needs_context_fit:
            self.stop_reason = "Restored complete retained context predictor and calibration"
            return 0.0
        x, y = self.collect(self.fitting, 64, False)
        weight, bias = ridge_predict(x, y, slice(None), 0.01 * x.var(0).mean(), parameters=True)
        self.model.neighbor_weight.copy_(torch.from_numpy(weight))
        self.model.neighbor_bias.copy_(torch.from_numpy(bias))
        a, b = self.collect(self.calibration, 64, True)
        error = self.model.neighbor_residual(a, torch.from_numpy(b).cuda()).cpu().numpy()
        q = np.quantile(error, [0.25, 0.5, 0.75, 0.99])
        if not np.isfinite(q).all() or q[2] <= q[0]:
            raise ValueError("Degenerate neighbor conditional error")
        self.model.neighbor_quantiles.copy_(torch.from_numpy(q))
        print(
            "Surrounding context: fitting/calibration rows",
            len(x),
            len(a),
            "quantiles",
            q.tolist(),
            flush=True,
        )
        self.stop_reason = "Completed normal context ridge fit and sequence-held-out residual calibration"
        return float(np.square(x @ weight + bias - y).sum(1).mean())

    def finish(self):
        pass


def load_model(checkpoint):
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = Model().cuda().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model


def prepare_input(path):
    raw = Path(path).read_bytes()
    if not raw or len(raw) % 16:
        raise ValueError("Expected nonempty little-endian float32 XYZI records")
    points = np.frombuffer(raw, dtype="<f4").reshape(-1, 4)
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite scan")
    actual = np.any(points[:, :3] != 0, axis=1)
    inputs = p.to_device(p.voxelize(points[actual]), "cuda") if actual.any() else None
    return actual, inputs


@torch.inference_mode()
def predict(model, path):
    actual, inputs = prepare_input(path)
    result = np.zeros(len(actual), "<f4")
    if inputs is not None:
        result[actual] = model.predict(inputs)["score"].float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite prediction")
    return result


def refit(destination):
    if destination.exists():
        raise FileExistsError(destination)
    p.seed_all(p.SEED)
    torch.set_num_threads(p.THREADS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    experiment = NeighborFit(p.stu_normal_split())
    weights = torch.load(p.ROOT / "intermediate.pt", map_location="cpu", weights_only=True)
    experiment.load_retained(weights)
    if (
        experiment.needs_view_fit
        or experiment.needs_context_fit
        or not experiment.needs_support_fit
        or not experiment.needs_fine_fit
    ):
        raise ValueError("Unexpected intermediate checkpoint")
    experiment.warmup()
    experiment.step(0, 0)
    experiment.finish()
    with destination.open("xb") as handle:
        torch.save(experiment.model.state_dict(), handle)
    final = torch.load(p.ROOT / "model.pt", map_location="cpu", weights_only=True)
    state = experiment.model.cpu().state_dict()
    changed = [name for name in state if not torch.equal(state[name], final[name])]
    print(f"{len(state) - len(changed)}/{len(state)} tensors match the distributed final state.")
    if changed:
        raise ValueError("Refitted tensors differ: " + ", ".join(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    score = tasks.add_parser("predict", help="Score one XYZI scan in its original slot order")
    score.add_argument("scan", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("--checkpoint", type=Path, default=p.ROOT / "model.pt")
    tasks.add_parser("refit", help="Reproduce the final fitting stages").add_argument("checkpoint", type=Path)
    tasks.add_parser("validate", help="Run historical full-validation evaluation").add_argument(
        "directory", type=Path
    )
    args = parser.parse_args()
    with threadpool_limits(limits=p.THREADS):
        if args.task == "predict":
            scores = predict(load_model(args.checkpoint), args.scan)
            with args.output.open("xb") as handle:
                scores.tofile(handle)
        elif args.task == "validate":
            record = p.paper_config()
            p.validate(load_model(p.ROOT / "model.pt"), args.directory.resolve(), record)
        else:
            record = p.paper_config()
            if p.digest(p.ROOT / "intermediate.pt") != record["intermediate_sha256"]:
                raise ValueError("Intermediate weights changed")
            refit(args.checkpoint)
