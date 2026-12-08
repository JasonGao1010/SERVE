"""Check the deployed model against the archived Native R3 or trained physical-anchor function."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare as p
import train


# The region-repeat KEEP at this revision records both of these SHA-256 values.
REVISION = "5c035534fa5566833b0eb5e41a813d0b8a1c0c80"
CHECKPOINT_SHA = "d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33"
SCORES_SHA = "bcf008b12076b66a41c7b8b4a7866982c3e079437df1c2e2dd2fc4aa0e20a066"
ANCHORED_REVISION = "ddc61ca285f879a67a5a2e8c6d9ff2a35d35afa2"
ANCHORED_SHA = "e5d0084cfdfc5959fe611fa3ddb3fa8daaba6b3e9eee1d9011cd0e2d8de564b4"
ANCHORED_SCORES = "9972adecedb0e656af61e8fd6fc3d0143264d29effb8fd22e1c535baf68ae25b"
CONTRAST_REVISION = "f92a3248373861fafc462b546e885696b66afa56"
CONTRAST_SHA = "fc25940a2dc2fa305195028ced002d1562d63995beef977b8f81fdc35e35bc0b"
CONTRAST_SCORES = "147b24f4180b5c43d396e890efbe164d357a0fd2a84284c3f9b808509e08d31f"


def historical_model(revision=REVISION, checkpoint=train.APPEARANCE_SOURCE, checkpoint_sha=CHECKPOINT_SHA):
    """Use a fixed Git object as an independent test oracle, including its own retrieval and readout."""
    if p.digest(checkpoint) != checkpoint_sha:
        raise ValueError("Historical reference checkpoint differs from the recorded model")
    source = subprocess.check_output(["git", "show", f"{revision}:train.py"], cwd=p.ROOT)
    module = types.ModuleType("historical_native_r3")
    exec(compile(source, f"{revision}:train.py", "exec"), module.__dict__)
    return module.load_model(checkpoint)


class PairedPrediction:
    """Supply candidate outputs to the official evaluator and observe both paths on the same inputs."""

    def __init__(self, candidate, reference, output, revision=REVISION, checkpoint_sha=CHECKPOINT_SHA,
                 scores_sha=SCORES_SHA):
        self.candidate = candidate
        self.reference = reference
        self.output = output
        self.start = time.monotonic()
        self.calibration = p.normal_populations()[2]
        self.dev = p.Scans()
        self.calls = 0
        self.dev_scores = []
        self.seconds = dict(reference=0.0, candidate=0.0)
        self.fields = {}
        self.report = dict(historical_revision=revision, reference_checkpoint_sha256=checkpoint_sha,
                           historical_scores_sha256=scores_sha, fields=self.fields)

    def eval(self):
        self.candidate.eval()
        self.reference.eval()
        return self

    def parameters(self):
        # The official parameter count describes the deployed candidate.
        return self.candidate.parameters()

    def compare(self, name, expected, actual, record, slots):
        stats = self.fields.setdefault(name, dict(elements=0, unequal=0, failed_frames=0, max_abs=0.0))
        expected = torch.as_tensor(expected)
        stats["elements"] += expected.numel()
        if actual is not None:
            actual = torch.as_tensor(actual, device=expected.device)
        if actual is None or actual.shape != expected.shape or actual.dtype != expected.dtype:
            stats["failed_frames"] += 1
            stats.setdefault("first_difference", dict(scan=record["scan"], expected=str((expected.shape, expected.dtype)),
                actual=None if actual is None else str((actual.shape, actual.dtype))))
            return
        if torch.equal(expected, actual):
            return
        stats["failed_frames"] += 1
        different = actual != expected
        stats["unequal"] += int(different.sum())
        maximum = (actual.double() - expected.double()).abs().max().item()
        if np.isfinite(maximum):
            stats["max_abs"] = max(stats["max_abs"], maximum)
        else:
            stats["nonfinite_difference"] = True
        if "first_difference" not in stats:
            flat = int(different.flatten().to(torch.uint8).argmax())
            index = np.unravel_index(flat, expected.shape)
            stats["first_difference"] = dict(scan=record["scan"], slot=int(slots[index[0]]),
                index=[int(i) for i in index], expected=str(expected[index].item()),
                actual=str(actual[index].item()))

    def predict(self, obs):
        dev_index = self.calls - len(self.calibration)
        record = self.calibration[self.calls] if dev_index < 0 else self.dev.records[dev_index]
        expected_evidence, actual_evidence = {}, {}
        before = time.monotonic()
        expected = self.reference.predict(obs, evidence=expected_evidence)
        torch.cuda.synchronize()
        middle = time.monotonic()
        actual = self.candidate.predict(obs, evidence=actual_evidence)
        torch.cuda.synchronize()
        self.seconds["candidate"] += time.monotonic() - middle
        self.seconds["reference"] += middle - before
        # Migration may change the parameterization inside the verifier. Compare the
        # individual responses and weights that enter its actual readout, plus every
        # exposed point-level quantity, including the ordered retrieval identities.
        if "compatibility" in expected_evidence:
            old = expected_evidence.pop("compatibility")
            new = actual_evidence.pop("compatibility", {})
            for name in ("surprise", "attention", "distance", "relation_mass"):
                if name not in old:
                    continue
                self.compare("compatibility." + name, old[name], new.get(name), record, obs.ids)
        for name, value in (expected | expected_evidence).items():
            self.compare(name, value, actual.get(name, actual_evidence.get(name)), record, obs.ids)
        if self.calls == 0:
            # Confirm that collecting intermediates leaves the ordinary deployment call unchanged.
            plain = self.candidate.predict(obs)
            for name in expected:
                self.compare("plain_" + name, actual[name], plain.get(name), record, obs.ids)
        if dev_index >= 0:
            self.dev_scores.append((hashlib.sha256(expected["slots"]).digest(), expected["score"].cpu().numpy()))
        self.calls += 1
        if self.calls == 1 or self.calls % 8 == 0:
            self.save("predicting")
        return actual

    def save(self, status):
        self.report.update(status=status, calibration_frames=min(self.calls, len(self.calibration)),
            dev_frames=max(0, self.calls - len(self.calibration)), elapsed_seconds=time.monotonic() - self.start,
            prediction_seconds=self.seconds, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_cuda_bytes=torch.cuda.max_memory_allocated())
        p.write_json(self.output / "parity.json", self.report)

    def finish(self):
        """Compare alarms and cutoff ties by point identity, even when mismatching arrays have equal metrics."""
        if len(self.dev_scores) != len(self.dev):
            raise ValueError("Incomplete Dev-192 accumulation")
        official = json.loads((self.output / "result.json").read_text())
        score_path = self.output / "scores.npy"
        candidate = np.load(score_path, mmap_mode="r")
        reference = np.empty_like(candidate, subok=False)
        labels = np.empty(len(reference), np.int8)
        cursor = 0
        for i, raw in enumerate(self.dev):
            slot_digest, values = self.dev_scores[i]
            if hashlib.sha256(raw["slots"]).digest() != slot_digest:
                raise ValueError(f"Historical return identities differ from Dev-192 at scan {i}")
            keep = raw["targets"] >= 0
            stop = cursor + int(keep.sum())
            labels[cursor:stop] = raw["targets"][keep]
            reference[cursor:stop] = values[keep]
            cursor = stop
        self.dev_scores.clear()
        if cursor != len(candidate) or (labels == 1).sum() != official["positives"]:
            raise ValueError("Pooled historical rows and official population do not align")
        # Hash the same .npy format as the recorded official result, without creating a duplicate file.
        with score_path.open("rb") as stream:
            digest = hashlib.sha256(stream.read(candidate.offset))
        digest.update(reference)
        ceilings = {}
        for denom in (10000, 1000, 100):
            left = p.fpr_cutoff(reference, labels, denom)
            right = official["ceilings"][str(denom)]["threshold"]
            counts = dict(reference_threshold=float(left), candidate_threshold=right)
            for name, mask in (("alarm", (candidate > right) != (reference > left)),
                               ("tie", (candidate == right) != (reference == left))):
                counts[name + "_identity_differences"] = np.bincount(labels[mask], minlength=2).tolist()
            ceilings[str(denom)] = counts
        reference_hash = digest.hexdigest()
        self.report.update(metrics=official["metrics"], eligible=cursor, positives=official["positives"],
            reference_scores_sha256=reference_hash, candidate_scores_sha256=official["score_sha256"],
            ceiling_count_order=["inlier", "anomaly"], ceilings=ceilings)
        passed = (not any(v["failed_frames"] for v in self.fields.values())
                  and reference_hash == official["score_sha256"] == self.report["historical_scores_sha256"]
                  and all(row["reference_threshold"] == row["candidate_threshold"]
                          and not any(row["alarm_identity_differences"] + row["tie_identity_differences"])
                          for row in ceilings.values()))
        self.save("passed" if passed else "failed")
        return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reference", choices=("native", "anchored", "contrast"), default="native")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    candidate = train.load_model(args.checkpoint)
    if not isinstance(candidate, train.FunctionPreservingATG):
        raise ValueError("Parity requires the unified deployment checkpoint")
    if args.reference in ("anchored", "contrast"):
        runs = {"anchored": ("compatibility-anchored", ANCHORED_REVISION, ANCHORED_SHA, ANCHORED_SCORES),
                "contrast": ("response-contrast", CONTRAST_REVISION, CONTRAST_SHA, CONTRAST_SCORES)}
        run, revision, checkpoint_sha, scores_sha = runs[args.reference]
        archived = historical_model(revision, p.ROOT / "assets/runs" / run / "model.pt", checkpoint_sha)
        paired = PairedPrediction(candidate, archived, args.output, revision, checkpoint_sha, scores_sha)
    else:
        paired = PairedPrediction(candidate, historical_model(), args.output)
    try:
        p.evaluate(paired, args.checkpoint, args.output)
        passed = paired.finish()
    except (Exception, KeyboardInterrupt) as error:
        if not isinstance(error, FileExistsError) and args.output.is_dir():
            paired.report["error"] = repr(error)
            paired.save("incomplete")
        raise
    print(f"{args.reference} parity {paired.report['status']}: {args.output / 'parity.json'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
