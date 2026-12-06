"""The compatible control uses the candidate's learned first view before native retrieval."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import prepare as p
import train


@unittest.skipUnless(train.APPEARANCE_SOURCE.exists() and torch.cuda.is_available(), "requires the CUDA appearance source")
class ReferenceTests(unittest.TestCase):
    @torch.inference_mode()
    def test_exported_compatible_control_preserves_the_reference_at_zero_only(self):
        ref = train.load_model(train.APPEARANCE_SOURCE)
        candidate = ref.to_complementary(modes=8)
        rng = np.random.default_rng(4)
        xyz = rng.normal(size=(96, 3)).astype(np.float32)
        obs = p.PointObservations(xyz, np.arange(len(xyz)) * 2,
                                  torch.randn(len(xyz), ref.native_width, device="cuda"),
                                  torch.randn(len(xyz), ref.classes, device="cuda"),
                                  tuple(str(i) for i in range(ref.classes)))
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "initial.pt"
            control = Path(folder) / "compatible.pt"
            torch.save(dict(kind="complementary-support", native_width=ref.native_width, classes=ref.classes,
                            inherited=True, modes=8, model=candidate.state_dict(), weighted_event=True), source)
            train.export_control(source, control, "reference-compatible")
            loaded = train.load_model(control)
        native, compatible = {}, {}
        expected = ref.predict(obs, evidence=native)
        result = loaded.predict_reference(obs, evidence=compatible)
        for name in native:
            torch.testing.assert_close(compatible[name], native[name], rtol=0, atol=0)
        for name in ("score", "logits", "semantic"):
            torch.testing.assert_close(result[name], expected[name], rtol=0, atol=0)
        np.testing.assert_array_equal(result["slots"], expected["slots"])
        # The source banks and readout stay fixed. Perturbing only the
        # candidate's residual must change the reference-compatible predictions.
        loaded.encoders.a_residual.bias[0] += 2
        self.assertFalse(torch.equal(loaded.predict(obs)["score"], expected["score"]))
