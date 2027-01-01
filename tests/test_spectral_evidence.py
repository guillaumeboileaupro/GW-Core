# SPDX-License-Identifier: GPL-3.0-only
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from gw_core import spectral_evidence
from gw_core.spectral_artifact import read_artifact
from gw_core.spectral_matrix import SpectralMatrix


class EvidenceTests(unittest.TestCase):
    def test_command_and_files(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)/"evidence"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(spectral_evidence.main([str(out), "--seed", "3"]), 0)
            evidence = json.loads((out/"evidence.json").read_text())
            self.assertEqual(json.loads(stdout.getvalue()), evidence)
            self.assertEqual(evidence["qualification"], "numerical fixture")
            self.assertEqual({p.name for p in out.iterdir()},
                             set(evidence["files_sha256"]) | {"evidence.json"})
            for name, digest in evidence["files_sha256"].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            samples = np.load(out/"samples.npy", allow_pickle=False)
            single = read_artifact(out/"periodogram.gwspec", max_bytes=10**7)
            self.assertEqual(single.record.provenance.source_sha256,
                             (hashlib.sha256(samples.tobytes()).hexdigest(),))
            # Independent Parseval check using only the published files.
            values = single.record.spectrum.values
            np.testing.assert_allclose(np.einsum("fii->i", values).real*16/2048,
                                       np.mean(samples**2, axis=0), rtol=1e-12)
            with self.assertRaises(FileExistsError):
                spectral_evidence.write(out, 3)

    def test_determinism_and_seeds(self):
        first, x, evidence = spectral_evidence.build(11)
        again, y, repeated = spectral_evidence.build(11)
        self.assertEqual(evidence, repeated)
        self.assertEqual({k: v.to_bytes() for k, v in first.items()},
                         {k: v.to_bytes() for k, v in again.items()})
        self.assertFalse(np.array_equal(x, spectral_evidence.build(12)[1]))
        for seed in range(20):
            self.assertTrue(spectral_evidence.build(seed)[2]["passed"], seed)
        for seed in (-1, 1.5, True, 2**53):
            with self.assertRaises(ValueError):
                spectral_evidence.build(seed)

    def test_wrong_normalization_is_reported(self):
        real = spectral_evidence.GaussianSpectrumSampler

        def wrong(spectrum, axis):
            return real(SpectralMatrix(spectrum.frequencies, spectrum.channels,
                                       spectrum.amplitude_unit, 1.1*spectrum.values), axis)

        with mock.patch.object(spectral_evidence, "GaussianSpectrumSampler", wrong):
            evidence = spectral_evidence.build(1)[2]
        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["checks"]["whitened_mean_max_standard_errors"]["passed"])
        self.assertTrue(evidence["checks"]["parseval_max_relative_error"]["passed"])


if __name__ == "__main__":
    unittest.main()
