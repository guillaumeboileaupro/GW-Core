# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np
from scipy.signal import csd

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix


class SpectralMatrixTests(unittest.TestCase):
    def setUp(self):
        self.axis = FrequencyAxis((0.01, 0.02))
        self.channels = ("x", "y")
        self.c = np.array([[[2, 1j], [-1j, 1]], [[0, 0], [0, 3]]])*1e-42

    def test_complex_covariance_projection_and_copy(self):
        spectrum = SpectralMatrix(self.axis, self.channels, "strain", self.c)
        transform = np.array([[1, 1j]])
        expected = np.array([[[5]], [[3]]])*1e-42
        projected = spectrum.project(transform, ("z",))
        np.testing.assert_allclose(projected.values, expected, rtol=1e-14, atol=0)
        self.assertEqual(projected.amplitude_unit, "strain")
        self.c[:] = 0
        self.assertNotEqual(spectrum.values[0, 0, 0], 0)
        self.assertFalse(spectrum.values.flags.writeable)

    def test_invalid_covariance_and_metadata(self):
        wrong = self.c.copy()
        wrong[0, 0, 1] = 0
        indefinite = self.c.copy()
        indefinite[0, 0, 0] = -1e-42
        nonfinite = self.c.copy()
        nonfinite[0, 0, 0] = np.inf
        for array in (self.c[0], wrong, indefinite, nonfinite):
            with self.subTest(array=array), self.assertRaises(ValueError):
                SpectralMatrix(self.axis, self.channels, "strain", array)
        for kwargs in ({"schema_version": 2}, {"sidedness": "two-sided"}):
            with self.assertRaises(ValueError):
                SpectralMatrix(self.axis, self.channels, "strain", self.c, **kwargs)
        with self.assertRaises(ValueError):
            SpectralMatrix(self.axis, ("x", "x"), "strain", self.c)
        with self.assertRaises(ValueError):
            SpectralMatrix(self.axis, self.channels, "", self.c)

    def test_rank_deficient_and_subnormal_covariance(self):
        data = np.ones((2, 2, 2), dtype=complex)*1e-310
        spec = SpectralMatrix(self.axis, self.channels, "strain", data)
        np.testing.assert_array_equal(spec.values, data)


class WelchTests(unittest.TestCase):
    def test_parseval_odd_and_even(self):
        rng = np.random.default_rng(42)
        for n in (31, 32):
            x = rng.normal(size=(n, 2))
            r = welch_matrix(x, SampleAxis(8., n), ("x", "y"), "strain",
                             segment_samples=n, window="boxcar")
            power = r.spectrum.values.sum(axis=0).real*8/n
            np.testing.assert_allclose(power, x.T@x/n, rtol=1e-13, atol=1e-15)

    def test_dc_and_nyquist(self):
        n = 16
        data = np.column_stack((np.ones(n), (-1.)**np.arange(n)))
        r = welch_matrix(data, SampleAxis(8., n), ("dc", "nyquist"), "strain",
                         segment_samples=n, window="boxcar")
        expected = np.zeros((9, 2, 2))
        expected[0, 0, 0] = expected[-1, 1, 1] = n/8
        np.testing.assert_allclose(r.spectrum.values, expected, rtol=1e-14, atol=1e-15)

    def test_scipy_cross_phase_and_overlap(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=147)
        y = np.roll(x, 2)+rng.normal(size=147)*0.1
        data = np.column_stack((x, y))
        for n in (31, 32):
            r = welch_matrix(data, SampleAxis(16., len(data)), ("x", "y"), "strain",
                             segment_samples=n, overlap_samples=12, detrend_mean=True)
            self.assertEqual(r.segment_count, 1+(len(x)-n)//(n-12))
            self.assertEqual(r.discarded_tail_samples, (len(x)-n)%(n-12))
            for i in range(2):
                for j in range(2):
                    # SciPy forms conj(first)*second; our convention reverses inputs.
                    f, expected = csd(data[:, j], data[:, i], fs=16.,
                                      window="hann", nperseg=n, noverlap=12,
                                      detrend="constant", scaling="density")
                    np.testing.assert_allclose(r.spectrum.frequencies.frequencies_hz, f)
                    np.testing.assert_allclose(r.spectrum.values[:, i, j], expected,
                                               rtol=1e-12, atol=1e-15)

    def test_reject_bad_inputs(self):
        axis = SampleAxis(8., 10)
        for data, n, overlap in ((np.zeros((10, 2), complex), 4, 0),
                                 (np.zeros((10, 1)), 4, 0),
                                 (np.zeros((10, 2)), 11, 0),
                                 (np.zeros((10, 2)), 4, 4)):
            with self.assertRaises(ValueError):
                welch_matrix(data, axis, ("x", "y"), "strain",
                             segment_samples=n, overlap_samples=overlap)


if __name__ == "__main__":
    unittest.main()
