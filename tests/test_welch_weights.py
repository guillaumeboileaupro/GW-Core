# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.welch_statistics import WhiteWelchMoments, white_gaussian_welch_moments
from gw_core.welch_weights import nominal_dof, welch_weight_diagnostic

try:
    from gw_rust_native import white_welch_relative_covariance
    HAS_NATIVE = True
except ImportError:
    HAS_NATIVE = False


def sampling(n=32, overlap=0, segments=4, window="hann"):
    return EmpiricalSampling(SampleAxis(1., n+(segments-1)*(n-overlap)),
                             n, overlap, segments, 0, window, False)


def dense_covariance(s, bins):
    """Independent DFT operator on the full record, Isserlis second moments."""
    n, step = s.segment_samples, s.segment_samples-s.overlap_samples
    w = np.ones(n) if s.window == "boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w = w/np.linalg.norm(w)
    rows = np.zeros((len(bins), s.segment_count, s.sample_axis.sample_count), complex)
    for i, k in enumerate(bins):
        for h in range(s.segment_count):
            rows[i, h, h*step:h*step+n] = w*np.exp(-2j*np.pi*k*np.arange(n)/n)
    c = np.einsum("ksm,ltm->kslt", rows, rows.conj())
    p = np.einsum("ksm,ltm->kslt", rows, rows)
    return (abs(c)**2+abs(p)**2).mean(axis=(1, 3))


def moments(s, bins):
    return WhiteWelchMoments(s, tuple(bins), "synthetic white noise", dense_covariance(s, bins))


class WeightTests(unittest.TestCase):
    def test_nominal_dof_and_endpoints(self):
        np.testing.assert_array_equal(nominal_dof(sampling(32), (0, 1, 15, 16)), (4, 8, 8, 4))
        # The highest bin of an odd-length segment is complex.
        np.testing.assert_array_equal(nominal_dof(sampling(33), (0, 1, 16)), (4, 8, 8))

    def test_independent_limit(self):
        bins = range(17)  # Includes DC and Nyquist.
        d = np.column_stack((np.ones(17), np.linspace(-1, 1, 17)))
        out = welch_weight_diagnostic(moments(sampling(window="boxcar"), bins), d)
        np.testing.assert_allclose(out.inflation, 1, rtol=1e-12)
        np.testing.assert_allclose(out.covariance, out.naive_covariance, rtol=1e-12, atol=1e-15)
        self.assertAlmostEqual(out.scalar_weight(max_relative_spread=1e-9), 1, delta=1e-12)
        flat = welch_weight_diagnostic(moments(sampling(window="boxcar"), bins), d[:, :1])
        # Total DOF is the used sample count: 4*(1+15*2+1)=128.
        self.assertAlmostEqual(2/flat.covariance[0, 0], 128, delta=1e-10)

    def test_hann_band_amplitude(self):
        # Adjacent and next-adjacent |rho|^2 are 4/9 and 1/36.
        m = 9
        out = welch_weight_diagnostic(moments(sampling(), range(4, 4+m)), np.ones((m, 1)))
        self.assertAlmostEqual(out.inflation[0], 1+2*((m-1)*4/9+(m-2)/36)/m, delta=1e-12)

    def test_estimator_covariance_identity(self):
        # The one-step estimator F^-1 D^T nu/2 (P-1) written out directly.
        s, bins = sampling(33, 24, 5), range(17)
        d = np.column_stack((np.ones(17), np.arange(17)/17))
        x = moments(s, bins)
        out = welch_weight_diagnostic(x, d)
        half = np.diag(nominal_dof(s, bins)/2)
        fisher = d.T @ half @ d
        estimator = np.linalg.solve(fisher, d.T @ half)
        np.testing.assert_allclose(out.naive_covariance, np.linalg.inv(fisher), rtol=1e-11)
        np.testing.assert_allclose(out.covariance, estimator @ x.relative_covariance @ estimator.T,
                                   rtol=1e-11)
        self.assertFalse(out.covariance.flags.writeable)
        # Inflation does not depend on the parameter basis.
        mixed = welch_weight_diagnostic(x, d @ np.array([[2., 1.], [0., -3.]]))
        np.testing.assert_allclose(mixed.inflation, out.inflation, rtol=1e-11)

    def test_narrow_feature_has_no_common_weight(self):
        bins = range(3, 14)
        d = np.column_stack((np.ones(11), np.arange(11) == 5)).astype(float)
        out = welch_weight_diagnostic(moments(sampling(), bins), d)
        with self.assertRaisesRegex(ValueError, "no common likelihood weight"):
            out.scalar_weight(max_relative_spread=.1)
        self.assertAlmostEqual(out.scalar_weight(max_relative_spread=1), 1/out.inflation[-1])

    def test_invalid(self):
        x = moments(sampling(), range(4, 8))
        for d in (np.ones(4), np.ones((3, 1)), np.ones((4, 0)), np.ones((4, 2)),
                  np.full((4, 1), np.nan), np.ones((4, 1), complex), np.ones((4, 5))):
            with self.assertRaises(ValueError):
                welch_weight_diagnostic(x, d)
        with self.assertRaises(ValueError):
            welch_weight_diagnostic(x.relative_covariance, np.ones((4, 1)))
        out = welch_weight_diagnostic(x, np.ones((4, 1)))
        for value in (-1, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                out.scalar_weight(max_relative_spread=value)

    @unittest.skipUnless(HAS_NATIVE, "pinned native moments unavailable")
    def test_native_moments(self):
        s, bins = sampling(32, 16, 6), tuple(range(17))
        native = white_gaussian_welch_moments(s, bins, white_gaussian_assumption_id="synthetic",
                                              max_working_bytes=1000000, max_dft_terms=1000000)
        d = np.column_stack((np.ones(17), np.linspace(-1, 1, 17)))
        np.testing.assert_allclose(welch_weight_diagnostic(native, d).covariance,
                                   welch_weight_diagnostic(moments(s, bins), d).covariance,
                                   rtol=1e-11, atol=1e-15)  # Off-diagonal is zero by symmetry.


if __name__ == "__main__":
    unittest.main()
