# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable, periodogram


class TestPeriodogram(unittest.TestCase):
    def test_direct_dft_and_parseval(self):
        for n in (63, 64):
            samples = np.random.default_rng(42).normal(size=(n, 2))
            fs = 16.0
            axis = SampleAxis(fs, n)
            for window in ("boxcar", "hann"):
                with self.subTest(n=n, window=window):
                    w = np.ones(n) if window == "boxcar" else (
                        0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n))
                    dft = np.exp(-2j * np.pi * np.outer(np.arange(n//2+1),
                                                       np.arange(n))/n)
                    x = dft @ (samples * w[:, None])
                    factor = np.full(len(x), 2.)
                    factor[0] = 1.
                    if n % 2 == 0:
                        factor[-1] = 1.
                    expected = (x[:, :, None] * x[:, None, :].conj()
                                * factor[:, None, None] / (fs * np.sum(w*w)))
                    p = periodogram(samples, axis, ("X", "Y"), Observable.STRAIN,
                                    window=window)
                    np.testing.assert_allclose(p.spectrum.values, expected,
                                               rtol=1e-12, atol=1e-14)
                    auto = np.diagonal(p.spectrum.values, axis1=1, axis2=2).real
                    np.testing.assert_allclose(
                        auto.sum(axis=0)*p.frequency_resolution_hz,
                        np.sum((samples*w[:, None])**2, axis=0)/np.sum(w*w))
    
    def test_dimensionless_observables_are_not_interchangeable(self):
        self.assertEqual(Observable.STRAIN.density_unit, "Hz^-1")
        self.assertEqual(Observable.FRACTIONAL_FREQUENCY.density_unit, "Hz^-1")
        self.assertNotEqual(Observable.STRAIN, Observable.FRACTIONAL_FREQUENCY)
        with self.assertRaises(ValueError):
            periodogram(np.ones((8, 1)), SampleAxis(1, 8), ("x",), "1")
