# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
from gw_core.stochastic import GaussianSpectrumSampler, coherence, covariance_from_modes


class CovarianceModeTests(unittest.TestCase):
    def test_components_and_complex_coherence(self):
        axis = FrequencyAxis((1.,2.))
        p = np.array([[1.,2.,0.],[0.,0.,0.]])*1e-42
        b = np.array([[[1+1j],[2-1j],[0]],[[1],[1j],[0]]])*1e-21
        spec = covariance_from_modes(axis,("a","b","c"),"strain",p,b)
        expected = np.array([np.diag(p[k])+np.outer(b[k,:,0],b[k,:,0].conj())
                             for k in range(2)])
        np.testing.assert_allclose(spec.values,expected,rtol=1e-14,atol=1e-55)
        corr, valid = coherence(spec)
        self.assertAlmostEqual(corr[1,0,1].imag,-1.)
        self.assertFalse(valid[:,2,:].any())
        self.assertTrue(np.isnan(corr[:,2,:]).all())

    def test_invalid_inputs_and_zero_modes(self):
        axis = FrequencyAxis((1.,))
        p = np.ones((1,2))
        spec = covariance_from_modes(axis,("a","b"),"strain",p,np.empty((1,2,0)))
        np.testing.assert_array_equal(spec.values[0],np.eye(2))
        for bad in (-p,p.astype(complex),np.full((1,2),np.nan)):
            with self.assertRaises(ValueError):
                covariance_from_modes(axis,("a","b"),"strain",bad,np.empty((1,2,0)))


class GaussianSpectrumTests(unittest.TestCase):
    def fixture(self,n):
        axis = SampleAxis(8.,n)
        f = FrequencyAxis(tuple(np.fft.rfftfreq(n,d=1/8)))
        values = np.tile(np.array([[2.,0.4+0.9j],[0.4-0.9j,1.5]]),(len(f.frequencies_hz),1,1))
        values[0] = values[0].real
        if n % 2 == 0:
            values[-1] = values[-1].real
        return axis,SpectralMatrix(f,("x","y"),"strain",values*1e-42)

    def test_ensemble_periodogram_odd_even_and_boundaries(self):
        # Independent rectangular periodograms, not overlapping Welch segments.
        for n in (15,16):
            axis,spec = self.fixture(n)
            sampler = GaussianSpectrumSampler(spec,axis)
            rng = np.random.default_rng(2026)
            total = np.zeros_like(spec.values)
            for _ in range(1600):
                x = sampler.draw_time_series(rng)
                y = np.fft.rfft(x,axis=0)
                c = y[:,:,None]*y[:,None,:].conj()/(axis.sample_rate_hz*n)
                c[1:-1 if n%2==0 else None] *= 2
                total += c/1600
            # Fixed seed; worst boundary auto standard error is sqrt(2/K).
            # A 0.19e-42 absolute envelope is > 2.7 boundary SD for S=2e-42.
            np.testing.assert_allclose(total,spec.values,rtol=0,atol=0.19e-42)

    def test_repeatability_rank_one_and_tiny_scale(self):
        n = 8
        axis = SampleAxis(8.,n)
        f = FrequencyAxis(tuple(np.fft.rfftfreq(n,d=1/8)))
        b = np.ones((5,2,1))*1e-155
        spec = covariance_from_modes(f,("x","y"),"strain",np.zeros((5,2)),b)
        sampler = GaussianSpectrumSampler(spec,axis)
        a,b = np.random.SeedSequence(8).spawn(2)
        x = sampler.draw_time_series(np.random.default_rng(a))
        np.testing.assert_array_equal(x,sampler.draw_time_series(np.random.default_rng(a)))
        np.testing.assert_allclose(x[:,0],x[:,1],rtol=1e-13,atol=1e-168)
        self.assertFalse(np.array_equal(x,sampler.draw_time_series(np.random.default_rng(b))))
        self.assertTrue(np.any(x != 0))

    def test_rfft_grid_and_real_endpoint_rejection(self):
        axis,spec = self.fixture(16)
        wrong = SampleAxis(9.,16)
        with self.assertRaises(ValueError):
            GaussianSpectrumSampler(spec,wrong)
        c = spec.values.copy()
        c[-1] = c[1]
        bad = SpectralMatrix(spec.frequencies,spec.channels,spec.amplitude_unit,c)
        with self.assertRaises(ValueError):
            GaussianSpectrumSampler(bad,axis)

    def test_shared_welch_contract_on_seeded_draws(self):
        axis,spec = self.fixture(16)
        sampler = GaussianSpectrumSampler(spec,axis)
        rng = np.random.default_rng(3)
        f = sampler.draw_fourier(rng)
        self.assertTrue(np.isreal(f[[0,-1]]).all())
        x = np.fft.irfft(f,n=16,axis=0)
        result = welch_matrix(x,axis,spec.channels,spec.amplitude_unit,
                              segment_samples=16,window="boxcar").spectrum
        expected = f[:,:,None]*f[:,None,:].conj()/(16*8.)
        expected[1:-1] *= 2
        np.testing.assert_allclose(result.values,expected,rtol=1e-12,atol=1e-55)
