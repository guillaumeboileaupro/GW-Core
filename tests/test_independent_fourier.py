# SPDX-License-Identifier: GPL-3.0-only
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.stochastic import IndependentSpectrumSampler


class IndependentFourierTests(unittest.TestCase):
    def make_sampler(self, n):
        fs = 4.
        axis = SampleAxis(fs, n)
        f = np.fft.rfftfreq(n, 1/fs)
        # Different physical scales and an identically zero independent mode.
        p = np.column_stack((1e-42*(1+f), 1e-38/(1+f), np.zeros_like(f)))
        return IndependentSpectrumSampler(FrequencyAxis(tuple(f)), ("plus", "cross", "zero"),
                                          "strain", p, axis)

    def test_exact_draw_and_endpoint_normalization(self):
        for n in (31,32):
            s = self.make_sampler(n)
            rng = np.random.default_rng(42)
            coeff = s.draw_fourier(rng)
            ref = np.random.default_rng(42)
            re,im = ref.standard_normal(s.psd.shape),ref.standard_normal(s.psd.shape)
            expected = (re+1j*im)*np.sqrt(4*n*s.psd/4)
            expected[0] = 2*re[0]*np.sqrt(n*s.psd[0])
            if n%2==0:
                expected[-1] = 2*re[-1]*np.sqrt(n*s.psd[-1])
            np.testing.assert_allclose(coeff,expected,rtol=3e-15,atol=0.)
            self.assertFalse(coeff[:,2].any())
            self.assertEqual(coeff[0].imag.tolist(),[0.]*3)
            if n%2==0:
                self.assertEqual(coeff[-1].imag.tolist(),[0.]*3)
            else:
                self.assertNotEqual(coeff[-1,0].imag,0.)
            expected_time=np.fft.irfft(coeff,n=n,axis=0)
            np.testing.assert_array_equal(s.draw_time_series(np.random.default_rng(42)),expected_time)
            np.testing.assert_allclose(np.fft.rfft(expected_time,axis=0),coeff,rtol=3e-14,atol=1e-33)
            self.assertFalse(s.psd.flags.writeable)

    def test_statistical_psd_and_cross_power(self):
        s=self.make_sampler(32)
        rng=np.random.default_rng(919)
        draws=np.array([s.draw_fourier(rng) for _ in range(4096)])
        norm=np.full(len(s.psd),2/(4*32))
        norm[[0,-1]]=1/(4*32)
        means=(abs(draws)**2).mean(axis=0)*norm[:,None]
        np.testing.assert_allclose(means[:,:2],s.psd[:,:2],rtol=.1,atol=0.)
        coherency=(draws[:,:,0]*draws[:,:,1].conj()).mean(axis=0)*norm/np.sqrt(s.psd[:,0]*s.psd[:,1])
        self.assertLess(float(np.max(abs(coherency))),.08)

    def test_contract(self):
        s=self.make_sampler(32)
        args=(s.frequencies,s.channels,s.amplitude_unit)
        for psd in (s.psd[:-1], s.psd.astype(complex), s.psd-1., s.psd+np.nan):
            with self.assertRaises(ValueError):
                IndependentSpectrumSampler(*args,psd,s.sample_axis)
        with self.assertRaises(ValueError):
            IndependentSpectrumSampler(FrequencyAxis(tuple(np.arange(17.))),s.channels,"strain",s.psd,s.sample_axis)
        with self.assertRaises(ValueError):
            s.draw_fourier(42)
