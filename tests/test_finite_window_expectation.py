# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from gw_core.contracts import FrequencyAxis,SampleAxis
from gw_core.spectral_matrix import SpectralMatrix
from gw_core.periodogram import expected_boxcar_from_interior_modes


class WindowExpectationTests(unittest.TestCase):
    def test_exact_complex_dft_oracle(self):
        source=SampleAxis(1.,100)
        f=np.array([.07,.13])
        factors=np.array([[1.,2j,.3+.2j],[.1j,1.3,-.2j]])*1e-20
        c=factors[:,:,None]*factors[:,None,:].conj()
        model=SpectralMatrix(FrequencyAxis(tuple(f)),("A","E","T"),"fractional_frequency",c)
        for n in (11,12):
            axis=SampleAxis(.5,n)
            calculated=expected_boxcar_from_interior_modes(model,source,axis,frequency_chunk=3)
            t=np.arange(n)/axis.sample_rate_hz+7.13 # phase shift must cancel
            target=np.fft.rfftfreq(n,1/axis.sample_rate_hz)
            expected=np.zeros_like(calculated.values)
            for frequency,factor in zip(f,factors):
                harmonic=np.exp(2j*np.pi*t[:,None]*frequency)*factor
                for z in (1,1j):
                    values=np.sqrt(source.sample_rate_hz/source.sample_count)*(z*harmonic).real
                    direct=np.exp(-2j*np.pi*target[:,None]*t)@values
                    expected+=direct[:,:,None]*direct[:,None,:].conj()
            weights=np.full(len(expected),2/(axis.sample_rate_hz*n))
            weights[0]/=2
            if n%2==0:
                weights[-1]/=2
            expected*=weights[:,None,None]
            np.testing.assert_allclose(calculated.values,expected,rtol=3e-13,atol=1e-52)
            other=expected_boxcar_from_interior_modes(model,source,axis,frequency_chunk=20)
            np.testing.assert_allclose(other.values,calculated.values,rtol=1e-14,atol=1e-55)

    def test_full_matching_grid_recovers_input_and_rejects_bad_grid(self):
        source=SampleAxis(1.,16)
        f=np.fft.rfftfreq(16)[1:-1]
        data=np.repeat(np.eye(2)[None,:,:],len(f),axis=0)*1e-40
        model=SpectralMatrix(FrequencyAxis(tuple(f)),("one","two"),"strain",data)
        result=expected_boxcar_from_interior_modes(model,source,source)
        np.testing.assert_allclose(result.values[1:-1],data,rtol=1e-13,atol=1e-52)
        self.assertLess(float(np.max(abs(result.values[[0,-1]]))),1e-63)
        for bad in ((.07,.13), (0.,.125), (.125,.5)):
            model=SpectralMatrix(FrequencyAxis(bad),("one","two"),"strain",data[:2])
            with self.assertRaises(ValueError):
                expected_boxcar_from_interior_modes(model,source,source)
