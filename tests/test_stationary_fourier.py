# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest
import numpy as np
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import (FourierGeometry,observe_stationary_fourier,
                                       stationary_fourier_model)
from gw_core.welch_statistics import white_gaussian_welch_moments

try:
    from gw_rust_native import StationaryFourierPlan
    HAS_NATIVE=True
except ImportError:
    HAS_NATIVE=False

CFG=dict(observable=Observable.STRAIN,channel="synthetic-strain",calibration_id="synthetic-SI-v1",
         gaussian_stationary_assumption_id="controlled zero-mean real stationary Gaussian",
         max_working_bytes=8_000_000,max_terms=8_000_000)


def geometry(n=16,overlap=8,count=4,bins=(1,3,5),window="hann",detrend=False,tail=0):
    return FourierGeometry(EmpiricalSampling(SampleAxis(float(n),n+(count-1)*(n-overlap)+tail),
                              n,overlap,count,tail,window,detrend),bins)


def oracle(g):
    s=g.sampling
    n=s.segment_samples
    w=np.ones(n) if s.window=="boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w/=np.linalg.norm(w)
    rows=[]
    for h,k,part in g.row_labels:
        c=w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        row=c.real if part=="real" else c.imag
        if s.detrend_mean: row=row-row.mean()
        v=np.zeros(g.used_samples)
        start=h*(n-s.overlap_samples)
        v[start:start+n]=row
        rows.append(v)
    return np.array(rows)


class GeometryTests(unittest.TestCase):
    def test_axes_and_tail(self):
        g=geometry(9,4,3,(0,1,4),tail=2)
        self.assertEqual(g.dimension,15)
        self.assertEqual(g.used_samples,19)
        self.assertEqual(g.row_labels[3:5],((0,4,"real"),(0,4,"imag")))
        with self.assertRaises(ValueError): geometry(bins=(2,1))
        with self.assertRaises(ValueError): geometry(bins=(True,1))


@unittest.skipUnless(HAS_NATIVE,"pinned native stationary Fourier plan unavailable")
class ExactTests(unittest.TestCase):
    def test_projection_covariance_nll_physical_units(self):
        for g in (geometry(tail=3),geometry(15,6,3,(1,3,7),detrend=True)):
            r=1e-44*.83**np.arange(g.used_samples)
            a=oracle(g)
            toeplitz=r[abs(np.subtract.outer(np.arange(g.used_samples),np.arange(g.used_samples)))]
            c=a@toeplitz@a.T
            samples=np.random.default_rng(42).normal(size=g.sampling.sample_axis.sample_count)*1e-22
            obs=observe_stationary_fourier(samples,g,**CFG)
            model=stationary_fourier_model(r,g,model_id="AR1 positive stationary",**CFG)
            np.testing.assert_allclose(obs.coefficients,a@samples[:g.used_samples],rtol=3e-13,atol=2e-36)
            np.testing.assert_allclose(model.covariance,c,rtol=1e-12,atol=4e-58)
            z=obs.coefficients
            exact=.5*(len(z)*np.log(2*np.pi)+np.linalg.slogdet(c)[1]+z@np.linalg.solve(c,z))
            self.assertAlmostEqual(obs.nll(model,max_working_bytes=8_000_000,max_terms=8_000_000),
                                   exact,delta=2e-10)
            self.assertFalse(model.covariance.flags.writeable)
            self.assertFalse(obs.coefficients.flags.writeable)
            with self.assertRaises(ValueError):
                obs.nll(replace(model,calibration_id="other"),max_working_bytes=8_000_000,max_terms=8_000_000)

    def test_white_limit_and_nonoverlap_color(self):
        g=geometry(bins=(0,1,2,7,8))
        r=np.zeros(g.used_samples);r[0]=1.
        model=stationary_fourier_model(r,g,model_id="white",**CFG)
        m=model.welch_moments(max_working_bytes=8_000_000,max_terms=8_000_000)
        ref=white_gaussian_welch_moments(g.sampling,g.bins,white_gaussian_assumption_id="fixture",
                                         max_working_bytes=100000,max_dft_terms=100000)
        np.testing.assert_allclose(m.relative_covariance,ref.relative_covariance,rtol=2e-13,atol=3e-15)
        np.testing.assert_allclose(m.expected_one_sided_psd,np.array([1.,2.,2.,2.,1.])/16.,rtol=2e-13)
        g=geometry(overlap=0,count=2,bins=(0,1),window="boxcar")
        model=stationary_fourier_model(.9**np.arange(g.used_samples),g,model_id="AR1",**CFG)
        self.assertGreater(abs(model.covariance[0,3]),.1)

    def test_redundant_operator_and_invalid_lags(self):
        g=geometry(n=8,overlap=4,count=2,bins=tuple(range(5)),window="boxcar")
        r=np.zeros(g.used_samples);r[0]=1.
        model=stationary_fourier_model(r,g,model_id="white",**CFG)
        obs=observe_stationary_fourier(np.zeros(g.used_samples),g,**CFG)
        with self.assertRaises(ValueError): obs.nll(model,max_working_bytes=8_000_000,max_terms=8_000_000)
        # Singular coordinate model still supports finite power second moments.
        self.assertTrue(np.isfinite(model.welch_moments(max_working_bytes=8_000_000,
                             max_terms=8_000_000).equivalent_dof).all())
        bad=r.copy();bad[1:3]=(.9,-.9)
        with self.assertRaises(ValueError): stationary_fourier_model(bad,g,model_id="invalid",**CFG)
        bad_cfg=dict(CFG,max_working_bytes=1)
        with self.assertRaises(MemoryError): stationary_fourier_model(r,g,model_id="white",**bad_cfg)
        g=geometry(n=8,overlap=0,count=2,bins=(0,),window="boxcar",detrend=True)
        model=stationary_fourier_model(.3**np.arange(g.used_samples),g,model_id="colored",**CFG)
        self.assertTrue(np.all(model.covariance==0.))
        with self.assertRaises(ValueError): model.welch_moments(max_working_bytes=8_000_000,max_terms=8_000_000)
