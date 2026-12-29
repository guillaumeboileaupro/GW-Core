# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest
import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry, stationary_fourier_model
from gw_core.multichannel_fourier import (MultichannelFourierContract,
    observe_multichannel_fourier, multichannel_fourier_model)

try:
    from gw_rust_native import StationaryFourierPlan
    HAS_NATIVE = hasattr(StationaryFourierPlan, "multichannel_covariance")
except ImportError:
    HAS_NATIVE = False

BUDGET = dict(max_working_bytes=16_000_000, max_terms=40_000_000)


def contract(n=8, overlap=3, count=3, bins=(1,3), window="hann",
             detrend=True, tail=2, channels=("A","E","T")):
    size = n+(count-1)*(n-overlap)+tail
    g = FourierGeometry(EmpiricalSampling(SampleAxis(float(n),size),n,overlap,
                                         count,tail,window,detrend),bins)
    return MultichannelFourierContract(g, channels, Observable.STRAIN,
                                       tuple("fixture-"+ch for ch in channels),
                                       "real stationary Gaussian synthetic fixture")


def analytical_lags(length, rho, mixing, delayed, scales):
    """Independent latent AR(1) drivers and delayed mixing.
    x(t) = scales * (mixing @ u(t) + delayed @ u(t-1)).
    """
    out = []
    for h in range(length):
        block = rho**h * (mixing @ mixing.T + delayed @ delayed.T)
        block += rho**abs(h-1) * (mixing @ delayed.T)
        block += rho**(h+1) * (delayed @ mixing.T)
        out.append(block*scales[:,None]*scales[None,:])
    return np.array(out)


def dense_oracle(c, lags):
    g = c.geometry
    s = g.sampling
    n, size, channels = s.segment_samples, g.used_samples, len(c.channels)
    w = np.ones(n) if s.window == "boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w /= np.linalg.norm(w)
    rows = []
    for seg, ch, k, part in c.row_labels:
        row = w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        row = row.real if part == "real" else row.imag
        if s.detrend_mean:
            row = row-row.mean()
        full = np.zeros((size,channels))
        start=seg*(n-s.overlap_samples)
        full[start:start+n,c.channels.index(ch)] = row
        rows.append(full.ravel())
    a = np.array(rows)
    r = np.empty((size,channels,size,channels))
    for t in range(size):
        for u in range(size):
            r[t,:,u,:] = lags[u-t] if u>=t else lags[t-u].T
    return a, a@r.reshape(size*channels,size*channels)@a.T


class ContractTests(unittest.TestCase):
    def test_channel_axes(self):
        c = contract()
        self.assertEqual(c.dimension,36)
        self.assertEqual(c.row_labels[:5], ((0,"A",1,"real"),(0,"A",1,"imag"),
                            (0,"A",3,"real"),(0,"A",3,"imag"),(0,"E",1,"real")))
        with self.assertRaises(ValueError):
            replace(c,channels=("A","A","T"))
        with self.assertRaises(ValueError):
            replace(c,calibration_ids=("a","b"))
        with self.assertRaises(ValueError):
            replace(c,channels="AET")


@unittest.skipUnless(HAS_NATIVE,"pinned multichannel native kernel unavailable")
class MultichannelTests(unittest.TestCase):
    def test_dense_oracle_with_directed_lags_and_disparate_scales(self):
        mix=np.array([[1.,0.,0.],[.2,.9,0.],[.1,-.2,1.]])
        delay=np.array([[0.,0.,0.],[.5,0.,0.],[0.,-.4,0.]])
        scales=np.array([1e-22,2e-18,3e-25])
        for c in (contract(),contract(n=7,overlap=0,count=2,bins=(0,1,3),
                                      window="boxcar",detrend=False)):
            g=c.geometry
            r=analytical_lags(g.used_samples,.4,mix,delay,scales)
            self.assertFalse(np.allclose(r[1]/scales[:,None]/scales[None,:],
                                         r[1].T/scales[:,None]/scales[None,:]))
            a,expected=dense_oracle(c,r)
            m=multichannel_fourier_model(r,c,model_id="delayed latent AR(1)",**BUDGET)
            d=np.sqrt(np.diag(expected))
            np.testing.assert_allclose(m.covariance/d[:,None]/d[None,:],
                                       expected/d[:,None]/d[None,:],atol=3e-13,rtol=3e-13)
            samples=np.random.default_rng(42).standard_normal(
                (g.sampling.sample_axis.sample_count,len(c.channels)))*scales
            obs=observe_multichannel_fourier(samples,c,**BUDGET)
            expected_z=a@samples[:g.used_samples].ravel()
            np.testing.assert_allclose(obs.coefficients/d,expected_z/d,atol=3e-13,rtol=3e-13)
            z=expected_z/d
            normalized=expected/d[:,None]/d[None,:]
            exact=.5*(len(z)*np.log(2*np.pi)+2*np.log(d).sum()
                      +np.linalg.slogdet(normalized)[1]+z@np.linalg.solve(normalized,z))
            self.assertAlmostEqual(obs.nll(m,**BUDGET),exact,delta=2e-10)
            self.assertFalse(obs.coefficients.flags.writeable)
            self.assertFalse(m.covariance.flags.writeable)
            perm=(1,0,2)
            renamed=replace(c,channels=tuple(c.channels[i] for i in perm),
                            calibration_ids=tuple(c.calibration_ids[i] for i in perm))
            m2=multichannel_fourier_model(r[:,perm,:][:,:,perm],renamed,model_id="permuted",**BUDGET)
            obs2=observe_multichannel_fourier(samples[:,perm],renamed,**BUDGET)
            self.assertAlmostEqual(obs2.nll(m2,**BUDGET),exact,delta=2e-10)
            with self.assertRaises(ValueError):
                obs.nll(m2,**BUDGET)

    def test_scalar_limit_and_delay_phase(self):
        c=contract(n=8,overlap=0,count=2,bins=(1,2,4),window="boxcar",
                   detrend=False,channels=("A","E"))
        l=c.geometry.used_samples
        r=np.zeros((l,2,2))
        r[0]=np.eye(2)
        r[1,0,1]=.6
        m=multichannel_fourier_model(r,c,model_id="one sample delay",**BUDGET)
        idx={label:i for i,label in enumerate(c.row_labels)}
        # E[X_A conj(X_E)] = rr+ii + i(ir-ri); positive for a
        # delayed E channel under the negative-exponent FFT convention.
        cov=m.covariance
        for k in (1,2):
            ar,ai,er,ei=(idx[(0,ch,k,part)] for ch,part in
                         (("A","real"),("A","imag"),("E","real"),("E","imag")))
            csd=cov[ar,er]+cov[ai,ei]+1j*(cov[ai,er]-cov[ar,ei])
            expected=.6*(1-1/8)*np.exp(2j*np.pi*k/8)
            self.assertAlmostEqual(csd,expected,delta=2e-14)
        one=replace(c,channels=("A",),calibration_ids=("fixture-A",))
        lag=.8**np.arange(l)
        m1=multichannel_fourier_model(lag[:,None,None],one,model_id="scalar",**BUDGET)
        ref=stationary_fourier_model(lag,c.geometry,observable=c.observable,channel="A",
                    calibration_id="fixture-A",gaussian_stationary_assumption_id=c.gaussian_stationary_assumption_id,
                    model_id="scalar",**BUDGET)
        np.testing.assert_allclose(m1.covariance,ref.covariance,atol=3e-14,rtol=3e-14)

    def test_invalid_multichannel_model(self):
        c=contract(n=4,overlap=2,count=2,bins=(0,1,2),window="boxcar",
                   detrend=False,tail=1,channels=("A","E"))
        r=np.zeros((c.geometry.used_samples,2,2))
        r[0]=np.eye(2)
        m=multichannel_fourier_model(r,c,model_id="white",**BUDGET)
        obs=observe_multichannel_fourier(np.zeros((c.geometry.sampling.sample_axis.sample_count,2)),c,**BUDGET)
        with self.assertRaises(ValueError):
            obs.nll(m,**BUDGET)
        with self.assertRaises(MemoryError):
            multichannel_fourier_model(r,c,model_id="white",max_working_bytes=16,max_terms=10000)
        with self.assertRaises(ValueError):
            multichannel_fourier_model(r,c,model_id="white",max_working_bytes=1000000,max_terms=1)
        r[0,0,1]=.3
        with self.assertRaises(ValueError):
            multichannel_fourier_model(r,c,model_id="asymmetric zero lag",**BUDGET)
        r[0,0,1]=0.
        r[1]=[[0.,.9],[.9,.9]]
        with self.assertRaises(ValueError):
            multichannel_fourier_model(r,c,model_id="non-PD positive lag",**BUDGET)
