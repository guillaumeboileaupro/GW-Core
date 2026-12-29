# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry
from gw_core.multichannel_fourier import MultichannelFourierContract, multichannel_fourier_model
from gw_core.time_varying_fourier import (TimeVaryingFourierContract,SampledLinearResponseContract,
    observe_time_varying_fourier,apply_sampled_response,time_varying_fourier_model)

try:
    from gw_rust_native import StationaryFourierPlan
    HAS_NATIVE=hasattr(StationaryFourierPlan,"time_varying_covariance")
except ImportError:
    HAS_NATIVE=False

BUDGET=dict(max_working_bytes=16_000_000,max_terms=40_000_000)


def contract(n=8,overlap=3,count=3,bins=(1,3),window="hann",
             detrend=True,tail=2,delays=(0,2)):
    length=n+(count-1)*(n-overlap)+tail
    g=FourierGeometry(EmpiricalSampling(SampleAxis(float(n),length),n,overlap,count,
                                         tail,window,detrend),bins)
    o=TimeVaryingFourierContract(g,("output-A","output-E"),Observable.STRAIN,
                   ("cal-a","cal-e"),"explicit synthetic sample-grid",1000,"zero-mean Gaussian fixture")
    return SampledLinearResponseContract(o,("latent-1","latent-2"),Observable.STRAIN,
                                         delays,"time-dependent taps","stationary latent Gaussian")


def response_fixture(c):
    length=c.observation.geometry.used_samples
    t=np.arange(length)*.37
    h=np.empty(c.response_shape)
    h[:,0,0,0]=1+.25*np.sin(t)
    h[:,0,1,1]=1-.2*np.cos(t)
    h[:,0,0,1]=.15*np.cos(t)
    h[:,0,1,0]=.12*np.sin(t)
    h[:,1,0,0]=.1*np.cos(t)
    h[:,1,0,1]=.25*np.sin(t)
    h[:,1,1,0]=.3*np.cos(t)
    h[:,1,1,1]=-.2*np.sin(t)
    return h


def directed_lags(length,rho,scale):
    h=np.arange(length)
    r=np.empty((length,2,2))
    r[:,0,0]=r[:,1,1]=rho**h
    r[:,0,1]=.6*rho**abs(h-1)
    r[:,1,0]=.6*rho**(h+1)
    return r*scale[:,None]*scale[None,:]


def dense_oracle(c,h,r):
    o=c.observation;g=o.geometry;s=g.sampling
    n=s.segment_samples
    used=g.used_samples
    latent=c.latent_samples
    outputs=len(o.channels);latents=len(c.latent_channels)
    # Explicit dense sampled operator, including the actual prehistory.
    op=np.zeros((used,outputs,latent,latents))
    for t in range(used):
        for j,delay in enumerate(c.delays):
            op[t,:,t+c.delays[-1]-delay,:]+=h[t,j]
    op=op.reshape(used*outputs,latent*latents)
    dense=np.empty((latent,latents,latent,latents))
    for t in range(latent):
        for u in range(latent):
            dense[t,:,u,:]=r[u-t] if u>=t else r[t-u].T
    dense=dense.reshape(latent*latents,latent*latents)
    w=np.ones(n) if s.window=="boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w/=np.linalg.norm(w)
    rows=[]
    for segment,ch,k,part in o.row_labels:
        v=w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        v=v.real if part=="real" else v.imag
        if s.detrend_mean:v=v-v.mean()
        row=np.zeros((used,outputs))
        start=segment*(n-s.overlap_samples)
        row[start:start+n,o.channels.index(ch)]=v
        rows.append(row.ravel())
    a=np.asarray(rows)
    b=a@op
    return op,b,b@dense@b.T


class ContractTests(unittest.TestCase):
    def test_explicit_time_and_prehistory(self):
        c=contract()
        self.assertEqual(c.latent_first_sample_index,998)
        self.assertEqual(c.latent_samples,c.observation.geometry.used_samples+2)
        with self.assertRaises(ValueError):replace(c,delays=(2,0))
        with self.assertRaises(ValueError):replace(c,delays=(False,2))
        with self.assertRaises(ValueError):replace(c,latent_channels=("x","x"))
        with self.assertRaises(ValueError):replace(c.observation,first_sample_index=1.5)
        with self.assertRaises(ValueError):replace(c.observation,time_grid_id="")
        self.assertEqual(c.observation.row_labels[:3],((0,"output-A",1,"real"),
                       (0,"output-A",1,"imag"),(0,"output-A",3,"real")))


@unittest.skipUnless(HAS_NATIVE,"pinned time-varying native kernel unavailable")
class ExactTests(unittest.TestCase):
    def test_dense_response_covariance_and_nll(self):
        for c,rho in ((contract(),.65),(contract(n=7,overlap=0,count=2,bins=(0,1,3),
                                              window="boxcar",detrend=False),-.5)):
            g=c.observation.geometry
            h=response_fixture(c)
            scales=np.array([1e-22,2e-22])
            r=directed_lags(c.latent_samples,rho,scales)
            op,b,expected=dense_oracle(c,h,r)
            m=time_varying_fourier_model(r,h,c,model_id="fixture",**BUDGET)
            sd=np.sqrt(np.diag(expected))
            norm=expected/sd[:,None]/sd[None,:]
            np.testing.assert_allclose(m.covariance/sd[:,None]/sd[None,:],
                                       norm,atol=5e-13,rtol=5e-13)
            latent=np.random.default_rng(42).standard_normal(c.latent_shape)*scales
            y=apply_sampled_response(latent,h,c,**BUDGET)
            np.testing.assert_allclose(y,(op@latent.ravel()).reshape(y.shape),rtol=2e-13,atol=1e-35)
            self.assertFalse(y.flags.writeable)
            samples=np.zeros((g.sampling.sample_axis.sample_count,2))
            samples[:g.used_samples]=y
            obs=observe_time_varying_fourier(samples,c.observation,**BUDGET)
            z=b@latent.ravel()/sd
            np.testing.assert_allclose(obs.coefficients/sd,z,atol=3e-13,rtol=3e-13)
            ref=.5*(len(z)*np.log(2*np.pi)+2*np.log(sd).sum()+np.linalg.slogdet(norm)[1]
                     +z@np.linalg.solve(norm,z))
            self.assertAlmostEqual(obs.nll(m,**BUDGET),ref,delta=4e-10)
            self.assertFalse(m.covariance.flags.writeable)
            self.assertFalse(obs.coefficients.flags.writeable)
            changed=replace(c,observation=replace(c.observation,first_sample_index=1001))
            bad=time_varying_fourier_model(r,h,changed,model_id="wrong-grid",**BUDGET)
            with self.assertRaises(ValueError):obs.nll(bad,**BUDGET)

    def test_stationary_identity_limit(self):
        c=contract(delays=(0,))
        o=c.observation;g=o.geometry
        h=np.broadcast_to(np.eye(2),(g.used_samples,1,2,2)).copy()
        r=directed_lags(c.latent_samples,.7,np.ones(2))
        model=time_varying_fourier_model(r,h,c,model_id="identity",**BUDGET)
        ref_contract=MultichannelFourierContract(g,o.channels,o.observable,
                             o.calibration_ids,"stationary fixture")
        ref=multichannel_fourier_model(r,ref_contract,model_id="identity",**BUDGET)
        np.testing.assert_allclose(model.covariance,ref.covariance,atol=5e-14,rtol=5e-14)

    def test_invalid_finite_support_covariance_and_budget(self):
        c=contract()
        h=response_fixture(c)
        r=directed_lags(c.latent_samples,.65,np.ones(2))
        with self.assertRaises(ValueError):
            apply_sampled_response(np.zeros(c.latent_shape)[2:],h,c,**BUDGET)
        with self.assertRaises(ValueError):
            time_varying_fourier_model(r[:-1],h,c,model_id="short",**BUDGET)
        with self.assertRaises(MemoryError):
            time_varying_fourier_model(r,h,c,model_id="budget",max_working_bytes=32,max_terms=10000)
        with self.assertRaises(ValueError):
            time_varying_fourier_model(r,h,c,model_id="work",max_working_bytes=16_000_000,max_terms=1)
        broken=r.copy();broken[1,0,1]=2.
        with self.assertRaises(ValueError):
            time_varying_fourier_model(broken,h,c,model_id="invalid",**BUDGET)
        h.fill(0.)
        m=time_varying_fourier_model(r,h,c,model_id="rank-zero",**BUDGET)
        obs=observe_time_varying_fourier(np.zeros((c.observation.geometry.sampling.sample_axis.sample_count,2)),
                                         c.observation,**BUDGET)
        with self.assertRaises(ValueError):obs.nll(m,**BUDGET)
