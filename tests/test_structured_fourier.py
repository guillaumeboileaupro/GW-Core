# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest
import numpy as np

from test_multichannel_fourier import contract, analytical_lags, dense_oracle, BUDGET
from gw_core.multichannel_fourier import (observe_multichannel_fourier,
    multichannel_fourier_model, structured_multichannel_fourier_model)

try:
    from gw_rust_native import StationaryFourierPlan, block_toeplitz_nll
    HAS_NATIVE=hasattr(StationaryFourierPlan,"multichannel_covariance_blocks")
except ImportError:
    HAS_NATIVE=False


class GeometryTests(unittest.TestCase):
    def test_rows_per_segment(self):
        c=contract()
        self.assertEqual(c.rows_per_segment,12)
        self.assertEqual(c.dimension,c.rows_per_segment*c.geometry.sampling.segment_count)


@unittest.skipUnless(HAS_NATIVE,"pinned structured native kernel unavailable")
class StructuredFourierTests(unittest.TestCase):
    def test_oriented_blocks_and_absolute_nll(self):
        mix=np.array([[1.,0.,0.],[.2,.9,0.],[.1,-.2,1.]])
        delay=np.array([[0.,0.,0.],[.5,0.,0.],[0.,-.4,0.]])
        scale=np.array([1e-22,2e-18,3e-25])
        for c,rho in ((contract(),.65),
                      (contract(n=7,overlap=0,count=4,bins=(0,1,3),
                                window="boxcar",detrend=False),-.5)):
            g=c.geometry
            r=analytical_lags(g.used_samples,rho,mix,delay,scale)
            a,expected=dense_oracle(c,r)
            m=structured_multichannel_fourier_model(r,c,model_id="structured",**BUDGET)
            dense=multichannel_fourier_model(r,c,model_id="dense",**BUDGET)
            self.assertEqual(m.cross_lags_sha256,dense.cross_lags_sha256)
            q=c.rows_per_segment
            self.assertEqual(m.covariance_blocks.shape,(g.sampling.segment_count,q,q))
            self.assertFalse(m.covariance_blocks.flags.writeable)
            sd=np.sqrt(np.diag(expected))
            norm=expected/sd[:,None]/sd[None,:]
            for h in range(g.sampling.segment_count):
                block_norm=m.covariance_blocks[h]/sd[:q,None]/sd[None,h*q:(h+1)*q]
                np.testing.assert_allclose(block_norm,norm[:q,h*q:(h+1)*q],atol=4e-13,rtol=4e-13)
            sample=np.random.default_rng(42).standard_normal(
                (g.sampling.sample_axis.sample_count,len(c.channels)))*scale
            obs=observe_multichannel_fourier(sample,c,**BUDGET)
            z=(a@sample[:g.used_samples].ravel())/sd
            ref=.5*(c.dimension*np.log(2*np.pi)+2*np.log(sd).sum()
                    +np.linalg.slogdet(norm)[1]+z@np.linalg.solve(norm,z))
            self.assertAlmostEqual(obs.nll(m,**BUDGET),ref,delta=4e-10)
            self.assertAlmostEqual(obs.nll(m,**BUDGET),obs.nll(dense,**BUDGET),delta=4e-10)
            wrong=replace(c,calibration_ids=("other",*c.calibration_ids[1:]))
            bad=structured_multichannel_fourier_model(r,wrong,model_id="wrong",**BUDGET)
            with self.assertRaises(ValueError):
                obs.nll(bad,**BUDGET)

    def test_linear_storage_under_discriminating_budget(self):
        c=contract(n=4,overlap=0,count=64,bins=(1,),window="boxcar",
                   detrend=False,tail=1,channels=("A","E"))
        length=c.geometry.used_samples
        r=np.zeros((length,2,2))
        r[:,0,0]=r[:,1,1]=.5**np.arange(length)
        budget=dict(max_working_bytes=100_000,max_terms=40_000_000)
        m=structured_multichannel_fourier_model(r,c,model_id="bounded",**budget)
        self.assertEqual(m.covariance_blocks.nbytes,8192)
        obs=observe_multichannel_fourier(
            np.zeros((c.geometry.sampling.sample_axis.sample_count,2)),c,**budget)
        self.assertTrue(np.isfinite(obs.nll(m,**budget)))
        with self.assertRaises(MemoryError):
            multichannel_fourier_model(r,c,model_id="dense over budget",**budget)

    def test_redundant_projected_coordinates_reject(self):
        c=contract(n=4,overlap=2,count=2,bins=(0,1,2),window="boxcar",
                   detrend=False,tail=1,channels=("A","E"))
        r=np.zeros((c.geometry.used_samples,2,2));r[0]=np.eye(2)
        m=structured_multichannel_fourier_model(r,c,model_id="redundant",**BUDGET)
        obs=observe_multichannel_fourier(
            np.zeros((c.geometry.sampling.sample_axis.sample_count,2)),c,**BUDGET)
        with self.assertRaises(ValueError):
            obs.nll(m,**BUDGET)
        r[1]=[[0.,.9],[.9,.9]]
        with self.assertRaises(ValueError):
            structured_multichannel_fourier_model(r,c,model_id="non-PD",**BUDGET)
