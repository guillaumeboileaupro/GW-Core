# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
import unittest
import numpy as np

from test_time_varying_fourier import contract, dense_oracle, directed_lags, BUDGET, HAS_NATIVE
from gw_core.time_varying_fourier import apply_sampled_response, time_varying_fourier_model


class LookaheadContractTests(unittest.TestCase):
    def test_signed_lags_and_exact_bounds(self):
        c=replace(contract(delays=(0,2,5)),lookahead_samples=2)
        self.assertEqual(c.physical_delays,(-2,0,3))
        self.assertEqual(c.latent_first_sample_index,c.observation.first_sample_index-3)
        self.assertEqual(c.latent_stop_sample_index,
                         c.observation.first_sample_index+c.observation.geometry.used_samples+2)
        self.assertEqual(c.latent_samples,c.observation.geometry.used_samples+5)
        for bad in (True,-1,6,1.5):
            with self.assertRaises(ValueError):replace(c,lookahead_samples=bad)


@unittest.skipUnless(HAS_NATIVE,"pinned time-varying native kernel unavailable")
class LookaheadNativeTests(unittest.TestCase):
    def test_future_and_past_samples_without_epoch_shift(self):
        c=replace(contract(delays=(0,2,5)),lookahead_samples=2)
        n=c.observation.geometry.used_samples
        h=np.zeros(c.response_shape)
        h[:,0]=np.eye(2)*.25  # physical future t+2
        h[:,1]=np.eye(2)*1.5 # physical present t
        h[:,2]=np.eye(2)*-.4 # physical past t-3
        x=np.arange(c.latent_samples*2,dtype=float).reshape(c.latent_shape)
        y=apply_sampled_response(x,h,c,**BUDGET)
        ref=.25*x[5:5+n]+1.5*x[3:3+n]-.4*x[:n]
        np.testing.assert_allclose(y,ref,rtol=2e-15,atol=2e-14)
        r=directed_lags(c.latent_samples,.65,np.ones(2))
        _,_,expected=dense_oracle(c,h,r)
        m=time_varying_fourier_model(r,h,c,model_id="centered",**BUDGET)
        np.testing.assert_allclose(m.covariance,expected,rtol=1e-12,atol=1e-13)
        with self.assertRaises(ValueError):
            apply_sampled_response(x[:-1],h,c,**BUDGET)
