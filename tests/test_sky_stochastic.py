# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.sky import gauss_legendre_sky
from gw_core.sky_stochastic import IndependentSkySampler


class SkySamplerTests(unittest.TestCase):
    def make_sampler(self,n=17,prefix=(1,)):
        p=np.full(n//2+1,2e-40)
        p[0]=0
        if n%2==0:p[-1]=0
        p[2]=0
        return IndependentSkySampler(SampleAxis(32.,n),p,gauss_legendre_sky(3,8),31,prefix)

    def test_exact_rng_and_interior_coefficients(self):
        for n in (16,17):
            s=self.make_sampler(n)
            i=3
            rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(31,spawn_key=(1,7,i))))
            shape=(n//2+1,2)
            scale=np.sqrt(s.total_strain_psd[:,None])*np.sqrt(32.)*np.sqrt(n/4)
            expected=(rng.standard_normal(shape)*scale+1j*rng.standard_normal(shape)*scale)
            expected*=np.sqrt(s.sky.weights[i]/(8*np.pi))
            actual=s.draw_node(7,i)
            np.testing.assert_array_equal(actual,expected)
            self.assertTrue(np.all(actual[0]==0))
            self.assertTrue(np.all(actual[2]==0))
            if n%2==0:self.assertTrue(np.all(actual[-1]==0))
            idx=np.array([1,3,(n-1)//2])
            cube=s.draw_selected(7,idx)
            np.testing.assert_array_equal(actual[idx],cube[:,i])
            self.assertFalse(np.array_equal(cube,s.draw_selected(8,idx)))
            self.assertFalse(np.array_equal(cube,self.make_sampler(n,(2,)).draw_selected(7,idx)))

    def test_independent_ensemble_and_sky_weight(self):
        s=self.make_sampler()
        a=np.array([s.draw_selected(i,[3]) for i in range(1024)])[:,0,:,:]
        expected=32.*17*s.total_strain_psd[3]*s.sky.polarization_fractions/2
        measured=np.mean(abs(a)**2,axis=0)
        self.assertLess(float(np.max(abs(measured/expected[:,None]-1))),.14)
        modes=a.reshape(1024,-1)/np.sqrt(np.repeat(expected,2))
        c=modes.T@modes.conj()/len(modes)
        off=c-np.diag(np.diag(c))
        self.assertLess(float(np.max(abs(off))),.14)

    def test_invalid_budget_ids_and_bins(self):
        s=self.make_sampler(16)
        with self.assertRaises(ValueError):s.draw_selected(1,[1,7],max_latent_bytes=64*2*len(s.sky.k)-1)
        for idx in ([0],[8],[2,1],[1,1],[1.0]):
            with self.assertRaises(ValueError):s.draw_selected(1,idx)
        with self.assertRaises(ValueError):s.draw_node(-1,0)
        with self.assertRaises(ValueError):s.draw_node(1,len(s.sky.k))
        with self.assertRaises(ValueError):
            IndependentSkySampler(s.sample_axis,s.total_strain_psd,s.sky,1,max_grid_bytes=1)
