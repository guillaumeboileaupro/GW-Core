# SPDX-License-Identifier: GPL-3.0-only
import unittest
import numpy as np
from gw_core.sky import SkyQuadrature, gauss_legendre_sky


class SkyTests(unittest.TestCase):
    def test_isotropic_moments_and_frame(self):
        q=gauss_legendre_sky(6,12,frame_id="fixture_cartesian")
        self.assertAlmostEqual(q.weights.sum(),4*np.pi)
        self.assertAlmostEqual(2*q.polarization_fractions.sum(),1.)
        np.testing.assert_allclose(q.weights@q.k,0.,atol=1e-14)
        np.testing.assert_allclose(q.k.T@(q.weights[:,None]*q.k),4*np.pi/3*np.eye(3),atol=2e-14)
        self.assertEqual(q.identity(),gauss_legendre_sky(6,12,frame_id="fixture_cartesian").identity())
        self.assertNotEqual(q.identity(),gauss_legendre_sky(6,12,frame_id="different_frame").identity())
        self.assertFalse(q.k.flags.writeable)
        with self.assertRaises(ValueError):
            gauss_legendre_sky(6,12,max_nodes=71)
        with self.assertRaises(ValueError):
            SkyQuadrature(q.k,q.u,-q.v,q.weights)
