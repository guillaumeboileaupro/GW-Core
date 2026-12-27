# SPDX-License-Identifier: GPL-3.0-only
import unittest

from gw_core.spectral import project_covariance


class SpectralProjectionTests(unittest.TestCase):
    def setUp(self):
        self.c = ((4, 1 + 2j), (1 - 2j, 9))

    def test_identity(self):
        self.assertEqual(project_covariance(self.c, ((1, 0), (0, 1))), self.c)

    def test_permutation(self):
        self.assertEqual(
            project_covariance(self.c, ((0, 1), (1, 0))),
            ((9, 1 - 2j), (1 + 2j, 4)),
        )

    def test_complex_phase_and_rank_reduction(self):
        self.assertEqual(project_covariance(self.c, ((1, 1j),)), ((17,),))
        self.assertEqual(project_covariance(self.c, ((1, 1),)), ((15,),))

    def test_diagonal_covariance(self):
        self.assertEqual(
            project_covariance(((2, 0), (0, 3)), ((1, 1), (1, -1))),
            ((5, -1), (-1, 5)),
        )

    def test_zero_and_tiny_scale(self):
        self.assertEqual(project_covariance(self.c, ((0, 0),)), ((0,),))
        actual = project_covariance(((1e-48, 0), (0, 2e-48)), ((1, 1),))
        self.assertAlmostEqual(actual[0][0].real / 1e-48, 3)

    def test_invalid_shapes(self):
        for c, w in (
            ((), ((1,),)),
            (((1, 2),), ((1,),)),
            (((1, 2), (3,)), ((1, 2),)),
            (self.c, ()),
            (self.c, ((1,),)),
            (self.c, ((1, 2), (1,))),
        ):
            with self.subTest(c=c, w=w), self.assertRaises(ValueError):
                project_covariance(c, w)

    def test_nonfinite_inputs_and_overflow(self):
        for value in (float("nan"), float("inf"), complex(0, float("inf"))):
            with self.subTest(value=value), self.assertRaises(ValueError):
                project_covariance(((value,),), ((1,),))
            with self.assertRaises(ValueError):
                project_covariance(((1,),), ((value,),))
        with self.assertRaises(ValueError):
            project_covariance(((1e308,),), ((1e308,),))
