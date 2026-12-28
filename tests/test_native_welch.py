# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import unittest

import numpy as np
from scipy.signal import csd

from gw_core.contracts import SampleAxis
from gw_core.native_welch import welch_matrix_native
from gw_core.spectral_matrix import welch_matrix

HAS_NATIVE = importlib.util.find_spec("gw_rust_native") is not None


@unittest.skipUnless(HAS_NATIVE, "optional native wheel not installed")
class NativeWelchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=147)
        self.data = np.column_stack((x, np.roll(x,2)+rng.normal(size=147)*0.1))
        self.axis = SampleAxis(16., len(self.data))
        self.meta = (self.data, self.axis, ("X","Y"), "strain")

    def test_scipy_and_numpy_odd_even_grid_cross_phase(self):
        for n in (31,32):
            for window in ("boxcar","hann"):
                kwargs = dict(segment_samples=n, overlap_samples=12,
                              detrend_mean=True, window=window)
                ref = welch_matrix(*self.meta, **kwargs)
                out = welch_matrix_native(*self.meta, **kwargs, workers=4,
                                          batch_segments=3,max_working_bytes=1<<20)
                self.assertEqual(out.segment_count,ref.segment_count)
                self.assertEqual(out.discarded_tail_samples,ref.discarded_tail_samples)
                self.assertEqual(out.spectrum.channels,ref.spectrum.channels)
                self.assertEqual(out.spectrum.amplitude_unit,ref.spectrum.amplitude_unit)
                np.testing.assert_allclose(out.spectrum.values,ref.spectrum.values,
                                           rtol=1e-12,atol=1e-15)
                f, cross = csd(self.data[:,1],self.data[:,0],fs=16.,window=window,
                               nperseg=n,noverlap=12,detrend="constant",scaling="density")
                np.testing.assert_allclose(out.spectrum.frequencies.frequencies_hz,f)
                np.testing.assert_allclose(out.spectrum.values[:,0,1],cross,
                                           rtol=1e-12,atol=1e-15)

    def test_bitwise_across_batches_workers(self):
        kwargs = dict(segment_samples=32,overlap_samples=16,max_working_bytes=1<<20)
        a = welch_matrix_native(*self.meta,**kwargs,workers=1,batch_segments=1)
        b = welch_matrix_native(*self.meta,**kwargs,workers=4,batch_segments=5)
        self.assertEqual(a.spectrum.values.tobytes(),b.spectrum.values.tobytes())

    def test_parseval_dc_nyquist_and_small_physical_values(self):
        n = 16
        data = np.column_stack((np.ones(n),(-1.)**np.arange(n)))*1e-21
        out = welch_matrix_native(data,SampleAxis(8.,n),("X","Y"),"strain",
                                   segment_samples=n,window="boxcar",
                                   max_working_bytes=1<<20)
        expected = np.zeros((9,2,2))
        expected[0,0,0] = expected[-1,1,1] = 2e-42
        np.testing.assert_allclose(out.spectrum.values,expected,rtol=1e-13,atol=1e-55)

    def test_budget_and_cancel(self):
        from gw_rust_native import CancelToken
        with self.assertRaises(MemoryError):
            welch_matrix_native(*self.meta,segment_samples=32,max_working_bytes=64)
        token = CancelToken()
        token.cancel()
        with self.assertRaises(RuntimeError):
            welch_matrix_native(*self.meta,segment_samples=32,max_working_bytes=1<<20,
                                cancel=token)


if __name__ == "__main__":
    unittest.main()
