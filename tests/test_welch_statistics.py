# SPDX-License-Identifier: GPL-3.0-only
import importlib.util
import unittest
from dataclasses import replace
import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.welch_statistics import white_gaussian_welch_moments

try:
    from gw_rust_native import white_welch_relative_covariance
    HAS_NATIVE=True
except ImportError:
    HAS_NATIVE=False


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.sampling=EmpiricalSampling(SampleAxis(16.,40),16,8,4,0,"hann",False)

    def evaluate(self,sampling,bins,**kw):
        cfg=dict(white_gaussian_assumption_id="controlled synthetic white noise",
                 max_working_bytes=100000,max_dft_terms=100000)
        cfg.update(kw)
        return white_gaussian_welch_moments(sampling,bins,**cfg)

    def test_invalid_metadata_bins_and_assumptions(self):
        for bins in ((1,1),(4,2),(-1,),(9,),(True,)):
            with self.assertRaises(ValueError): self.evaluate(self.sampling,bins)
        with self.assertRaises(ValueError): self.evaluate(replace(self.sampling,detrend_mean=True),(1,))
        with self.assertRaises(ValueError): self.evaluate(self.sampling,(1,),white_gaussian_assumption_id="")

    @unittest.skipUnless(HAS_NATIVE,"pinned native moments unavailable")
    def test_direct_covariance_and_dof(self):
        # Independent dense DFT linear operator on the full real record.
        n=16
        bins=(0,1,2,7,8)
        out=self.evaluate(self.sampling,bins)
        w=.5-.5*np.cos(2*np.pi*np.arange(n)/n)
        w/=np.linalg.norm(w)
        rows=np.zeros((len(bins),4,40),complex)
        for i,k in enumerate(bins):
            for h in range(4):
                rows[i,h,8*h:8*h+n]=w*np.exp(-2j*np.pi*k*np.arange(n)/n)
        c=np.einsum("ksm,ltm->kslt",rows,rows.conj())
        p=np.einsum("ksm,ltm->kslt",rows,rows)
        exact=(abs(c)**2+abs(p)**2).mean(axis=(1,3))
        np.testing.assert_allclose(out.relative_covariance,exact,rtol=2e-13,atol=2e-15)
        np.testing.assert_array_equal(out.frequencies_hz,bins)
        np.testing.assert_allclose(out.equivalent_dof,2/np.diag(exact),rtol=2e-13)
        self.assertFalse(out.relative_covariance.flags.writeable)
        with self.assertRaises(MemoryError): self.evaluate(self.sampling,bins,max_working_bytes=1)
        with self.assertRaises(ValueError): self.evaluate(self.sampling,bins,max_dft_terms=1)
        # The result is a moment diagnostic, not an independence attestation.
        self.assertGreater(out.correlation[1,2],0.)
        # DC and Nyquist have the same normalized autocovariance here.
        self.assertAlmostEqual(out.equivalent_dof[0],out.equivalent_dof[-1],delta=1e-12)
