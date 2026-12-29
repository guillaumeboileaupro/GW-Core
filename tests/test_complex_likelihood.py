from dataclasses import replace
import hashlib
import unittest

import numpy as np

from gw_core.complex_likelihood import IndependentComplexObservation, complex_nll, affine_grid_nll
from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
from gw_core.spectral_provenance import SpectralRecord, SpectrumKind

try:
    import gw_rust_native
    HAS_NATIVE = hasattr(gw_rust_native, "complex_affine_grid_nll")
except ImportError:
    HAS_NATIVE = False


def fixture(n=8, window="boxcar", overlap=0, detrend=False, band=(1.,3.)):
    x = np.random.default_rng(42).normal(size=(3*n,3))
    axis = SampleAxis(float(n),len(x))
    w = welch_matrix(x,axis,("X","Y","Z"),"fractional_frequency",segment_samples=n,
                     overlap_samples=overlap,window=window,detrend_mean=detrend)
    return SpectralRecord.from_welch(
        w, observable=Observable.FRACTIONAL_FREQUENCY, analysis_band_hz=band,
        calibration_id="synthetic-fractional-frequency-v1", source_id="boxcar-fixture",
        source_sha256=(hashlib.sha256(x.tobytes()).hexdigest(),))


def admit(x, **overrides):
    args = dict(expected_observable=Observable.FRACTIONAL_FREQUENCY,
                expected_calibration_id="synthetic-fractional-frequency-v1",
                independence_evidence_id="independently seeded white Gaussian fixture")
    args.update(overrides)
    return IndependentComplexObservation(x, **args)


def model(record, matrix):
    s = record.spectrum
    array = np.broadcast_to(np.asarray(matrix),s.values.shape)
    return SpectralRecord(SpectralMatrix(s.frequencies,s.channels,s.amplitude_unit,array),
                          replace(record.provenance,kind=SpectrumKind.MODEL,sampling=None))


class AdmissionTests(unittest.TestCase):
    def test_interior_and_odd_last_bin(self):
        self.assertEqual(admit(fixture()).independent_count,3)
        self.assertEqual(admit(fixture(9,band=(1.,4.))).indices.tolist(),[1,2,3,4])

    def test_reject_inadmissible_estimation(self):
        for rec in (fixture(overlap=2), fixture(window="hann"), fixture(detrend=True),
                    fixture(band=(0.,3.)), fixture(band=(1.,4.))):
            with self.assertRaises(ValueError):
                admit(rec)
        for kwargs in (dict(expected_calibration_id="unverified"),dict(independence_evidence_id=""),
                       dict(expected_observable=Observable.STRAIN)):
            with self.assertRaises(ValueError):
                admit(fixture(),**kwargs)

    def test_model_contract(self):
        x = fixture()
        qualified = admit(x)
        m = model(x,np.eye(3))
        self.assertEqual(qualified.model_values(m).shape,(3,3,3))
        for bad in (x, model(fixture(band=(2.,3.)),np.eye(3)),
                    SpectralRecord(m.spectrum,replace(m.provenance,calibration_id="other")),
                    SpectralRecord(m.spectrum.project(np.eye(3),("A","E","T")),m.provenance)):
            with self.assertRaises(ValueError):
                qualified.model_values(bad)


@unittest.skipUnless(HAS_NATIVE,"pinned native likelihood not installed")
class NativeTests(unittest.TestCase):
    def test_covariance_grid_and_independent_oracle(self):
        x = fixture()
        obs = admit(x)
        b = model(x,np.diag([2.,3.,1.5]))
        a = model(x, np.array([[1.,.2+.4j,0],[.2-.4j,1.,0],[0,0,.2]]))
        c = model(x,np.diag([.1,.3,.5]))
        axis = [0.,.5,1.]
        got = obs.affine_grid(b,a,c,axis,axis,workers=1,max_working_bytes=100000)
        par = obs.affine_grid(b,a,c,axis,axis,workers=4,max_working_bytes=100000)
        np.testing.assert_array_equal(got,par)
        s = x.spectrum.values[obs.indices]
        for i,u in enumerate(axis):
            for j,v in enumerate(axis):
                mat = obs.model_values(b)+u*obs.model_values(a)+v*obs.model_values(c)
                ref = obs.independent_count*np.sum(np.linalg.slogdet(mat)[1]+
                    np.trace(np.linalg.solve(mat,s),axis1=1,axis2=2).real+3*np.log(np.pi))
                self.assertAlmostEqual(got[i,j],ref,delta=2e-12)
                self.assertAlmostEqual(complex_nll(s,mat,independent_count=3),ref,delta=2e-12)
        self.assertAlmostEqual(obs.nll(b),got[0,0],delta=2e-12)
        with self.assertRaises(MemoryError):
            obs.affine_grid(b,a,c,axis,axis,workers=1,max_working_bytes=10)
        with self.assertRaises(ValueError):
            complex_nll(s,s,independent_count=True)
        with self.assertRaises(ValueError):
            affine_grid_nll(s,s,s,s,axis,axis,independent_count=3,workers=0,max_working_bytes=100000)
