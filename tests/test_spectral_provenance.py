from dataclasses import replace
import hashlib
import json
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
from gw_core.spectral_provenance import (
    EmpiricalSampling, SpectralRecord, SpectralProvenance, SpectrumKind,
)


class SpectralProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).normal(size=(37, 2))
        self.axis = SampleAxis(8., len(self.x))
        self.kw = dict(analysis_band_hz=(1., 3.), calibration_id="strain-SI-v1",
                       source_id="fixture", source_sha256=(hashlib.sha256(self.x.tobytes()).hexdigest(),))
        self.ch = ("one", "two")

    def test_periodogram_round_trip(self):
        p = periodogram(self.x, self.axis, self.ch, Observable.STRAIN)
        q = SpectralRecord.from_periodogram(p, **self.kw)
        self.assertIs(q.provenance.kind, SpectrumKind.PERIODOGRAM)
        j = q.provenance.to_json()
        self.assertEqual(SpectralProvenance.from_json(j).to_json(), j)
        self.assertEqual(SpectralProvenance.from_json(j), q.provenance)
        self.assertEqual(SpectralRecord(p.spectrum, SpectralProvenance.from_json(j)), q)

    def test_welch_overlap_is_not_independence(self):
        w = welch_matrix(self.x, self.axis, self.ch, "strain", segment_samples=12,
                         overlap_samples=5, window="hann", detrend_mean=True)
        q = SpectralRecord.from_welch(w, observable=Observable.STRAIN, **self.kw)
        s = q.provenance.sampling
        self.assertEqual((s.segment_count,s.discarded_tail_samples), (4,4))
        self.assertEqual(q.provenance, SpectralProvenance.from_json(q.provenance.to_json()))
        self.assertNotIn("independent", q.provenance.to_json())
        with self.assertRaises(ValueError):
            SpectralRecord(q.spectrum, replace(q.provenance, kind=SpectrumKind.PERIODOGRAM))

    def test_model_observable_and_band_validation(self):
        m = SpectralMatrix(FrequencyAxis((1., 2., 3.)), self.ch, "strain",
                           np.tile(np.eye(2),(3,1,1)))
        p = SpectralProvenance(SpectrumKind.MODEL, Observable.STRAIN, **self.kw)
        SpectralRecord(m, p)
        with self.assertRaises(ValueError):
            SpectralRecord(m, replace(p, observable=Observable.FRACTIONAL_FREQUENCY))
        for band in ((0., 2.), (1., 4.), (1.1, 1.2)):
            with self.assertRaises(ValueError):
                SpectralRecord(m, replace(p, analysis_band_hz=band))

    def test_reject_inconsistent_serialized_metadata(self):
        p = SpectralRecord.from_periodogram(periodogram(
            self.x,self.axis,self.ch,Observable.STRAIN), **self.kw).provenance
        for key,val in (("schema_version",2),("kind","averaged_empirical_csd"),
                        ("source_sha256",["bad"]),("sampling",None),("unknown",1)):
            data = json.loads(p.to_json())
            data[key] = val
            with self.assertRaises(ValueError):
                SpectralProvenance.from_json(json.dumps(data))
        with self.assertRaises(ValueError):
            SpectralProvenance.from_json(p.to_json()[:-1]+',"schema_version":1}')
        with self.assertRaises(ValueError):
            replace(p.sampling,segment_count=2)
        with self.assertRaises(ValueError):
            SpectralRecord(
                periodogram(self.x,self.axis,self.ch,Observable.STRAIN).spectrum,
                replace(p,sampling=EmpiricalSampling(SampleAxis(9.,37),37,0,1,0,"boxcar",False)))

    def test_single_welch_not_averaged(self):
        w = welch_matrix(self.x, self.axis, self.ch, "strain",segment_samples=37)
        with self.assertRaises(ValueError):
            SpectralRecord.from_welch(w, observable=Observable.STRAIN, **self.kw)


if __name__ == "__main__":
    unittest.main()
