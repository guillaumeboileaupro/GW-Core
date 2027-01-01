# SPDX-License-Identifier: GPL-3.0-only
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gw_core.contracts import FrequencyAxis, SampleAxis
from gw_core.periodogram import Observable, periodogram
from gw_core.spectral_artifact import (
    Epoch, SpectralArtifact, SpectralContext, read_artifact, write_artifact,
)
from gw_core.spectral_matrix import SpectralMatrix, welch_matrix
from gw_core.spectral_provenance import SpectralProvenance, SpectralRecord, SpectrumKind

CONTEXT = SpectralContext(Epoch("TCB", "2035-01-01T00:00:00", 100, 250_000_000),
                          "SSB-ICRS", "TDI2-XYZ", "synthetic-response", "3", "1.2")
CONSUMER = dict(channels=("X", "Y"), frame_id="SSB-ICRS", channel_basis_id="TDI2-XYZ",
                response_id="synthetic-response", response_version="3",
                calibration_id="synthetic-cal", calibration_version="1.2")


def seal(header: bytes, payload: bytes) -> bytes:
    """Independent writer following docs/SPECTRAL_ARTIFACT.md."""
    body = b"GWCSPEC\n"+struct.pack("<Q", len(header))+header+payload
    return body+hashlib.sha256(body).digest()


def unpack(data: bytes):
    size = struct.unpack_from("<Q", data, 8)[0]
    return json.loads(data[16:16+size]), data[16+size:-32]


def edited(data: bytes, change) -> bytes:
    """Apply a change and recompute checksums, so that only it can be rejected."""
    header, payload = unpack(data)
    payload = change(header) or payload
    header["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    return seal(json.dumps(header).encode("ascii"), payload)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(5).normal(size=(40, 2))*1e-21
        self.kw = dict(analysis_band_hz=(1., 3.), calibration_id="synthetic-cal",
                       source_id="fixture",
                       source_sha256=(hashlib.sha256(self.x.tobytes()).hexdigest(),))
        welch = welch_matrix(self.x, SampleAxis(8., 40), ("X", "Y"), "fractional_frequency",
                             segment_samples=16, overlap_samples=8)
        self.artifact = SpectralArtifact(SpectralRecord.from_welch(
            welch, observable=Observable.FRACTIONAL_FREQUENCY, **self.kw), CONTEXT)
        self.data = self.artifact.to_bytes()

    def model(self, values, context=None):
        s = SpectralMatrix(FrequencyAxis((1., 2.5)), ("X", "Y"), "strain", values)
        p = SpectralProvenance(SpectrumKind.MODEL, Observable.STRAIN, (1., 2.5), "cal", "model",
                               ("0"*64,))
        return SpectralArtifact(SpectralRecord(s, p), context or replace(CONTEXT, epoch=None))

    def assert_same(self, a, b):
        self.assertEqual(a.context, b.context)
        self.assertEqual(a.record.provenance, b.record.provenance)
        x, y = a.record.spectrum, b.record.spectrum
        self.assertEqual((x.frequencies, x.channels, x.amplitude_unit, x.schema_version, x.sidedness),
                         (y.frequencies, y.channels, y.amplitude_unit, y.schema_version, y.sidedness))
        self.assertEqual(x.values.tobytes(), y.values.tobytes())

    def test_exact_bytes(self):
        values = np.array([[[2e-45, 1e-46+3e-46j], [1e-46-3e-46j, 1e-45]],
                           [[5e-324, 0], [0, 1.]]])
        header = (
            b'{"context":{"calibration_version":"1.2","channel_basis_id":"TDI2-XYZ",'
            b'"epoch":null,"frame_id":"SSB-ICRS","response_id":"synthetic-response",'
            b'"response_version":"3"},"payload_sha256":"%s","provenance":{'
            b'"analysis_band_hz":[1.0,2.5],"calibration_id":"cal",'
            b'"kind":"theoretical_covariance","observable":"strain","sampling":null,'
            b'"schema_version":1,"source_id":"model","source_sha256":["' + b"0"*64 +
            b'"]},"schema_version":1,"spectrum":{"amplitude_unit":"strain",'
            b'"channels":["X","Y"],"dtype":"complex128-le","frequency_count":2,'
            b'"order":"frequency,row,column","schema_version":1,"sidedness":"one-sided"}}')
        payload = struct.pack("<2d", 1., 2.5)+b"".join(
            struct.pack("<2d", complex(v).real, complex(v).imag) for v in values.ravel())
        expected = seal(header.replace(b"%s", hashlib.sha256(payload).hexdigest().encode()), payload)
        self.assertEqual(self.model(values).to_bytes(), expected)
        self.assert_same(SpectralArtifact.from_bytes(expected), self.model(values))

    def test_round_trips(self):
        single = SpectralArtifact(SpectralRecord.from_periodogram(periodogram(
            self.x, SampleAxis(8., 40), ("X", "Y"), Observable.STRAIN), **self.kw), CONTEXT)
        for artifact in (self.artifact, single, self.model(np.tile(np.eye(2), (2, 1, 1)), CONTEXT)):
            data = artifact.to_bytes()
            restored = SpectralArtifact.from_bytes(data)
            self.assert_same(restored, artifact)
            self.assertEqual(restored.to_bytes(), data)
            self.assertFalse(restored.record.spectrum.values.flags.writeable)

    def test_every_corrupted_byte_is_detected(self):
        for i in range(len(self.data)):
            changed = bytearray(self.data)
            changed[i] ^= 1
            with self.assertRaises(ValueError):
                SpectralArtifact.from_bytes(changed)
        for data in (b"", self.data[:-1], self.data[:60], self.data+b"\0"):
            with self.assertRaises(ValueError):
                SpectralArtifact.from_bytes(data)

    def test_payload_checksum_is_independent(self):
        header, payload = unpack(self.data)
        payload = payload[:-16]+struct.pack("<2d", 1e-42, 0)
        with self.assertRaisesRegex(ValueError, "payload checksum"):
            SpectralArtifact.from_bytes(seal(json.dumps(header).encode(), payload))

    def test_no_implicit_migration(self):
        self.assert_same(SpectralArtifact.from_bytes(edited(self.data, lambda h: None)), self.artifact)
        for version in (0, 2, "1", 1., True, None):
            with self.subTest(version), self.assertRaisesRegex(ValueError, "no implicit migration"):
                SpectralArtifact.from_bytes(edited(
                    self.data, lambda h: h.update(schema_version=version)))
        # A metadata-only CORE-02.2a envelope has no context to infer.
        legacy = self.artifact.record.provenance.to_json().encode()
        with self.assertRaises(ValueError):
            SpectralArtifact.from_bytes(legacy)
        with self.assertRaisesRegex(ValueError, "artifact field"):
            SpectralArtifact.from_bytes(seal(legacy, b""))
        for section in ("provenance", "spectrum"):
            with self.assertRaises(ValueError):
                SpectralArtifact.from_bytes(edited(
                    self.data, lambda h: h[section].update(schema_version=2)))

    def test_invalid_headers(self):
        def drop(section, key):
            def change(h):
                del h[section][key]
            return change

        for change in (
                lambda h: h.update(extra=1), lambda h: h.pop("context") and None,
                lambda h: h.update(context=None), lambda h: h["context"].update(extra="x"),
                lambda h: h["context"].update(epoch=None), lambda h: h["context"].update(epoch=3),
                lambda h: h["context"]["epoch"].update(time_scale="UTC"),
                drop("context", "frame_id"), drop("context", "response_version"),
                drop("context", "calibration_version"), drop("provenance", "calibration_id"),
                drop("spectrum", "sidedness"),
                lambda h: h["spectrum"].update(frequency_count=8),
                lambda h: h["spectrum"].update(frequency_count=2**80),
                lambda h: h["spectrum"].update(channels=["X"]),
                lambda h: h["spectrum"].update(channels="XY"),
                lambda h: h["spectrum"].update(dtype="complex64"),
                lambda h: h["spectrum"].update(amplitude_unit="strain"),
                lambda h: struct.pack("<d", float("nan"))+unpack(self.data)[1][8:]):
            with self.assertRaises(ValueError):
                SpectralArtifact.from_bytes(edited(self.data, change))
        header, payload = unpack(self.data)
        text = json.dumps(header)
        for raw in (b"not json", b"[]", b"\xff", (text[:-1]+',"schema_version":1}').encode(),
                    text.replace("[1.0, 3.0]", "[NaN, 3.0]").encode()):
            with self.assertRaises(ValueError):
                SpectralArtifact.from_bytes(seal(raw, payload))
        oversized = b"GWCSPEC\n"+struct.pack("<Q", 2**63)
        with self.assertRaises(ValueError):
            SpectralArtifact.from_bytes(oversized+hashlib.sha256(oversized).digest())

    def test_context_validation_and_segment_epochs(self):
        with self.assertRaises(ValueError):
            SpectralArtifact(self.artifact.record, replace(CONTEXT, epoch=None))
        for field in ("frame_id", "channel_basis_id", "response_id", "response_version",
                      "calibration_version"):
            for value in ("", " x", None, 3):
                with self.assertRaises(ValueError):
                    replace(CONTEXT, **{field: value})
        for change in ({"time_scale": "UTC"}, {"origin": ""}, {"seconds": 1.}, {"seconds": True},
                       {"seconds": 2**53}, {"nanoseconds": -1}, {"nanoseconds": 10**9}):
            with self.assertRaises(ValueError):
                replace(CONTEXT.epoch, **change)
        # Step 8 samples at 8 Hz, starting at 100.25 s.
        self.assertEqual([self.artifact.segment_start(i) for i in range(4)],
                         [Fraction(401, 4)+i for i in range(4)])
        for index in (-1, 4, True):
            with self.assertRaises(ValueError):
                self.artifact.segment_start(index)
        with self.assertRaises(ValueError):
            self.model(np.tile(np.eye(2), (2, 1, 1))).segment_start(0)

    def test_consumer_contract(self):
        self.assertIs(self.artifact.require(**CONSUMER), self.artifact.record)
        for name in CONSUMER:
            other = ("Y", "X") if name == "channels" else "other"
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                self.artifact.require(**{**CONSUMER, name: other})
            with self.assertRaises(TypeError):
                self.artifact.require(**{k: v for k, v in CONSUMER.items() if k != name})

    def test_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"spectrum.gwspec"
            digest = write_artifact(path, self.artifact)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            size = len(self.data)
            self.assert_same(read_artifact(path, max_bytes=size, expected_sha256=digest),
                             self.artifact)
            with self.assertRaises(MemoryError):
                read_artifact(path, max_bytes=size-1)
            for kw in ({"max_bytes": 0}, {"max_bytes": size, "expected_sha256": "0"*64}):
                with self.assertRaises(ValueError):
                    read_artifact(path, **kw)
            with self.assertRaises(FileExistsError):
                write_artifact(path, self.artifact)
            self.assertEqual(path.read_bytes(), self.data)
            self.assertEqual([p.name for p in Path(directory).iterdir()], [path.name])


if __name__ == "__main__":
    unittest.main()
