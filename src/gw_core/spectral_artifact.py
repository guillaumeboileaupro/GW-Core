# SPDX-License-Identifier: GPL-3.0-only
"""Self-contained serialization of spectral values and their provenance.

The byte layout is specified in docs/SPECTRAL_ARTIFACT.md. Checksums detect
corruption; they neither authenticate the writer nor qualify the physics.
"""
from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import struct
import tempfile

import numpy as np

from .contracts import FrequencyAxis
from .spectral_matrix import SpectralMatrix
from .spectral_provenance import SpectralProvenance, SpectralRecord, SpectrumKind

MAGIC = b"GWCSPEC\n"
SCHEMA_VERSION = 1
# UTC is excluded: elapsed seconds are ambiguous across leap seconds.
TIME_SCALES = ("TCB", "TDB", "TT", "TAI", "GPS")
_PREFIX = struct.Struct("<8sQ")
_DIGEST_BYTES = 32
_HEADER_FIELDS = {"schema_version", "context", "provenance", "spectrum", "payload_sha256"}
_SPECTRUM_FIELDS = {"schema_version", "sidedness", "channels", "amplitude_unit",
                    "frequency_count", "dtype", "order"}


@dataclass(frozen=True)
class Epoch:
    """Time since a named origin, in SI seconds of the declared time scale."""
    time_scale: str
    origin: str
    seconds: int
    nanoseconds: int = 0

    def __post_init__(self):
        if self.time_scale not in TIME_SCALES:
            raise ValueError("unsupported time scale")
        _label(self.origin, "epoch origin")
        if (type(self.seconds) is not int or abs(self.seconds) >= 2**53
                or type(self.nanoseconds) is not int or not 0 <= self.nanoseconds < 10**9):
            raise ValueError("integer epoch seconds and nanoseconds in [0, 1e9) required")


def _label(value, name):
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding space")


@dataclass(frozen=True)
class SpectralContext:
    """Identity of the observation or model that the v1 envelope lacks.

    epoch is the time of the first sample. It is mandatory for empirical
    spectra; None on a model states that no evaluation time is declared.
    Calibration version qualifies the calibration_id of the provenance.
    """
    epoch: Epoch | None
    frame_id: str
    channel_basis_id: str
    response_id: str
    response_version: str
    calibration_version: str

    def __post_init__(self):
        if self.epoch is not None and not isinstance(self.epoch, Epoch):
            raise ValueError("expected Epoch or None")
        for name in ("frame_id", "channel_basis_id", "response_id", "response_version",
                     "calibration_version"):
            _label(getattr(self, name), name)


def _reject_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate artifact header key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite number in artifact header: {value}")


def _fields(value, expected, name):
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"missing or unknown {name} field")
    return value


@dataclass(frozen=True, eq=False)
class SpectralArtifact:
    record: SpectralRecord
    context: SpectralContext

    def __post_init__(self):
        if not isinstance(self.record, SpectralRecord) or not isinstance(self.context, SpectralContext):
            raise ValueError("spectral record and explicit context required")
        if self.record.provenance.kind is not SpectrumKind.MODEL and self.context.epoch is None:
            raise ValueError("an empirical spectrum requires the epoch of its first sample")

    def segment_start(self, index: int) -> Fraction:
        """Exact seconds from the epoch origin to the first sample of a segment."""
        sampling = self.record.provenance.sampling
        if sampling is None:
            raise ValueError("a theoretical covariance has no segments")
        if type(index) is not int or not 0 <= index < sampling.segment_count:
            raise ValueError("segment index out of range")
        step = sampling.segment_samples-sampling.overlap_samples
        epoch = self.context.epoch
        return (epoch.seconds+Fraction(epoch.nanoseconds, 10**9)
                + Fraction(index*step)/Fraction(sampling.sample_axis.sample_rate_hz))

    def require(self, *, channels, frame_id, channel_basis_id, response_id, response_version,
                calibration_id, calibration_version) -> SpectralRecord:
        """Return the record only if every identity expected by a consumer matches."""
        expected = dict(channels=tuple(channels), frame_id=frame_id,
                        channel_basis_id=channel_basis_id, response_id=response_id,
                        response_version=response_version, calibration_id=calibration_id,
                        calibration_version=calibration_version)
        actual = dict(asdict(self.context), channels=self.record.spectrum.channels,
                      calibration_id=self.record.provenance.calibration_id)
        mismatched = [name for name, value in expected.items() if actual[name] != value]
        if mismatched:
            raise ValueError("incompatible spectral artifact: "+", ".join(mismatched))
        return self.record

    def to_bytes(self) -> bytes:
        """Deterministic schema-1 bytes, ending with a SHA-256 of all others."""
        s = self.record.spectrum
        payload = (np.asarray(s.frequencies.frequencies_hz, dtype="<f8").tobytes()
                   + s.values.astype("<c16", copy=False).tobytes(order="C"))
        header = json.dumps({
            "schema_version": SCHEMA_VERSION,
            "context": asdict(self.context),
            "provenance": json.loads(self.record.provenance.to_json()),
            "spectrum": {"schema_version": s.schema_version, "sidedness": s.sidedness,
                         "channels": s.channels, "amplitude_unit": s.amplitude_unit,
                         "frequency_count": len(s.frequencies.frequencies_hz),
                         "dtype": "complex128-le", "order": "frequency,row,column"},
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
        body = _PREFIX.pack(MAGIC, len(header))+header+payload
        return body+hashlib.sha256(body).digest()

    @classmethod
    def from_bytes(cls, data: bytes) -> "SpectralArtifact":
        """Validate checksums, schema and contracts; never migrate or infer."""
        data = bytes(data)
        if len(data) < _PREFIX.size+_DIGEST_BYTES or data[:len(MAGIC)] != MAGIC:
            raise ValueError("not a GW-Core spectral artifact")
        body = data[:-_DIGEST_BYTES]
        if hashlib.sha256(body).digest() != data[-_DIGEST_BYTES:]:
            raise ValueError("spectral artifact checksum mismatch")
        _, header_size = _PREFIX.unpack_from(body)
        if header_size > len(body)-_PREFIX.size:
            raise ValueError("truncated spectral artifact header")
        end = _PREFIX.size+header_size
        payload = body[end:]
        try:
            header = json.loads(body[_PREFIX.size:end].decode("ascii"),
                                object_pairs_hook=_reject_duplicates,
                                parse_constant=_reject_constant)
            # Check the version first: other versions may have other fields.
            version = header.get("schema_version") if isinstance(header, dict) else None
            if type(version) is not int or version != SCHEMA_VERSION:
                raise ValueError(f"unsupported spectral artifact schema {version!r}; "
                                 "no implicit migration")
            _fields(header, _HEADER_FIELDS, "artifact")
            if header["payload_sha256"] != hashlib.sha256(payload).hexdigest():
                raise ValueError("spectral payload checksum mismatch")
            context = dict(header["context"])
            if context.get("epoch") is not None:
                context["epoch"] = Epoch(**context["epoch"])
            context = SpectralContext(**context)
            provenance = SpectralProvenance.from_json(json.dumps(header["provenance"]))
            layout = _fields(header["spectrum"], _SPECTRUM_FIELDS, "spectrum")
            if (layout["dtype"] != "complex128-le" or layout["order"] != "frequency,row,column"
                    or not isinstance(layout["channels"], list)):
                raise ValueError("unsupported spectral payload layout")
            n, p = layout["frequency_count"], len(layout["channels"])
            if type(n) is not int or n < 1 or len(payload) != 8*n+16*n*p*p:
                raise ValueError("spectral payload size differs from its declared shape")
            spectrum = SpectralMatrix(
                FrequencyAxis(tuple(np.frombuffer(payload, "<f8", n).tolist())),
                tuple(layout["channels"]), layout["amplitude_unit"],
                np.frombuffer(payload, "<c16", offset=8*n).reshape(n, p, p),
                layout["schema_version"], layout["sidedness"])
        except (TypeError, KeyError, UnicodeDecodeError) as exc:
            raise ValueError("invalid spectral artifact header") from exc
        return cls(SpectralRecord(spectrum, provenance), context)


def write_artifact(path: Path, artifact: SpectralArtifact) -> str:
    """Publish a new file atomically and return its SHA-256; never overwrite."""
    path = Path(path)
    data = artifact.to_bytes()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            path.hardlink_to(temp)
        finally:
            temp.unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def read_artifact(path: Path, *, max_bytes: int,
                  expected_sha256: str | None = None) -> SpectralArtifact:
    """Read at most max_bytes; optionally require an externally recorded digest."""
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("positive byte budget required")
    with Path(path).open("rb") as stream:
        data = stream.read(max_bytes+1)
    if len(data) > max_bytes:
        raise MemoryError("spectral artifact exceeds byte budget")
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("spectral artifact differs from the expected SHA-256")
    return SpectralArtifact.from_bytes(data)
