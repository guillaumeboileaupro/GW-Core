# SPDX-License-Identifier: GPL-3.0-only
"""Versioned metadata for modeled and observed spectral matrices.

A model, a single periodogram and an average are deliberately distinct.
Window count is not an assertion of independence or effective DOF.
"""
from dataclasses import asdict, dataclass
from enum import Enum
import json
from math import isfinite
import re

import numpy as np

from .contracts import SampleAxis
from .periodogram import Observable, Periodogram
from .spectral_matrix import SpectralMatrix, WelchEstimate


class SpectrumKind(str, Enum):
    MODEL = "theoretical_covariance"
    PERIODOGRAM = "single_periodogram"
    WELCH = "averaged_empirical_csd"


@dataclass(frozen=True)
class EmpiricalSampling:
    sample_axis: SampleAxis
    segment_samples: int
    overlap_samples: int
    segment_count: int
    discarded_tail_samples: int
    window: str
    detrend_mean: bool

    def __post_init__(self):
        if (not isinstance(self.sample_axis, SampleAxis)
                or isinstance(self.sample_axis.sample_rate_hz, bool)
                or any(type(x) is not int for x in (self.segment_samples, self.overlap_samples,
                                                     self.segment_count, self.discarded_tail_samples))
                or not 2 <= self.segment_samples <= self.sample_axis.sample_count
                or not 0 <= self.overlap_samples < self.segment_samples
                or self.window not in ("hann", "boxcar")
                or type(self.detrend_mean) is not bool):
            raise ValueError("invalid empirical sampling metadata")
        step = self.segment_samples-self.overlap_samples
        count = 1+(self.sample_axis.sample_count-self.segment_samples)//step
        tail = self.sample_axis.sample_count-((count-1)*step+self.segment_samples)
        if self.segment_count != count or self.discarded_tail_samples != tail:
            raise ValueError("inconsistent segment count or discarded tail")


@dataclass(frozen=True)
class SpectralProvenance:
    kind: SpectrumKind
    observable: Observable
    analysis_band_hz: tuple[float, float]
    calibration_id: str
    source_id: str
    source_sha256: tuple[str, ...]
    sampling: EmpiricalSampling | None = None
    schema_version: int = 1

    def __post_init__(self):
        if (type(self.schema_version) is not int or self.schema_version != 1
                or not isinstance(self.kind, SpectrumKind)
                or not isinstance(self.observable, Observable)
                or not all(isinstance(s, str) and s.strip()
                           for s in (self.calibration_id, self.source_id))
                or not isinstance(self.source_sha256, (tuple, list))
                or not self.source_sha256
                or any(not isinstance(s, str) or re.fullmatch("[0-9a-f]{64}", s) is None
                       for s in self.source_sha256)
                or len(set(self.source_sha256)) != len(self.source_sha256)):
            raise ValueError("invalid source, calibration or schema metadata")
        band = self.analysis_band_hz
        if (not isinstance(band, (tuple, list)) or len(band) != 2
                or any(type(x) not in (int, float) or not isfinite(x) for x in band)
                or not 0 <= band[0] <= band[1]):
            raise ValueError("invalid analysis band")
        if self.kind is SpectrumKind.MODEL:
            if self.sampling is not None:
                raise ValueError("a theoretical covariance has no empirical estimator")
        elif not isinstance(self.sampling, EmpiricalSampling):
            raise ValueError("empirical estimator metadata required")
        elif self.kind is SpectrumKind.PERIODOGRAM and (
                self.sampling.segment_count != 1 or self.sampling.overlap_samples
                or self.sampling.discarded_tail_samples):
            raise ValueError("a single periodogram covers exactly one complete record")
        elif self.kind is SpectrumKind.WELCH and self.sampling.segment_count < 2:
            raise ValueError("an averaged spectrum requires multiple segments")
        object.__setattr__(self, "analysis_band_hz", tuple(float(x) for x in band))
        object.__setattr__(self, "source_sha256", tuple(self.source_sha256))

    def to_json(self) -> str:
        """Canonical metadata only, not a serialization of spectral values."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, serialized: str) -> "SpectralProvenance":
        """Reject unknown fields and schema versions; no implicit migrations."""
        def reject_duplicates(pairs):
            obj = {}
            for key, value in pairs:
                if key in obj:
                    raise ValueError("duplicate metadata key")
                obj[key] = value
            return obj

        try:
            d = json.loads(serialized, object_pairs_hook=reject_duplicates)
            if set(d) != {"kind", "observable", "analysis_band_hz", "calibration_id",
                          "source_id", "source_sha256", "sampling", "schema_version"}:
                raise ValueError("missing or unknown provenance field")
            d["kind"] = SpectrumKind(d["kind"])
            d["observable"] = Observable(d["observable"])
            if d["sampling"] is not None:
                sampling = d["sampling"]
                sampling["sample_axis"] = SampleAxis(**sampling["sample_axis"])
                d["sampling"] = EmpiricalSampling(**sampling)
            return cls(**d)
        except (TypeError, KeyError, AttributeError, OverflowError) as exc:
            raise ValueError("invalid spectral provenance JSON") from exc


@dataclass(frozen=True)
class SpectralRecord:
    """Bind metadata to an existing v1 spectral contract without changing it.

    This checks metadata compatibility, not instrument physics.
    The analysis band selects bins; finite-window leakage may extend outside it.
    """
    spectrum: SpectralMatrix
    provenance: SpectralProvenance

    def __post_init__(self):
        s, p = self.spectrum, self.provenance
        if not isinstance(s, SpectralMatrix) or not isinstance(p, SpectralProvenance):
            raise ValueError("spectral matrix and explicit provenance required")
        if s.amplitude_unit != p.observable.value:
            raise ValueError("physical observable mismatch; no implicit calibration")
        f = np.asarray(s.frequencies.frequencies_hz)
        lo, hi = p.analysis_band_hz
        if lo < f[0] or hi > f[-1] or not np.any((f>=lo)&(f<=hi)):
            raise ValueError("analysis band outside represented frequency grid")
        if p.sampling is not None:
            fs = p.sampling.sample_axis.sample_rate_hz
            expected = np.fft.rfftfreq(p.sampling.segment_samples, 1/fs)
            if not np.array_equal(f, expected):
                raise ValueError("empirical frequency axis differs from declared FFT grid")

    @classmethod
    def from_periodogram(cls, estimate: Periodogram, *, analysis_band_hz, calibration_id,
                         source_id, source_sha256):
        if not isinstance(estimate, Periodogram):
            raise ValueError("expected single-periodogram estimate")
        a = estimate.sample_axis
        meta = EmpiricalSampling(a, a.sample_count, 0, 1, 0,
                                  estimate.window, estimate.detrend_mean)
        return cls(estimate.spectrum, SpectralProvenance(
            SpectrumKind.PERIODOGRAM, estimate.observable, analysis_band_hz,
            calibration_id, source_id, source_sha256, meta))

    @classmethod
    def from_welch(cls, estimate: WelchEstimate, *, observable, analysis_band_hz,
                   calibration_id, source_id, source_sha256):
        if not isinstance(estimate, WelchEstimate):
            raise ValueError("expected Welch estimate")
        meta = EmpiricalSampling(estimate.sample_axis, estimate.segment_samples,
            estimate.overlap_samples, estimate.segment_count, estimate.discarded_tail_samples,
            estimate.window, estimate.detrend_mean)
        return cls(estimate.spectrum, SpectralProvenance(
            SpectrumKind.WELCH, observable, analysis_band_hz, calibration_id,
            source_id, source_sha256, meta))
