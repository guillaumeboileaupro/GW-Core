# SPDX-License-Identifier: GPL-3.0-only
"""Versioned one-sided complex spectral density contract (NumPy backend)."""

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .contracts import FrequencyAxis, SampleAxis


def _labels(channels: tuple[str, ...]) -> tuple[str, ...]:
    labels = tuple(channels)
    if not labels or any(not isinstance(s, str) or not s.strip() for s in labels):
        raise ValueError("channel labels must be nonempty strings")
    if len(set(labels)) != len(labels):
        raise ValueError("channel labels must be unique")
    return labels


@dataclass(frozen=True, eq=False)
class SpectralMatrix:
    """S[f,i,j] = E[X_i X_j*] per Hz, for real underlying sampled signals.

    All channels share a declared amplitude unit and calibration convention.
    No conversion between observables is implied. Values use complex128.
    Roundoff-scale violations of Hermiticity or PSD (1e-12 relative to each
    bin's largest entry) are tolerated, not silently clipped.
    """

    frequencies: FrequencyAxis
    channels: tuple[str, ...]
    amplitude_unit: str
    values: np.ndarray
    schema_version: int = 1
    sidedness: str = "one-sided"
    tolerance: ClassVar[float] = 1e-12

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported spectral schema version")
        if self.sidedness != "one-sided":
            raise ValueError("only one-sided spectral densities are supported")
        if not isinstance(self.frequencies, FrequencyAxis):
            raise ValueError("expected FrequencyAxis")
        axis = FrequencyAxis(tuple(self.frequencies.frequencies_hz))
        labels = _labels(self.channels)
        if not isinstance(self.amplitude_unit, str) or not self.amplitude_unit.strip():
            raise ValueError("amplitude unit must be explicitly declared")
        data = np.array(self.values, dtype=np.complex128, copy=True)
        n = len(labels)
        if data.shape != (len(axis.frequencies_hz), n, n):
            raise ValueError("expected shape (frequency, channel, channel)")
        if not np.isfinite(data).all():
            raise ValueError("spectral entries must be finite")
        # Scale before checking tiny physical spectra or very large values.
        scale = np.maximum(np.max(np.abs(data.real), axis=(1, 2)),
                           np.max(np.abs(data.imag), axis=(1, 2)))
        scale[scale == 0] = 1.0
        # Divide real and imaginary parts separately to avoid reciprocal overflow
        # for subnormal scales in complex division.
        scaled = data.real/scale[:, None, None] + 1j*(data.imag/scale[:, None, None])
        adjoint = scaled.conj().swapaxes(1, 2)
        if np.max(np.abs(scaled-adjoint)) > self.tolerance:
            raise ValueError("spectral matrix must be Hermitian")
        if np.any(np.linalg.eigvalsh((scaled+adjoint)/2) < -self.tolerance):
            raise ValueError("spectral matrix must be positive semidefinite")
        data.setflags(write=False)
        object.__setattr__(self, "frequencies", axis)
        object.__setattr__(self, "channels", labels)
        object.__setattr__(self, "values", data)

    def project(self, transform: np.ndarray,
                output_channels: tuple[str, ...]) -> "SpectralMatrix":
        """Apply dimensionless W C W^H; rows denote output channels."""
        labels = _labels(output_channels)
        w = np.asarray(transform, dtype=np.complex128)
        if w.shape != (len(labels), len(self.channels)) or not np.isfinite(w).all():
            raise ValueError("invalid channel transformation")
        with np.errstate(over="ignore", invalid="ignore"):
            values = w @ self.values @ w.conj().T
        return SpectralMatrix(self.frequencies, labels, self.amplitude_unit, values)


@dataclass(frozen=True)
class WelchEstimate:
    """Spectrum and segment metadata, not an effective degrees-of-freedom claim."""

    spectrum: SpectralMatrix
    sample_axis: SampleAxis
    segment_samples: int
    overlap_samples: int
    segment_count: int
    discarded_tail_samples: int
    window: str
    detrend_mean: bool


@dataclass(frozen=True)
class _WelchPlan:
    data: np.ndarray
    sample_axis: SampleAxis
    channels: tuple[str, ...]
    amplitude_unit: str
    segment_samples: int
    overlap_samples: int
    window: str
    detrend_mean: bool
    normalized_window: np.ndarray

    @property
    def step(self) -> int:
        return self.segment_samples-self.overlap_samples

    @property
    def count(self) -> int:
        return 1+(len(self.data)-self.segment_samples)//self.step

    def coefficients(self):
        for start in range(0, (self.count-1)*self.step+1, self.step):
            segment = self.data[start:start+self.segment_samples]
            if self.detrend_mean:
                segment = segment-segment.mean(axis=0)
            yield np.fft.rfft(segment*self.normalized_window[:, None], axis=0)

    def estimate(self, result: np.ndarray) -> WelchEstimate:
        n = self.segment_samples
        result[1:-1 if n % 2 == 0 else None] *= 2
        frequencies = FrequencyAxis(tuple(np.fft.rfftfreq(
            n, d=1/self.sample_axis.sample_rate_hz)))
        spectrum = SpectralMatrix(frequencies, self.channels, self.amplitude_unit, result)
        return WelchEstimate(spectrum, self.sample_axis, n, self.overlap_samples, self.count,
                             len(self.data)-((self.count-1)*self.step+n),
                             self.window, self.detrend_mean)


def _prepare_welch(samples: np.ndarray, sample_axis: SampleAxis,
                   channels: tuple[str, ...], amplitude_unit: str, *,
                   segment_samples: int, overlap_samples: int,
                   window: str, detrend_mean: bool) -> _WelchPlan:
    labels = _labels(channels)
    if not isinstance(sample_axis, SampleAxis):
        raise ValueError("expected SampleAxis")
    if (type(segment_samples) is not int or type(overlap_samples) is not int
            or not 2 <= segment_samples <= sample_axis.sample_count
            or not 0 <= overlap_samples < segment_samples):
        raise ValueError("invalid segment length or overlap")
    if type(detrend_mean) is not bool:
        raise ValueError("detrend_mean must be boolean")
    raw = np.asarray(samples)
    if np.iscomplexobj(raw):
        raise ValueError("one-sided estimator requires real samples")
    data = np.asarray(raw, dtype=np.float64)
    if data.shape != (sample_axis.sample_count, len(labels)) or not np.isfinite(data).all():
        raise ValueError("expected finite samples with shape (sample, channel)")
    n = segment_samples
    if window == "hann":
        weights = 0.5-0.5*np.cos(2*np.pi*np.arange(n)/n)
    elif window == "boxcar":
        weights = np.ones(n)
    else:
        raise ValueError("unsupported window")
    fs = sample_axis.sample_rate_hz
    standardizer = np.sqrt(fs)*np.linalg.norm(weights)
    if not np.isfinite(standardizer) or standardizer == 0:
        raise ValueError("window normalization outside floating-point range")
    return _WelchPlan(data, sample_axis, labels, amplitude_unit, n, overlap_samples,
                      window, detrend_mean, weights/standardizer)


def welch_matrix(samples: np.ndarray, sample_axis: SampleAxis,
                 channels: tuple[str, ...], amplitude_unit: str, *,
                 segment_samples: int, overlap_samples: int = 0,
                 window: str = "hann", detrend_mean: bool = False) -> WelchEstimate:
    """Mean of one-sided windowed periodograms, shape (samples, channels).

    Hann is periodic (DFT-even). Normalize by fs*sum(w**2); double bins
    with negative-frequency partners only. Incomplete final segments are
    discarded. Overlapping segments are not necessarily independent.
    """
    plan = _prepare_welch(samples, sample_axis, channels, amplitude_unit,
                          segment_samples=segment_samples, overlap_samples=overlap_samples,
                          window=window, detrend_mean=detrend_mean)
    count = plan.count
    n = plan.segment_samples
    result = np.zeros((n//2+1, len(plan.channels), len(plan.channels)), dtype=np.complex128)
    for fft in plan.coefficients():
        result += (fft[:, :, None]*fft[:, None, :].conj())/count
    return plan.estimate(result)
