# SPDX-License-Identifier: GPL-3.0-only
"""Shared three-channel independent proper-complex observation adapter.

Native evaluation is explicit; there is no silent reference fallback.
Metadata establishes admissibility, not Gaussianity or stationarity.
"""
from dataclasses import dataclass
from math import fsum

import numpy as np

from .periodogram import Observable
from .spectral_provenance import SpectralRecord, SpectrumKind


def _count(value):
    if type(value) is not int or not 1 <= value <= 2**64-1:
        raise ValueError("positive integer independent count required")
    return value


def _matrix(value):
    if not isinstance(value, np.ndarray) or value.ndim != 3 or value.shape[1:] != (3, 3) or not len(value):
        raise ValueError("expected nonempty NumPy (frequency,3,3) array")
    return value


def _packed(value):
    return value.astype("<c16", order="C", copy=False).tobytes(order="C")


def complex_nll(observed, model, *, independent_count):
    """Sum coefficient NLLs across independent bins in common PSD units.

    Low-level interface for controlled already-qualified Fourier data.
    For measured spectra use IndependentComplexObservation instead.
    Singular sample covariance is valid; model covariance must be PD.
    """
    from gw_rust_native import complex_averaged_nll

    observed, model = _matrix(observed), _matrix(model)
    if observed.shape != model.shape:
        raise ValueError("frequency shapes differ")
    count = _count(independent_count)
    return fsum(complex_averaged_nll(_packed(s), _packed(c), count)
                for s, c in zip(observed, model))


def affine_grid_nll(observed, base, component_a, component_b, amplitudes_a,
                    amplitudes_b, *, independent_count, workers, max_working_bytes):
    """Native NLL grid with explicit bounds, in (amplitude_a, amplitude_b) order.

    Budget covers packed inputs, decoded native matrices and both output
    buffers. Caller arrays/axes, amplitude conversions and thread stacks are
    excluded. Model = base + a*component_a + b*component_b; no silent jitter.
    """
    from gw_rust_native import complex_affine_grid_nll

    inputs = tuple(_matrix(x) for x in (observed, base, component_a, component_b))
    if any(x.shape != inputs[0].shape for x in inputs):
        raise ValueError("frequency shapes differ")
    axes = tuple(np.asarray(x, dtype=np.float64) for x in (amplitudes_a, amplitudes_b))
    if any(x.ndim != 1 or not len(x) or not np.isfinite(x).all() for x in axes):
        raise ValueError("finite nonempty amplitude axes required")
    count = _count(independent_count)
    if type(workers) is not int or not 1 <= workers <= 256:
        raise ValueError("workers outside [1,256]")
    if type(max_working_bytes) is not int or max_working_bytes < 0:
        raise ValueError("nonnegative byte budget required")
    packed_bytes = sum(x.size*16 for x in inputs)
    output_bytes = len(axes[0])*len(axes[1])*8
    # A dtype/stride conversion can transiently allocate one additional
    # matrix-sized array alongside its bytes.
    packing_scratch = inputs[0].size*16
    required = max(packed_bytes+packing_scratch, 2*packed_bytes+2*output_bytes)
    if required > max_working_bytes:
        raise MemoryError("complex covariance grid exceeds numerical byte budget")
    raw = complex_affine_grid_nll(*(_packed(x) for x in inputs),
                                  *[a.tolist() for a in axes], count, workers,
                                  max_working_bytes-packed_bytes)
    return np.frombuffer(raw, dtype="<f8").reshape(len(axes[0]), len(axes[1]))


@dataclass(frozen=True)
class IndependentComplexObservation:
    """Conservative admission gate for a stationary, independent Fourier fixture.

    Caller must supply the independently qualified calibration ID and evidence
    identifier for Gaussian proper-complex, independent stationary interior
    coefficients sharing the same covariance. These are external assertions,
    not inferred from nonoverlap or a source hash.
    """
    record: SpectralRecord
    expected_observable: Observable
    expected_calibration_id: str
    independence_evidence_id: str

    def __post_init__(self):
        if not isinstance(self.record, SpectralRecord):
            raise ValueError("spectral record required")
        p, s = self.record.provenance, self.record.spectrum
        if (p.kind is SpectrumKind.MODEL or len(s.channels) != 3
                or not isinstance(self.expected_observable, Observable)
                or p.observable is not self.expected_observable
                or not isinstance(self.expected_calibration_id, str)
                or not self.expected_calibration_id.strip()
                or p.calibration_id != self.expected_calibration_id
                or not isinstance(self.independence_evidence_id, str)
                or not self.independence_evidence_id.strip()):
            raise ValueError("incompatible observation or missing external qualification")
        m = p.sampling
        if m.overlap_samples or m.window != "boxcar" or m.detrend_mean:
            raise ValueError("only unwindowed, nonoverlapping, undetrended records admitted")
        idx = self.indices
        if idx[0] == 0 or (m.segment_samples % 2 == 0
                           and idx[-1] == m.segment_samples//2):
            raise ValueError("DC and even-length Nyquist are not proper-complex bins")

    @property
    def indices(self):
        f = np.asarray(self.record.spectrum.frequencies.frequencies_hz)
        lo, hi = self.record.provenance.analysis_band_hz
        return np.flatnonzero((lo <= f) & (f <= hi))

    @property
    def independent_count(self):
        return self.record.provenance.sampling.segment_count

    def model_values(self, model):
        """Require model provenance, exact axes, ordered labels, band and calibration."""
        if not isinstance(model, SpectralRecord):
            raise ValueError("provenance-bearing model required")
        p, s = model.provenance, model.spectrum
        obs, op = self.record.spectrum, self.record.provenance
        if (p.kind is not SpectrumKind.MODEL or p.observable is not op.observable
                or p.calibration_id != op.calibration_id
                or p.analysis_band_hz != op.analysis_band_hz
                or s.frequencies != obs.frequencies or s.channels != obs.channels):
            raise ValueError("incompatible theoretical spectral record")
        return s.values[self.indices]

    def nll(self, model):
        return complex_nll(self.record.spectrum.values[self.indices],
                           self.model_values(model), independent_count=self.independent_count)

    def affine_grid(self, base, component_a, component_b, amplitudes_a, amplitudes_b,
                    *, workers, max_working_bytes):
        return affine_grid_nll(self.record.spectrum.values[self.indices],
                               *(self.model_values(m) for m in (base, component_a, component_b)),
                               amplitudes_a, amplitudes_b, independent_count=self.independent_count,
                               workers=workers, max_working_bytes=max_working_bytes)
