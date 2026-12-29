# SPDX-License-Identifier: GPL-3.0-only
"""Finite stationary multichannel real Gaussian coefficient likelihood.

Positive lag R[h,i,j] = E[x_i(t) x_j(t+h)]. Real sample channel
order is explicit, and the negative lag is the positive-lag transpose.
No inference of lag covariance from a finite periodic spectrum.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from .periodogram import Observable
from .stationary_fourier import FourierGeometry, _budget, _identifier
from .spectral_matrix import _labels


@dataclass(frozen=True)
class MultichannelFourierContract:
    geometry: FourierGeometry
    channels: tuple[str, ...]
    observable: Observable
    calibration_ids: tuple[str, ...]
    gaussian_stationary_assumption_id: str

    def __post_init__(self):
        if not isinstance(self.geometry, FourierGeometry):
            raise ValueError("explicit Fourier geometry required")
        if not isinstance(self.observable, Observable):
            raise ValueError("explicit common physical observable required")
        if isinstance(self.channels, str) or isinstance(self.calibration_ids, str):
            raise ValueError("ordered channel and calibration tuples required")
        channels = _labels(self.channels)
        calibration_ids = tuple(self.calibration_ids)
        if len(calibration_ids) != len(channels):
            raise ValueError("one calibration ID per ordered channel required")
        for value in calibration_ids:
            _identifier(value, "channel calibration ID")
        _identifier(self.gaussian_stationary_assumption_id, "zero-mean stationary Gaussian assumption ID")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "calibration_ids", calibration_ids)

    @property
    def dimension(self):
        return self.geometry.dimension * len(self.channels)

    @property
    def rows_per_segment(self):
        return self.dimension // self.geometry.sampling.segment_count

    @property
    def row_labels(self):
        return tuple((s, channel, k, part)
                     for s in range(self.geometry.sampling.segment_count)
                     for channel in self.channels
                     for k in self.geometry.bins
                     for part in (("real",) if k == 0 or
                                  (self.geometry.sampling.segment_samples % 2 == 0 and
                                   k == self.geometry.sampling.segment_samples // 2)
                                  else ("real", "imag")))


def _pack(value, shape, budget):
    if (not isinstance(value, np.ndarray) or value.shape != shape
            or value.dtype.kind not in "fiu"):
        raise ValueError("expected exact real numeric array with declared axes")
    size = 8 * value.size
    if 2 * size > budget:
        raise MemoryError("input conversion exceeds numerical byte budget")
    raw = value.astype("<f8", order="C", copy=False).tobytes()
    return raw, budget - size


@dataclass(frozen=True, eq=False)
class MultichannelFourierObservation:
    contract: MultichannelFourierContract
    used_samples_sha256: str
    _coefficients: bytes

    @property
    def coefficients(self):
        return np.frombuffer(self._coefficients, dtype="<f8")

    def nll(self, model, *, max_working_bytes, max_terms):
        """Normalized real Gaussian density in the declared coordinate units."""
        if (not isinstance(model, (MultichannelFourierModel, StructuredMultichannelFourierModel))
                or model.contract != self.contract):
            raise ValueError("incompatible geometry, ordered channels, calibrations or assumptions")
        budget = _budget(max_working_bytes, "max_working_bytes")
        terms = _budget(max_terms, "max_terms")
        if isinstance(model, StructuredMultichannelFourierModel):
            from gw_rust_native import block_toeplitz_nll
            return block_toeplitz_nll(self._coefficients, model._segment_lags,
                        self.contract.geometry.sampling.segment_count,
                        self.contract.rows_per_segment, budget, terms)
        from gw_rust_native import real_gaussian_nll
        return real_gaussian_nll(self._coefficients, model._covariance, budget, terms)


@dataclass(frozen=True, eq=False)
class MultichannelFourierModel:
    contract: MultichannelFourierContract
    model_id: str
    cross_lags_sha256: str
    _covariance: bytes

    @property
    def covariance(self):
        n = self.contract.dimension
        return np.frombuffer(self._covariance, dtype="<f8").reshape(n, n)


@dataclass(frozen=True, eq=False)
class StructuredMultichannelFourierModel:
    """Stationary lag blocks; no implicit expansion to a dense matrix."""
    contract: MultichannelFourierContract
    model_id: str
    cross_lags_sha256: str
    _segment_lags: bytes

    @property
    def covariance_blocks(self):
        k = self.contract.geometry.sampling.segment_count
        q = self.contract.rows_per_segment
        return np.frombuffer(self._segment_lags, dtype="<f8").reshape(k, q, q)


def observe_multichannel_fourier(samples, contract, *, max_working_bytes, max_terms):
    """Project actual calibrated real (time, channel) samples, excluding declared tail."""
    if not isinstance(contract, MultichannelFourierContract):
        raise ValueError("explicit multichannel contract required")
    g = contract.geometry
    channels = len(contract.channels)
    if not isinstance(samples, np.ndarray) or samples.shape != (
            g.sampling.sample_axis.sample_count, channels):
        raise ValueError("sample record must match declared time and ordered channel axes")
    raw, budget = _pack(samples[:g.used_samples], (g.used_samples, channels),
                        _budget(max_working_bytes, "max_working_bytes"))
    coeff = g._plan().multichannel_coefficients(
        channels, raw, budget, _budget(max_terms, "max_terms"))
    return MultichannelFourierObservation(contract, hashlib.sha256(raw).hexdigest(), coeff)


def multichannel_fourier_model(cross_lags, contract, *, model_id, max_working_bytes, max_terms):
    """Complete finite positive-lag matrices, shape (used samples, channel, channel).

    A strict positive-definite finite sample covariance is required. Singular
    projected coordinate selections are admitted as covariance objects, but
    rejected by NLL. No automatic diagonal jitter, interpolation or fallback.
    """
    if not isinstance(contract, MultichannelFourierContract):
        raise ValueError("explicit multichannel contract required")
    g = contract.geometry
    channels = len(contract.channels)
    model_id = _identifier(model_id, "cross-lag model ID")
    raw, budget = _pack(cross_lags, (g.used_samples, channels, channels),
                        _budget(max_working_bytes, "max_working_bytes"))
    cov = g._plan().multichannel_covariance(
        channels, raw, budget, _budget(max_terms, "max_terms"))
    return MultichannelFourierModel(contract, model_id, hashlib.sha256(raw).hexdigest(), cov)


def structured_multichannel_fourier_model(cross_lags, contract, *, model_id,
                                          max_working_bytes, max_terms):
    """Project complete finite sample lags to oriented segment-lag blocks.

    Input and provenance are identical to the dense model factory. Evaluation
    uses the exact finite block innovations density, not a circulant
    approximation. Redundant projected coordinates are rejected by NLL.
    """
    if not isinstance(contract, MultichannelFourierContract):
        raise ValueError("explicit multichannel contract required")
    g = contract.geometry
    channels = len(contract.channels)
    model_id = _identifier(model_id, "cross-lag model ID")
    raw, budget = _pack(cross_lags, (g.used_samples, channels, channels),
                        _budget(max_working_bytes, "max_working_bytes"))
    blocks = g._plan().multichannel_covariance_blocks(
        channels, raw, budget, _budget(max_terms, "max_terms"))
    return StructuredMultichannelFourierModel(
        contract, model_id, hashlib.sha256(raw).hexdigest(), blocks)
