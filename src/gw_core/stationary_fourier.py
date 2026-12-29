# SPDX-License-Identifier: GPL-3.0-only
"""Exact finite stationary Gaussian real Fourier likelihood.

One calibrated real channel, explicit external stationarity/zero-mean
Gaussian assumption, full correlation of selected Fourier coordinates.
This module is not a probability density for an averaged Welch CSD.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from .periodogram import Observable
from .spectral_provenance import EmpiricalSampling


def _budget(value,name):
    if type(value) is not int or value<0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _identifier(value,name):
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f"explicit {name} required")
    return value


def _pack_real(value,length,budget):
    if (not isinstance(value,np.ndarray) or value.shape!=(length,)
            or value.dtype.kind not in "fiu"):
        raise ValueError("expected exact one-dimensional real numeric NumPy array")
    size=8*length
    # Reserve conversion scratch as well as immutable packed input.
    if 2*size>budget:
        raise MemoryError("input conversion exceeds numerical byte budget")
    raw=value.astype("<f8",order="C",copy=False).tobytes()
    return raw,budget-len(raw)


@dataclass(frozen=True)
class FourierGeometry:
    sampling: EmpiricalSampling
    bins: tuple[int,...]

    def __post_init__(self):
        if not isinstance(self.sampling,EmpiricalSampling):
            raise ValueError("explicit empirical sampling required")
        bins=tuple(self.bins)
        n=self.sampling.segment_samples
        if not bins or any(type(k) is not int or not 0<=k<=n//2 for k in bins) or any(
                y<=x for x,y in zip(bins,bins[1:])):
            raise ValueError("expected increasing selected one-sided FFT bins")
        object.__setattr__(self,"bins",bins)

    @property
    def used_samples(self):
        return self.sampling.sample_axis.sample_count-self.sampling.discarded_tail_samples

    @property
    def row_labels(self):
        """Exact segment, bin and real/imag ordering, including real endpoints."""
        n=self.sampling.segment_samples
        return tuple((s,k,part) for s in range(self.sampling.segment_count) for k in self.bins
                     for part in (("real",) if k==0 or (n%2==0 and k==n//2) else ("real","imag")))

    @property
    def dimension(self):
        n=self.sampling.segment_samples
        q=sum(1 if k==0 or (n%2==0 and k==n//2) else 2 for k in self.bins)
        return self.sampling.segment_count*q

    def _plan(self):
        from gw_rust_native import StationaryFourierPlan
        s=self.sampling
        return StationaryFourierPlan(s.segment_samples,s.overlap_samples,s.segment_count,
                                    s.window,s.detrend_mean,list(self.bins))


@dataclass(frozen=True,eq=False)
class StationaryFourierObservation:
    geometry: FourierGeometry
    observable: Observable
    channel: str
    calibration_id: str
    gaussian_stationary_assumption_id: str
    used_samples_sha256: str
    _coefficients: bytes

    @property
    def coefficients(self):
        return np.frombuffer(self._coefficients,dtype="<f8")

    def nll(self,model,*,max_working_bytes,max_terms):
        """Exact joint real coefficient NLL; singular selections reject."""
        from gw_rust_native import real_gaussian_nll
        if (not isinstance(model,StationaryFourierModel) or self.geometry!=model.geometry
                or self.observable is not model.observable or self.channel!=model.channel
                or self.calibration_id!=model.calibration_id
                or self.gaussian_stationary_assumption_id!=model.gaussian_stationary_assumption_id):
            raise ValueError("incompatible model geometry, calibration, channel or assumptions")
        return real_gaussian_nll(self._coefficients,model._covariance,
                                 _budget(max_working_bytes,"max_working_bytes"),
                                 _budget(max_terms,"max_terms"))


@dataclass(frozen=True,eq=False)
class ColoredWelchMoments:
    expected_one_sided_psd: np.ndarray
    relative_covariance: np.ndarray

    @property
    def equivalent_dof(self):
        """Variance-equivalent chi-square second moment, not a likelihood."""
        return 2/np.diag(self.relative_covariance)

    @property
    def correlation(self):
        a=np.sqrt(np.diag(self.relative_covariance))
        return self.relative_covariance/a[:,None]/a[None,:]


@dataclass(frozen=True,eq=False)
class StationaryFourierModel:
    geometry: FourierGeometry
    observable: Observable
    channel: str
    calibration_id: str
    gaussian_stationary_assumption_id: str
    model_id: str
    autocovariance_sha256: str
    _covariance: bytes

    @property
    def covariance(self):
        n=self.geometry.dimension
        return np.frombuffer(self._covariance,dtype="<f8").reshape(n,n)

    def welch_moments(self,*,max_working_bytes,max_terms):
        """Moment diagnostic even with redundant Fourier coordinates.

        Welch one-sided mean PSD uses the exact window normalization and
        endpoint weights. Covariance is relative to that mean. Zero mean
        power (e.g. detrended rectangular DC) cannot be ratio-normalized.
        """
        raw=self.geometry._plan().moments(self._covariance,
                        _budget(max_working_bytes,"max_working_bytes"),_budget(max_terms,"max_terms"))
        n=len(self.geometry.bins)
        a=np.frombuffer(raw,dtype="<f8")
        s=self.geometry.sampling
        factor=np.array([1. if k==0 or (s.segment_samples%2==0 and k==s.segment_samples//2)
                         else 2. for k in self.geometry.bins])/s.sample_axis.sample_rate_hz
        power=factor*a[:n]
        power.setflags(write=False)
        return ColoredWelchMoments(power,a[n:].reshape(n,n))


def _metadata(geometry,observable,channel,calibration_id,assumption_id):
    if not isinstance(geometry,FourierGeometry) or not isinstance(observable,Observable):
        raise ValueError("explicit Fourier geometry and observable required")
    return (geometry,observable,_identifier(channel,"channel"),_identifier(calibration_id,"calibration ID"),
            _identifier(assumption_id,"zero-mean stationary Gaussian assumption ID"))


def observe_stationary_fourier(samples,geometry,*,observable,channel,calibration_id,
                              gaussian_stationary_assumption_id,max_working_bytes,max_terms):
    """Project actual calibrated real time samples; no hidden centering.

    Full sample axis length is required; the declared discarded tail is
    excluded from the operator and the used-sample content hash. Windowed
    mean-removal is applied only when in the sampling metadata.
    """
    args=_metadata(geometry,observable,channel,calibration_id,gaussian_stationary_assumption_id)
    if not isinstance(samples,np.ndarray) or samples.shape!=(geometry.sampling.sample_axis.sample_count,):
        raise ValueError("sample record must match declared sample axis")
    raw,budget=_pack_real(samples[:geometry.used_samples],geometry.used_samples,
                         _budget(max_working_bytes,"max_working_bytes"))
    coeff=geometry._plan().coefficients(raw,budget,_budget(max_terms,"max_terms"))
    return StationaryFourierObservation(*args,hashlib.sha256(raw).hexdigest(),coeff)


def stationary_fourier_model(autocovariance,geometry,*,observable,channel,calibration_id,
                             gaussian_stationary_assumption_id,model_id,max_working_bytes,max_terms):
    """Autocovariance lag 0 through used_samples-1 in observable squared.

    The native model checks positive finite Toeplitz innovations over the
    complete used sample record. Coefficient covariance may be singular
    when the linear operator is redundant. No PSD extrapolation or
    automatic periodic extension, jitter, band selection or resampling.
    """
    args=_metadata(geometry,observable,channel,calibration_id,gaussian_stationary_assumption_id)
    model_id=_identifier(model_id,"autocovariance model ID")
    raw,budget=_pack_real(autocovariance,geometry.used_samples,
                         _budget(max_working_bytes,"max_working_bytes"))
    cov=geometry._plan().covariance(raw,budget,_budget(max_terms,"max_terms"))
    return StationaryFourierModel(*args,model_id,hashlib.sha256(raw).hexdigest(),cov)
