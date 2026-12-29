# SPDX-License-Identifier: GPL-3.0-only
"""Finite nonstationary real Fourier observations and sampled response models.

The output is zero-mean Gaussian but is not assumed stationary. A model
uses stationary latent real channels and a time-dependent finite tap map.
Model-specific latent labels, response and lag identifiers are deliberately
separate from the physical observation contract.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

from .multichannel_fourier import _pack
from .periodogram import Observable
from .spectral_matrix import _labels
from .stationary_fourier import FourierGeometry, _budget, _identifier


@dataclass(frozen=True)
class TimeVaryingFourierContract:
    geometry: FourierGeometry
    channels: tuple[str, ...]
    observable: Observable
    calibration_ids: tuple[str, ...]
    time_grid_id: str
    first_sample_index: int
    gaussian_assumption_id: str

    def __post_init__(self):
        if not isinstance(self.geometry, FourierGeometry):
            raise ValueError("explicit Fourier geometry required")
        if not isinstance(self.observable, Observable):
            raise ValueError("explicit common physical observable required")
        if isinstance(self.channels,str) or isinstance(self.calibration_ids,str):
            raise ValueError("ordered channel and calibration tuples required")
        channels=_labels(self.channels)
        calibration_ids=tuple(self.calibration_ids)
        if len(calibration_ids)!=len(channels):
            raise ValueError("one calibration ID per ordered output channel required")
        for value in calibration_ids:
            _identifier(value,"channel calibration ID")
        _identifier(self.time_grid_id,"sample time grid ID")
        if type(self.first_sample_index) is not int:
            raise ValueError("exact integer first sample index required")
        _identifier(self.gaussian_assumption_id,"zero-mean Gaussian assumption ID")
        object.__setattr__(self,"channels",channels)
        object.__setattr__(self,"calibration_ids",calibration_ids)

    @property
    def dimension(self):
        return self.geometry.dimension*len(self.channels)

    @property
    def row_labels(self):
        return tuple((s,channel,k,part)
                     for s in range(self.geometry.sampling.segment_count)
                     for channel in self.channels
                     for k in self.geometry.bins
                     for part in (("real",) if k==0 or (
                         self.geometry.sampling.segment_samples%2==0 and
                         k==self.geometry.sampling.segment_samples//2) else ("real","imag")))


@dataclass(frozen=True)
class SampledLinearResponseContract:
    """Finite tap response, with common latent and output observable units.

    H[time,tap,output,latent] has units output amplitude / latent amplitude.
    The declared time grid and sample rate are shared by all channels.
    Encoded nonnegative delays are measured from output time + lookahead.
    Physical signed lag = encoded delay - lookahead_samples. The latent
    input starts max(delays)-lookahead samples before the output and
    includes lookahead samples after the used output prefix. Default zero
    lookahead retains the original causal contract. No implicit padding.
    """
    observation: TimeVaryingFourierContract
    latent_channels: tuple[str, ...]
    latent_observable: Observable
    delays: tuple[int, ...]
    response_id: str
    latent_stationary_assumption_id: str
    lookahead_samples: int = 0

    def __post_init__(self):
        if not isinstance(self.observation, TimeVaryingFourierContract):
            raise ValueError("explicit nonstationary observation contract required")
        if not isinstance(self.latent_observable, Observable) or isinstance(self.latent_channels,str):
            raise ValueError("explicit ordered latent channels and observable required")
        labels=_labels(self.latent_channels)
        delays=tuple(self.delays)
        if (not delays or any(type(d) is not int or d<0 for d in delays)
                or any(a>=b for a,b in zip(delays,delays[1:]))):
            raise ValueError("strictly increasing nonnegative integer tap delays required")
        if (type(self.lookahead_samples) is not int or
                not 0<=self.lookahead_samples<=delays[-1]):
            raise ValueError("lookahead must be a nonnegative integer within the encoded support")
        _identifier(self.response_id,"sampled response ID")
        _identifier(self.latent_stationary_assumption_id,"stationary Gaussian latent assumption ID")
        object.__setattr__(self,"latent_channels",labels)
        object.__setattr__(self,"delays",delays)

    @property
    def latent_samples(self):
        return self.observation.geometry.used_samples+self.delays[-1]

    @property
    def latent_first_sample_index(self):
        return self.observation.first_sample_index+self.lookahead_samples-self.delays[-1]

    @property
    def physical_delays(self):
        return tuple(d-self.lookahead_samples for d in self.delays)

    @property
    def latent_stop_sample_index(self):
        """Exclusive upper bound on the same physical time grid."""
        return self.latent_first_sample_index+self.latent_samples

    @property
    def response_shape(self):
        return (self.observation.geometry.used_samples,len(self.delays),
                len(self.observation.channels),len(self.latent_channels))

    @property
    def lag_shape(self):
        n=len(self.latent_channels)
        return (self.latent_samples,n,n)

    @property
    def latent_shape(self):
        return (self.latent_samples,len(self.latent_channels))


@dataclass(frozen=True,eq=False)
class TimeVaryingFourierObservation:
    contract: TimeVaryingFourierContract
    used_samples_sha256: str
    _coefficients: bytes

    @property
    def coefficients(self):
        return np.frombuffer(self._coefficients,dtype="<f8")

    def nll(self,model,*,max_working_bytes,max_terms):
        if not isinstance(model,TimeVaryingFourierModel) or model.response.observation!=self.contract:
            raise ValueError("incompatible observation geometry, time grid, calibration or assumptions")
        from gw_rust_native import real_gaussian_nll
        return real_gaussian_nll(self._coefficients,model._covariance,
                  _budget(max_working_bytes,"max_working_bytes"),_budget(max_terms,"max_terms"))


@dataclass(frozen=True,eq=False)
class TimeVaryingFourierModel:
    response: SampledLinearResponseContract
    model_id: str
    response_sha256: str
    latent_lags_sha256: str
    _covariance: bytes

    @property
    def covariance(self):
        n=self.response.observation.dimension
        return np.frombuffer(self._covariance,dtype="<f8").reshape(n,n)


def observe_time_varying_fourier(samples,contract,*,max_working_bytes,max_terms):
    """Project actual calibrated real time/channel record; exclude declared tail."""
    if not isinstance(contract,TimeVaryingFourierContract):
        raise ValueError("explicit nonstationary observation contract required")
    g=contract.geometry
    c=len(contract.channels)
    if not isinstance(samples,np.ndarray) or samples.shape!=(g.sampling.sample_axis.sample_count,c):
        raise ValueError("sample record must match declared time and output channel axes")
    raw,budget=_pack(samples[:g.used_samples],(g.used_samples,c),
                        _budget(max_working_bytes,"max_working_bytes"))
    coeff=g._plan().multichannel_coefficients(c,raw,budget,_budget(max_terms,"max_terms"))
    return TimeVaryingFourierObservation(contract,hashlib.sha256(raw).hexdigest(),coeff)


def apply_sampled_response(latent_samples,response_values,contract,*,max_working_bytes,max_terms):
    """Apply the exact real tap operator to complete declared latent support.

    The output covers only the used prefix (no fabricated discarded tail).
    """
    if not isinstance(contract,SampledLinearResponseContract):
        raise ValueError("explicit sampled response contract required")
    g=contract.observation.geometry
    h,budget=_pack(response_values,contract.response_shape,_budget(max_working_bytes,"max_working_bytes"))
    x,budget=_pack(latent_samples,contract.latent_shape,budget)
    c=len(contract.observation.channels)
    raw=g._plan().apply_time_varying_response(c,len(contract.latent_channels),list(contract.delays),
                                 h,x,budget,_budget(max_terms,"max_terms"))
    return np.frombuffer(raw,dtype="<f8").reshape(g.used_samples,c)


def time_varying_fourier_model(cross_lags,response_values,contract,*,model_id,max_working_bytes,max_terms):
    """Exact finite Fourier covariance for stationary latent Gaussian cross-lags.

    R[h,a,b] = E[x_a(t) x_b(t+h)] with negative lags transposed.
    Strict latent PD admission; projected redundancy is rejected at NLL.
    Response and lags are immutable hashed inputs in declared channel order.
    """
    if not isinstance(contract,SampledLinearResponseContract):
        raise ValueError("explicit sampled response contract required")
    g=contract.observation.geometry
    model_id=_identifier(model_id,"latent covariance model ID")
    h,budget=_pack(response_values,contract.response_shape,_budget(max_working_bytes,"max_working_bytes"))
    r,budget=_pack(cross_lags,contract.lag_shape,budget)
    cov=g._plan().time_varying_covariance(len(contract.observation.channels),
                    len(contract.latent_channels),list(contract.delays),h,r,budget,
                    _budget(max_terms,"max_terms"))
    return TimeVaryingFourierModel(contract,model_id,hashlib.sha256(h).hexdigest(),
                                    hashlib.sha256(r).hexdigest(),cov)
