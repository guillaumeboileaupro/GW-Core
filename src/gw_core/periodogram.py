# SPDX-License-Identifier: GPL-3.0-only
"""Empirical one-sided spectra with explicit physical observable semantics."""
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .contracts import SampleAxis
from .spectral_matrix import SpectralMatrix, welch_matrix


class Observable(str, Enum):
    """Dimensionless observables remain distinct despite identical SI dimensions."""

    STRAIN = "strain"
    FRACTIONAL_FREQUENCY = "fractional_frequency"
    NORMALIZED_PATH_LENGTH = "normalized_path_length"
    FREQUENCY_FLUCTUATION = "frequency_fluctuation"
    SEISMIC_VELOCITY = "seismic_velocity"
    DISPLACEMENT = "displacement"
    ACCELERATION = "acceleration"

    @property
    def si_amplitude_unit(self) -> str:
        return {
            self.STRAIN: "1",
            self.FRACTIONAL_FREQUENCY: "1",
            self.NORMALIZED_PATH_LENGTH: "1",
            self.FREQUENCY_FLUCTUATION: "Hz",
            self.SEISMIC_VELOCITY: "m/s",
            self.DISPLACEMENT: "m",
            self.ACCELERATION: "m/s^2",
        }[self]

    @property
    def density_unit(self) -> str:
        unit = self.si_amplitude_unit
        return "Hz^-1" if unit == "1" else f"({unit})^2/Hz"


@dataclass(frozen=True)
class Periodogram:
    """One realization; never a theoretical PSD or a Welch ensemble average."""

    spectrum: SpectralMatrix
    sample_axis: SampleAxis
    observable: Observable
    window: str
    detrend_mean: bool

    @property
    def frequency_resolution_hz(self) -> float:
        return self.sample_axis.sample_rate_hz / self.sample_axis.sample_count


def periodogram(samples: np.ndarray, sample_axis: SampleAxis,
                channels: tuple[str, ...], observable: Observable, *,
                window: str = "boxcar", detrend_mean: bool = False) -> Periodogram:
    """Compute P_ij = g X_i conj(X_j) / (fs sum(w**2)).

    Default rectangular window preserves the exact discrete mean-square
    integral; Hann replaces it with a window-weighted mean square.
    DC and even-length Nyquist are not doubled. Samples are real SI
    amplitudes, labelled by physical quantity, not merely by dimension.
    """
    if not isinstance(observable, Observable):
        raise ValueError("explicit physical observable required")
    if not isinstance(sample_axis, SampleAxis):
        raise ValueError("expected SampleAxis")
    estimate = welch_matrix(samples, sample_axis, channels, observable.value,
                            segment_samples=sample_axis.sample_count,
                            window=window, detrend_mean=detrend_mean)
    return Periodogram(estimate.spectrum, sample_axis, observable,
                       estimate.window, estimate.detrend_mean)


def expected_boxcar_from_interior_modes(spectrum: SpectralMatrix,
                                         source_axis: SampleAxis,
                                         observation_axis: SampleAxis, *,
                                         frequency_chunk: int = 32) -> SpectralMatrix:
    """Exact expected finite-record CSD of a frozen real periodic process.

    The input is a (possibly sparse) subset of positive interior bins of
    the latent source rFFT grid; omitted bins have zero power. All modes
    are proper-complex independent across bins, with the supplied complex
    channel CSD per Hz. Active modes must lie below observation Nyquist.
    The result is a theoretical expectation, not empirical data or a
    proof of independent short-record frequency bins.

    This independent NumPy reference uses bounded frequency chunks and
    includes both positive and negative frequency leakage. No detrending
    or window other than the rectangular window is implemented.
    """
    from .contracts import FrequencyAxis
    if (not isinstance(spectrum,SpectralMatrix) or not isinstance(source_axis,SampleAxis)
            or not isinstance(observation_axis,SampleAxis)
            or source_axis.sample_count<2 or observation_axis.sample_count<2
            or type(frequency_chunk) is not int or frequency_chunk<1):
        raise ValueError("expected spectral/sample contracts and positive chunk")
    source_f=np.asarray(spectrum.frequencies.frequencies_hz)
    fs_source,n_source=source_axis.sample_rate_hz,source_axis.sample_count
    fs,n=observation_axis.sample_rate_hz,observation_axis.sample_count
    df=fs_source/n_source
    index=source_f/df
    rounded=np.rint(index)
    last=(n_source-1)//2   # excludes even-N Nyquist; odd last is interior
    if (not np.isfinite(index).all()
            or np.any(rounded<1) or np.any(rounded>last)
            or not np.allclose(index,rounded,rtol=0,atol=1e-9)
            or np.any(source_f>=fs/2)):
        raise ValueError("source frequencies must be positive interior rFFT bins below observation Nyquist")
    f=np.fft.rfftfreq(n,1/fs)
    out=np.empty((len(f),len(spectrum.channels),len(spectrum.channels)),complex)
    c=spectrum.values
    def window_squared(delta):
        x=(delta/fs+.5)%1-.5
        return (n*np.sinc(n*x)/np.sinc(x))**2
    for start in range(0,len(f),frequency_chunk):
        section=slice(start,start+frequency_chunk)
        target=f[section,None]
        plus=window_squared(source_f[None,:]-target)
        minus=window_squared(-source_f[None,:]-target)
        out[section]=df/2*(np.einsum("kf,fij->kij",plus,c)
                            +np.einsum("kf,fij->kij",minus,c.conj()))
    weights=np.full(len(f),2/(fs*n))
    weights[0]/=2
    if n%2==0:
        weights[-1]/=2
    out*=weights[:,None,None]
    return SpectralMatrix(FrequencyAxis(tuple(f)),spectrum.channels,spectrum.amplitude_unit,out)
