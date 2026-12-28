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
