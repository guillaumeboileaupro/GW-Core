# SPDX-License-Identifier: GPL-3.0-only
"""Detector-neutral covariance construction and Gaussian Fourier realizations."""

from dataclasses import dataclass, field

import numpy as np

from .contracts import FrequencyAxis, SampleAxis
from .spectral_matrix import SpectralMatrix


def covariance_from_modes(frequencies: FrequencyAxis, channels: tuple[str, ...],
                          amplitude_unit: str, independent_psd: np.ndarray,
                          mode_asd: np.ndarray) -> SpectralMatrix:
    """C = diag(P_independent) + B B^H for independent latent drivers.

    P has shape (frequency, channel); B has shape (frequency, channel, mode)
    and consists of complex amplitude spectral densities already expressed
    in the declared output amplitude unit per sqrt(Hz). Each mode represents
    an independent normalized driver. Signed/complex couplings are allowed;
    neither measured environmental transfer functions nor a physical response
    are inferred by this routine.
    """
    shape = (len(frequencies.frequencies_hz), len(channels))
    if np.iscomplexobj(independent_psd):
        raise ValueError("independent PSD must be real")
    p = np.asarray(independent_psd, dtype=float)
    b = np.asarray(mode_asd, dtype=np.complex128)
    if (p.shape != shape or b.ndim != 3 or b.shape[:2] != shape
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.isfinite(b).all()):
        raise ValueError("invalid independent PSD or coherent mode shape/values")
    with np.errstate(over="ignore", invalid="ignore"):
        covariance = b @ b.conj().swapaxes(1, 2)
        i = np.arange(shape[1])
        covariance[:, i, i] += p
    return SpectralMatrix(frequencies, channels, amplitude_unit, covariance)


def coherence(spectrum: SpectralMatrix) -> tuple[np.ndarray, np.ndarray]:
    """Complex coherency C_ij/sqrt(C_ii C_jj) and a positive-auto validity mask.

    Squared coherence is abs(coherency)**2. Undefined entries (zero or
    roundoff-negative auto power) are explicitly complex NaN, not zero.
    The input is not modified and finite roundoff violations are not clipped.
    """
    auto = np.diagonal(spectrum.values, axis1=1, axis2=2).real
    valid = (auto[:, :, None] > 0) & (auto[:, None, :] > 0)
    scale = np.sqrt(np.maximum(auto, 0))
    denom = np.where(scale > 0, scale, 1.)
    # Divide in two steps to avoid underflow in the product of tiny PSDs.
    result = spectrum.values.real/denom[:, :, None]/denom[:, None, :]
    imag = spectrum.values.imag/denom[:, :, None]/denom[:, None, :]
    coherency = result + 1j*imag
    coherency[~valid] = complex(np.nan, np.nan)
    if not np.isfinite(coherency[valid]).all():
        raise ValueError("coherence outside floating-point range")
    return coherency, valid


@dataclass(frozen=True, eq=False)
class GaussianSpectrumSampler:
    """Zero-mean real Gaussian periodic samples on an explicit rFFT grid.

    The one-sided matrix uses S_ij=E[X_i conj(X_j)] per Hz. For an
    unnormalized rFFT F and N real samples, E[F F^H] = fs*N*S/g,
    with g=2 at interior frequencies and g=1 at DC and even-N Nyquist.
    Interior complex normals have unit E[|z|^2]; boundary draws are real.
    The model is a finite periodic stationary realization, not an
    overlapping-segment or nonstationary process.
    """
    spectrum: SpectralMatrix
    sample_axis: SampleAxis
    roundoff_eigenvalues: int = field(init=False)
    _factor: np.ndarray = field(init=False, repr=False)
    _endpoints: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.spectrum, SpectralMatrix) or not isinstance(self.sample_axis, SampleAxis):
            raise ValueError("expected a spectral matrix and sample axis")
        n = self.sample_axis.sample_count
        fs = self.sample_axis.sample_rate_hz
        if n < 2:
            raise ValueError("at least two samples required")
        expected = np.fft.rfftfreq(n, d=1/fs)
        actual = np.asarray(self.spectrum.frequencies.frequencies_hz)
        if (actual.shape != expected.shape
                or not np.allclose(actual, expected, rtol=1e-12, atol=0)):
            raise ValueError("spectral frequencies must match the sample rFFT grid")

        data = self.spectrum.values
        scale = np.maximum(np.max(np.abs(data.real), axis=(1, 2)),
                           np.max(np.abs(data.imag), axis=(1, 2)))
        scale[scale == 0] = 1.
        normalized = data.real/scale[:,None,None] + 1j*(data.imag/scale[:,None,None])
        normalized = (normalized+normalized.conj().swapaxes(1,2))/2
        endpoints = (0, len(expected)-1) if n % 2 == 0 else (0,)
        for k in endpoints:
            if np.max(np.abs(normalized[k].imag)) > SpectralMatrix.tolerance:
                raise ValueError("DC/Nyquist covariance must be real for real signals")
            normalized[k] = normalized[k].real

        eigenvalues, vectors = np.linalg.eigh(normalized)
        clipped = int(np.count_nonzero(eigenvalues < 0))
        if np.any(eigenvalues < -SpectralMatrix.tolerance):
            raise ValueError("negative eigenvalue exceeds spectral roundoff tolerance")
        # Only permitted roundoff-scale negative eigenvalues are clipped;
        # report their count. Decompose endpoints using real arithmetic.
        eigenvalues = np.maximum(eigenvalues, 0)
        factor = vectors*np.sqrt(eigenvalues)[:,None,:]
        for k in endpoints:
            real_eigenvalues, real_vectors = np.linalg.eigh(normalized[k].real)
            factor[k] = real_vectors*np.sqrt(np.maximum(real_eigenvalues,0))[None,:]
        with np.errstate(over="ignore", invalid="ignore"):
            factor *= np.sqrt(scale)[:,None,None]
            normalization = np.full(len(expected), np.sqrt(fs)*np.sqrt(n/2))
            normalization[list(endpoints)] *= np.sqrt(2.)
            factor *= normalization[:,None,None]
        if not np.isfinite(factor).all():
            raise ValueError("Fourier factorization outside floating-point range")
        factor.setflags(write=False)
        object.__setattr__(self, "roundoff_eigenvalues", clipped)
        object.__setattr__(self, "_factor", factor)
        object.__setattr__(self, "_endpoints", endpoints)

    def draw_fourier(self, rng: np.random.Generator) -> np.ndarray:
        """Return unnormalized rFFT coefficients, shape (frequency, channel)."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("explicit NumPy random generator required")
        shape = self._factor.shape[:2]
        draws = (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2.)
        for k in self._endpoints:
            draws[k] = rng.standard_normal(shape[1])
        coefficients = np.einsum("fij,fj->fi", self._factor, draws)
        for k in self._endpoints:
            coefficients[k] = coefficients[k].real
        if not np.isfinite(coefficients).all():
            raise ValueError("Fourier realization outside floating-point range")
        return coefficients

    def draw_time_series(self, rng: np.random.Generator) -> np.ndarray:
        """Return real samples in (sample, channel) order."""
        samples = np.fft.irfft(self.draw_fourier(rng), n=self.sample_axis.sample_count, axis=0)
        if not np.isfinite(samples).all():
            raise ValueError("time series outside floating-point range")
        return samples


@dataclass(frozen=True, eq=False)
class IndependentSpectrumSampler:
    """Independent real Gaussian modes without a dense covariance factor.

    Each column is a one-sided PSD in the declared amplitude unit squared
    per Hz. The spectrum must be on the exact sample rFFT grid. Interior
    coefficients satisfy E[|F_k|^2] = fs*N*S_k/2 and have independent
    real/imaginary parts. DC and even-N Nyquist are real and satisfy
    E[F_k^2] = fs*N*S_k. All draws use the caller's explicit RNG.

    This is a finite periodic stationary latent process, not a model of a
    detector response. No dense O(channel_count^2) array is constructed.
    """
    frequencies: FrequencyAxis
    channels: tuple[str, ...]
    amplitude_unit: str
    psd: np.ndarray
    sample_axis: SampleAxis
    _interior_scale: np.ndarray = field(init=False, repr=False)
    _endpoints: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if not isinstance(self.frequencies, FrequencyAxis) or not isinstance(self.sample_axis, SampleAxis):
            raise ValueError("expected frequency and sample axes")
        labels = tuple(self.channels)
        n = self.sample_axis.sample_count
        fs = self.sample_axis.sample_rate_hz
        if (n < 2 or not labels or any(not isinstance(s, str) or not s.strip() for s in labels)
                or len(set(labels)) != len(labels)
                or not isinstance(self.amplitude_unit, str) or not self.amplitude_unit.strip()
                or np.iscomplexobj(self.psd)):
            raise ValueError("invalid independent PSD metadata")
        expected = np.fft.rfftfreq(n, d=1/fs)
        actual = np.asarray(self.frequencies.frequencies_hz, dtype=float)
        if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-12, atol=0):
            raise ValueError("spectral frequencies must match the sample rFFT grid")
        p = np.array(self.psd, dtype=float, copy=True)
        if p.shape != (len(expected), len(labels)) or not np.isfinite(p).all() or np.any(p < 0):
            raise ValueError("expected finite nonnegative PSD (frequency, channel)")
        with np.errstate(over="ignore", invalid="ignore"):
            scale = np.sqrt(p)*np.sqrt(fs)*np.sqrt(n/4)
        endpoints = (0, len(expected)-1) if n % 2 == 0 else (0,)
        if not np.isfinite(scale).all() or not np.isfinite(2*scale[list(endpoints)]).all():
            raise ValueError("Fourier normalization outside floating-point range")
        p.setflags(write=False)
        scale.setflags(write=False)
        object.__setattr__(self, "channels", labels)
        object.__setattr__(self, "frequencies", FrequencyAxis(tuple(actual)))
        object.__setattr__(self, "psd", p)
        object.__setattr__(self, "_interior_scale", scale)
        object.__setattr__(self, "_endpoints", endpoints)

    def draw_fourier(self, rng: np.random.Generator) -> np.ndarray:
        """Unnormalized rFFT coefficients; no RNG state is hidden by the sampler."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("explicit NumPy random generator required")
        scale = self._interior_scale
        with np.errstate(over="ignore", invalid="ignore"):
            re = rng.standard_normal(scale.shape)*scale
            im = rng.standard_normal(scale.shape)*scale
            for k in self._endpoints:
                # The endpoint real coefficient has twice the interior
                # standard deviation; it has no imaginary degree of freedom.
                re[k] *= 2
                im[k] = 0.
        coeff = re+1j*im
        if not np.isfinite(coeff).all():
            raise ValueError("Fourier realization outside floating-point range")
        return coeff

    def draw_time_series(self, rng: np.random.Generator) -> np.ndarray:
        values = np.fft.irfft(self.draw_fourier(rng), n=self.sample_axis.sample_count, axis=0)
        if not np.isfinite(values).all():
            raise ValueError("time series outside floating-point range")
        return values
