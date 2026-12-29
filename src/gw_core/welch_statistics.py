# SPDX-License-Identifier: GPL-3.0-only
"""Conditional exact second moments, distinct from an inference likelihood."""
from dataclasses import dataclass

import numpy as np

from .spectral_provenance import EmpiricalSampling


@dataclass(frozen=True, eq=False)
class WhiteWelchMoments:
    sampling: EmpiricalSampling
    bins: tuple[int,...]
    white_gaussian_assumption_id: str
    relative_covariance: np.ndarray

    @property
    def frequencies_hz(self):
        return tuple(self.sampling.sample_axis.sample_rate_hz*k/self.sampling.segment_samples
                     for k in self.bins)

    @property
    def equivalent_dof(self):
        """Scalar variance-equivalent chi-square DOF only, not a likelihood."""
        return 2/np.diag(self.relative_covariance)

    @property
    def correlation(self):
        d=np.sqrt(np.diag(self.relative_covariance))
        return self.relative_covariance/d[:,None]/d[None,:]


def white_gaussian_welch_moments(sampling, bins, *, white_gaussian_assumption_id,
                                 max_working_bytes, max_dft_terms):
    """Exact Cov(P_k/E[P_k],P_l/E[P_l]) under real iid normal samples.

    Count, lag, normalization and endpoint convention come from the
    sampling record. White stationary Gaussian samples are an external
    assumption, never inferred from metadata. The native result includes
    both covariance and pseudo-covariance and all finite segment-pair
    weights. Only undetrended periodic Hann or rectangular windows.
    The two explicit numeric budgets exclude caller-owned bins and
    derived properties (correlation and equivalent_dof).
    """
    if not isinstance(sampling,EmpiricalSampling) or sampling.detrend_mean:
        raise ValueError("undetrended empirical sampling metadata required")
    if not isinstance(white_gaussian_assumption_id,str) or not white_gaussian_assumption_id.strip():
        raise ValueError("white Gaussian assumption identifier required")
    bins=tuple(bins)
    if (not bins or any(type(k) is not int or not 0<=k<=sampling.segment_samples//2 for k in bins)
            or any(b<=a for a,b in zip(bins,bins[1:]))):
        raise ValueError("strictly increasing selected one-sided FFT bins required")
    if (type(max_working_bytes) is not int or max_working_bytes<0
            or type(max_dft_terms) is not int or max_dft_terms<0):
        raise ValueError("explicit nonnegative work and numeric storage budgets required")
    from gw_rust_native import white_welch_relative_covariance
    raw=white_welch_relative_covariance(sampling.segment_samples,sampling.overlap_samples,
        sampling.segment_count,sampling.window,list(bins),max_working_bytes,max_dft_terms)
    cov=np.frombuffer(raw,dtype="<f8").reshape(len(bins),len(bins))
    return WhiteWelchMoments(sampling,bins,white_gaussian_assumption_id,cov)
