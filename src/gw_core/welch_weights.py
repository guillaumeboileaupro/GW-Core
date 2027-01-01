# SPDX-License-Identifier: GPL-3.0-only
"""Admissibility of an approximate weight for a Welch spectral likelihood.

The working likelihood treats averaged powers P_k as independent,

    NLL = 1/2 sum_k nu_k [ln m_k + P_k/m_k],  ln m = ln m0 + D theta,

with nominal real DOF nu_k = 2K for complex bins and K for DC and even
Nyquist, K being the segment count. Overlap and tapering invalidate the
independence; the exact second moments of P give the actual uncertainty.
"""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .welch_statistics import WhiteWelchMoments


def nominal_dof(sampling, bins) -> np.ndarray:
    """2K for complex bins, K for real endpoints; not an independence claim."""
    n = sampling.segment_samples
    return np.array([sampling.segment_count*(1 if k == 0 or 2*k == n else 2) for k in bins],
                    dtype=float)


@dataclass(frozen=True, eq=False)
class WelchWeightDiagnostic:
    """First-order uncertainty for log-PSD parameters, at the true model.

    naive_covariance is the inverse working Fisher matrix; covariance is
    the sandwich F^-1 J F^-1 of the same estimator. Each inflation value is
    a generalized eigenvalue of covariance relative to naive_covariance.
    """
    nominal_dof: np.ndarray
    naive_covariance: np.ndarray
    covariance: np.ndarray
    inflation: np.ndarray

    def scalar_weight(self, *, max_relative_spread: float) -> float:
        """One factor multiplying the working NLL, or ValueError.

        A single factor is valid only if all parameter combinations have the
        same inflation. The largest one is used, so that the weight does not
        overstate information within the accepted spread.
        """
        if (isinstance(max_relative_spread, bool) or not isfinite(max_relative_spread)
                or max_relative_spread < 0):
            raise ValueError("nonnegative finite inflation spread required")
        low, high = self.inflation[0], self.inflation[-1]
        if high-low > max_relative_spread*high:
            raise ValueError("no common likelihood weight for these parameters; "
                             "use the corrected covariance")
        return float(1/high)


def welch_weight_diagnostic(moments, design) -> WelchWeightDiagnostic:
    """Propagate exact white-Gaussian Welch moments to log-PSD parameters.

    design has shape (selected bin, parameter), D_ka = d ln m_k/d theta_a. All
    bins used by the fit must be selected, since omitted bins are ignored.
    """
    if not isinstance(moments, WhiteWelchMoments):
        raise ValueError("exact white Gaussian Welch moments required")
    d = np.asarray(design)
    if np.iscomplexobj(d):
        raise ValueError("real design matrix required")
    d = np.array(d, dtype=float)
    if d.ndim != 2 or d.shape[0] != len(moments.bins) or not d.shape[1] or not np.isfinite(d).all():
        raise ValueError("finite design with shape (selected bin, parameter) required")
    if np.linalg.matrix_rank(d) < d.shape[1]:
        raise ValueError("parameters are not identifiable on the selected bins")
    nu = nominal_dof(moments.sampling, moments.bins)
    # With orthonormal q, sqrt(nu/2) D = q r: F = r^T r and J = r^T A r.
    q, r = np.linalg.qr(np.sqrt(nu/2)[:, None]*d)
    scaled = np.sqrt(nu/2)[:, None]*q
    a = scaled.T @ moments.relative_covariance @ scaled
    a = (a+a.T)/2
    inverse = np.linalg.solve(r, np.eye(len(r)))
    arrays = (nu, inverse @ inverse.T, inverse @ a @ inverse.T, np.linalg.eigvalsh(a))
    for value in arrays:
        value.setflags(write=False)
    return WelchWeightDiagnostic(*arrays)
