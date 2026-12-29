# SPDX-License-Identifier: GPL-3.0-only
"""Independent finite stationary AR(1) Monte Carlo qualification."""
import json
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.periodogram import Observable
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.stationary_fourier import FourierGeometry, stationary_fourier_model


def max_standard_errors(batches, expected):
    se = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    return float(np.max(np.abs(batches.mean(axis=0) - expected) / se))


def qualify(rho, n, overlap, window, detrend, seed):
    segments = 3
    bins = (1, 3, 5)
    step = n - overlap
    length = n + (segments - 1) * step
    geometry = FourierGeometry(
        EmpiricalSampling(SampleAxis(float(n), length), n, overlap,
                          segments, 0, window, detrend), bins)
    budget = dict(max_working_bytes=8_000_000, max_terms=8_000_000)
    model = stationary_fourier_model(
        rho ** np.arange(length), geometry, observable=Observable.STRAIN,
        channel="synthetic-strain", calibration_id="synthetic-unit-strain",
        gaussian_stationary_assumption_id="stationary AR(1) Gaussian fixture",
        model_id=f"AR1 rho={rho}", **budget)
    expected = model.welch_moments(**budget)
    w = np.ones(n) if window == "boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w /= np.linalg.norm(w)
    rng = np.random.default_rng(seed)
    means, covariances, power_covariances = [], [], []
    batches, trials = 32, 512
    for _ in range(batches):
        # Independent records initialized in the invariant distribution.
        # This recurrence is independent of the analytic covariance kernel.
        data = rng.standard_normal((trials, length))
        for t in range(1, length):
            data[:, t] = rho * data[:, t-1] + np.sqrt(1-rho*rho) * data[:, t]
        blocks = []
        for s in range(segments):
            x = data[:, s*step:s*step+n]
            if detrend:
                x = x - x.mean(axis=1, keepdims=True)
            z = np.fft.rfft(x*w, axis=1)[:, bins]
            blocks.append(z)
        z = np.stack(blocks, axis=1)
        real_coordinates = np.stack((z.real, z.imag), axis=-1).reshape(trials, -1)
        psd = (2/n) * np.mean(abs(z)**2, axis=1)
        relative = psd / expected.expected_one_sided_psd
        means.append(relative.mean(axis=0))
        covariances.append(np.cov(real_coordinates, rowvar=False, ddof=1))
        power_covariances.append(np.cov(relative, rowvar=False, ddof=1))
    coefficient_z = max_standard_errors(np.asarray(covariances), model.covariance)
    mean_z = max_standard_errors(np.asarray(means), np.ones(len(bins)))
    power_z = max_standard_errors(np.asarray(power_covariances), expected.relative_covariance)
    # Prespecified regression tolerance across independent batch estimates.
    assert max(coefficient_z, mean_z, power_z) < 6
    c = model.covariance
    groups = np.repeat(np.arange(segments), 2*len(bins))
    block = np.where(groups[:, None] == groups[None, :], c, 0.)
    # Expected log-likelihood loss if intersegment correlations are ignored.
    kl = .5 * (np.linalg.slogdet(block)[1] - np.linalg.slogdet(c)[1]
               + np.trace(np.linalg.solve(block, c)) - len(c))
    d = np.sqrt(np.diag(c))
    cross_corr = np.max(np.abs((c-block)/d[:, None]/d[None, :]))
    return dict(rho=rho, nfft=n, overlap=overlap, window=window, detrend=detrend,
                independent_trials=batches*trials, segments=segments, bins=list(bins),
                dimension=geometry.dimension, max_coefficient_covariance_se=coefficient_z,
                max_relative_mean_se=mean_z, max_relative_power_covariance_se=power_z,
                max_abs_intersegment_correlation=float(cross_corr),
                expected_segment_independence_nll_loss_nats=float(kl))


def run():
    start = time.perf_counter()
    results = [qualify(.85, 16, 0, "boxcar", False, 2026122901),
               qualify(-.7, 16, 8, "hann", True, 2026122902)]
    return dict(model="real zero-mean stationary Gaussian AR(1), unit variance",
                results=results, runtime_s=time.perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
