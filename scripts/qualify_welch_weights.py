"""Seeded qualification of Welch likelihood weights by repeated spectral fits."""
import json
from statistics import NormalDist
import time

import numpy as np

from gw_core.contracts import SampleAxis
from gw_core.spectral_provenance import EmpiricalSampling
from gw_core.welch_statistics import white_gaussian_welch_moments
from gw_core.welch_weights import nominal_dof, welch_weight_diagnostic

LEVEL = .9
SEGMENTS = 32
BATCHES, TRIALS = 32, 256
# Accepted relative difference of inflation between the two parameters.
SPREAD = .1


def relative_powers(rng, n, overlap, window, bins):
    """Averaged powers of unit white noise, normalized to unit expectation."""
    step = n-overlap
    w = np.ones(n) if window == "boxcar" else .5-.5*np.cos(2*np.pi*np.arange(n)/n)
    w = w/np.linalg.norm(w)
    data = rng.normal(size=(TRIALS, n+(SEGMENTS-1)*step))
    total = np.zeros((TRIALS, len(bins)))
    for h in range(SEGMENTS):
        total += abs(np.fft.rfft(data[:, h*step:h*step+n]*w, axis=1)[:, bins])**2
    return total/SEGMENTS


def fit(powers, design, half_dof):
    """Maximize the nonlinear working likelihood by Fisher scoring."""
    gain = np.linalg.solve(design.T @ (half_dof[:, None]*design), design.T*half_dof)
    theta = np.zeros((len(powers), design.shape[1]))
    for _ in range(50):
        step = (powers*np.exp(-theta @ design.T)-1) @ gain.T
        theta += step
        if np.max(abs(step)) < 1e-12:
            return theta
    raise RuntimeError("spectral fit did not converge")


def run():
    start = time.perf_counter()
    z = NormalDist().inv_cdf((1+LEVEL)/2)
    results = []
    for i, (n, overlap, window) in enumerate(((64, 0, "boxcar"), (64, 0, "hann"),
                                              (64, 32, "hann"), (65, 48, "hann"))):
        bins = tuple(range(1, (n-1)//2+1))
        x = np.log(np.array(bins))
        design = np.column_stack((np.ones(len(bins)), x-x.mean()))
        s = EmpiricalSampling(SampleAxis(1., n+(SEGMENTS-1)*(n-overlap)),
                              n, overlap, SEGMENTS, 0, window, False)
        moments = white_gaussian_welch_moments(
            s, bins, white_gaussian_assumption_id="independent synthetic real iid N(0,1)",
            max_working_bytes=10_000_000, max_dft_terms=100_000_000)
        out = welch_weight_diagnostic(moments, design)
        weight = out.scalar_weight(max_relative_spread=SPREAD)
        half = nominal_dof(s, bins)/2
        rng = np.random.default_rng(20270101+i)
        fits = [fit(relative_powers(rng, n, overlap, window, bins), design, half)
                for _ in range(BATCHES)]
        cov = np.array([np.cov(t, rowvar=False) for t in fits])
        se = cov.std(axis=0, ddof=1)/np.sqrt(BATCHES)
        discrepancy = float(np.max(abs(cov.mean(axis=0)-out.covariance)/se))

        def coverage(covariance):
            sigma = np.sqrt(np.diag(covariance))
            per_batch = np.array([(abs(t) < z*sigma).mean(axis=0) for t in fits])
            return per_batch.mean(axis=0), per_batch.std(axis=0, ddof=1)/np.sqrt(BATCHES)

        naive, _ = coverage(out.naive_covariance)
        corrected, corrected_se = coverage(out.covariance)
        weighted, weighted_se = coverage(out.naive_covariance/weight)
        # Six batch standard errors, fixed before evaluation. The scalar
        # weight is conservative, so only undercoverage is a failure.
        assert discrepancy < 6
        assert np.all(abs(corrected-LEVEL) < 6*corrected_se)
        assert np.all(weighted > LEVEL-6*weighted_se)
        if window == "hann":
            assert np.all(naive < LEVEL-.05)
        results.append(dict(
            nfft=n, overlap=overlap, window=window, segments=SEGMENTS, bins=len(bins),
            fits=BATCHES*TRIALS, parameters=["log_amplitude", "log_slope"],
            inflation=out.inflation.tolist(), scalar_weight=weight,
            max_covariance_standard_errors=discrepancy,
            naive_coverage=naive.tolist(), corrected_coverage=corrected.tolist(),
            weighted_coverage=weighted.tolist()))
    return dict(model="real iid zero-mean Gaussian; no detrend", nominal_coverage=LEVEL,
                results=results, runtime_s=time.perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
