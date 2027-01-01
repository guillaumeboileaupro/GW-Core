# SPDX-License-Identifier: GPL-3.0-only
"""Deterministic spectral fixture with machine-readable evidence.

    python -m gw_core.spectral_evidence OUTPUT_DIRECTORY [--seed SEED]

A synthetic numerical fixture for notebooks and consumers. It contains no
detector response, instrument noise model or astrophysical signal.
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from math import sqrt
from pathlib import Path
import platform

import numpy as np

from .contracts import FrequencyAxis, SampleAxis
from .periodogram import Observable, periodogram
from .spectral_artifact import Epoch, SpectralArtifact, SpectralContext, write_artifact
from .spectral_matrix import welch_matrix
from .spectral_provenance import SpectralProvenance, SpectralRecord, SpectrumKind
from .stochastic import GaussianSpectrumSampler, covariance_from_modes

SCHEMA = "gw-core/spectral-evidence/1"
CHANNELS = ("a", "b", "c")
AXIS = SampleAxis(16., 2048)
SEGMENT, OVERLAP = 256, 128
REALIZATIONS = 32
PSD_SCALE = 1e-42  # strain^2/Hz
# Acceptance limits, chosen before evaluation: roundoff for identities,
# five standard errors for sampled statistics.
ROUNDOFF, STANDARD_ERRORS = 1e-10, 5.


def model_spectrum():
    """Independent power plus one coherent driver delayed between channels."""
    f = np.fft.rfftfreq(AXIS.sample_count, 1/AXIS.sample_rate_hz)
    independent = PSD_SCALE*np.array([1., 2., .5])/(1+(f[:, None]/4)**2)
    # Integer-sample delays keep DC and Nyquist covariance real.
    delay = np.array([0, 1, 3])/AXIS.sample_rate_hz
    mode = sqrt(PSD_SCALE)*np.array([.8, -.6, .5])*np.exp(-2j*np.pi*f[:, None]*delay)
    return covariance_from_modes(FrequencyAxis(tuple(f.tolist())), CHANNELS, "strain",
                                 independent, mode[:, :, None])


def _relative_minimum_eigenvalue(values):
    scale = np.max(np.abs(values), axis=(1, 2), keepdims=True)
    return float(np.min(np.linalg.eigvalsh(values/scale)))


def _hermitian_error(values):
    return float(np.max(np.abs(values-values.conj().swapaxes(1, 2)))/np.max(np.abs(values)))


def _parseval_error(samples, spectrum, df):
    """Exact discrete identity for one rectangular-window record."""
    power = np.einsum("fii->i", spectrum.values).real*df
    return float(np.max(np.abs(power/np.mean(samples**2, axis=0)-1)))


def _direct_dft_error(samples, spectrum):
    """Recompute selected bins by explicit summation, without an FFT."""
    n = len(samples)
    bins = np.array([0, 1, 7, n//4, n//2-1, n//2])
    # Reduce the integer phase first to keep the trigonometric argument exact.
    phase = np.exp(-2j*np.pi*(np.outer(bins, np.arange(n)) % n)/n)
    x = phase @ samples
    weight = np.where((bins == 0) | (bins == n//2), 1, 2)/(AXIS.sample_rate_hz*n)
    direct = weight[:, None, None]*x[:, :, None]*x[:, None, :].conj()
    scale = np.max(np.abs(direct), axis=(1, 2), keepdims=True)
    return float(np.max(np.abs(spectrum.values[bins]-direct)/scale))


def build(seed: int):
    """Return (artifacts by filename, first realization, evidence dictionary)."""
    if type(seed) is not int or not 0 <= seed < 2**53:
        raise ValueError("nonnegative integer seed below 2^53 required")
    model = model_spectrum()
    sampler = GaussianSpectrumSampler(model, AXIS)
    streams = np.random.SeedSequence(seed).spawn(REALIZATIONS)
    realizations = [sampler.draw_time_series(np.random.Generator(np.random.PCG64(s)))
                    for s in streams]
    estimates = [periodogram(x, AXIS, CHANNELS, Observable.STRAIN) for x in realizations]
    first = realizations[0]
    welch = welch_matrix(first, AXIS, CHANNELS, "strain",
                         segment_samples=SEGMENT, overlap_samples=OVERLAP)

    # Whitened interior periodograms average to the identity; each element
    # of the mean has standard error 1/sqrt(number of complex vectors).
    interior = slice(1, -1)
    lower = np.linalg.cholesky(model.values[interior]/PSD_SCALE)
    mean = np.mean([e.spectrum.values[interior] for e in estimates], axis=0)/PSD_SCALE
    half = np.linalg.solve(lower, mean)
    whitened = np.linalg.solve(lower, half.conj().swapaxes(1, 2)).mean(axis=0)
    vectors = REALIZATIONS*len(lower)
    deviation = float(np.max(np.abs(whitened-np.eye(len(CHANNELS))))*sqrt(vectors))

    df = estimates[0].frequency_resolution_hz
    spectra = {"model": model, "periodogram": estimates[0].spectrum, "welch": welch.spectrum}
    checks = {
        "parseval_max_relative_error": (max(_parseval_error(x, e.spectrum, df)
                                            for x, e in zip(realizations, estimates)), ROUNDOFF),
        "direct_dft_max_relative_error": (_direct_dft_error(first, estimates[0].spectrum), ROUNDOFF),
        "whitened_mean_max_standard_errors": (deviation, STANDARD_ERRORS),
    }
    for name, s in spectra.items():
        checks[f"{name}_hermitian_relative_error"] = (_hermitian_error(s.values), ROUNDOFF)
        checks[f"{name}_negative_eigenvalue_relative"] = (
            max(0., -_relative_minimum_eigenvalue(s.values)), ROUNDOFF)

    digest = hashlib.sha256(first.astype("<f8").tobytes()).hexdigest()
    config = {"seed": seed, "rng": "PCG64/SeedSequence.spawn", "realizations": REALIZATIONS,
              "sample_rate_hz": AXIS.sample_rate_hz, "sample_count": AXIS.sample_count,
              "welch_segment_samples": SEGMENT, "welch_overlap_samples": OVERLAP,
              "channels": list(CHANNELS), "psd_scale_per_hz": PSD_SCALE}
    config_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    common = dict(analysis_band_hz=(df, AXIS.sample_rate_hz/2-df),
                  calibration_id="synthetic-identity", source_id="gw-core-spectral-evidence")
    context = SpectralContext(Epoch("TCB", "synthetic-origin", 0), "synthetic-frame",
                              "synthetic-abc", "synthetic-identity", "1", "1")
    empirical = dict(common, source_sha256=(digest,))
    artifacts = {
        "model.gwspec": SpectralArtifact(SpectralRecord(model, SpectralProvenance(
            SpectrumKind.MODEL, Observable.STRAIN, source_sha256=(config_digest,), **common)), context),
        "periodogram.gwspec": SpectralArtifact(
            SpectralRecord.from_periodogram(estimates[0], **empirical), context),
        # The coarser Welch grid has its own representable band.
        "welch.gwspec": SpectralArtifact(SpectralRecord.from_welch(
            welch, observable=Observable.STRAIN, **dict(empirical, analysis_band_hz=(
                AXIS.sample_rate_hz/SEGMENT, AXIS.sample_rate_hz*(.5-1/SEGMENT)))), context),
    }
    try:
        package = version("gw-core")
    except PackageNotFoundError:
        package = "uninstalled source tree"
    evidence = {
        "schema": SCHEMA, "qualification": "numerical fixture",
        "configuration": config, "configuration_sha256": config_digest,
        "environment": {"gw-core": package, "numpy": np.__version__,
                        "python": platform.python_version(), "machine": platform.machine()},
        "checks": {name: {"value": value, "limit": limit, "passed": bool(value <= limit)}
                   for name, (value, limit) in checks.items()},
    }
    evidence["passed"] = all(c["passed"] for c in evidence["checks"].values())
    return artifacts, first, evidence


def write(directory: Path, seed: int) -> dict:
    """Write into a new directory; an existing one is never modified."""
    artifacts, samples, evidence = build(seed)
    directory = Path(directory)
    directory.mkdir(parents=True)
    files = {name: write_artifact(directory/name, item) for name, item in artifacts.items()}
    np.save(directory/"samples.npy", samples.astype("<f8"), allow_pickle=False)
    files["samples.npy"] = hashlib.sha256((directory/"samples.npy").read_bytes()).hexdigest()
    evidence["files_sha256"] = files
    (directory/"evidence.json").write_text(
        json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="ascii")
    return evidence


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Write a synthetic spectral fixture and evidence.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=20270101)
    args = parser.parse_args(argv)
    evidence = write(args.directory, args.seed)
    print(json.dumps(evidence, indent=2, sort_keys=True))
    return 0 if evidence["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
