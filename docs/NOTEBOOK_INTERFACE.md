# Notebook interface

This page lists the GW-Core interfaces that scientific notebooks can use, the evidence available for them and what remains unqualified. Notebooks call these functions; they do not reimplement them.

## Installation

GW-Core has no published release. Pin a full commit SHA and record it with the notebook output:

```bash
python -m pip install "gw-core[spectral] @ git+https://github.com/guillaumeboileaupro/GW-Core.git@<commit>"
```

The native extension requires Linux and CPython 3.12; its compatible commit is pinned in `requirements-native.txt`. There is no silent fallback between backends.

## Reproducible evidence

```bash
python -m gw_core.spectral_evidence results/gw-core --seed 20270101
```

The command creates a new directory, prints the evidence and exits with status 1 if a check fails. It needs NumPy only, no network, about one second and 60 MB of memory.

| File | Content |
| --- | --- |
| `evidence.json` | Configuration, seed, software versions, check values with limits, file digests; schema `gw-core/spectral-evidence/1` |
| `samples.npy` | First realization, shape (sample, channel), strain, little-endian binary64 |
| `model.gwspec` | Theoretical one-sided covariance |
| `periodogram.gwspec` | Periodogram of the first realization |
| `welch.gwspec` | Averaged Hann estimate of the same realization with 50% overlap |

The `.gwspec` format is described in [Spectral artifacts](SPECTRAL_ARTIFACT.md).

| Check | Limit | Meaning |
| --- | --- | --- |
| Parseval | 1e-10 relative | Integrated periodogram equals the mean square of each record |
| Direct DFT | 1e-10 relative | Explicit summation at selected bins, including DC and Nyquist |
| Hermiticity, negative eigenvalues | 1e-10 relative | For the model, periodogram and Welch matrices |
| Whitened mean | 5 standard errors | The average of 32 periodograms matches the complex model covariance |

The 1e-10 limit is well above binary64 roundoff for 2,048 samples. Repeated runs in the same environment give identical files. Other NumPy, CPU or FFT versions can change the last digits, so compare values with tolerances and digests only within one environment.

## Supported interfaces

| Interface | Input | Output |
| --- | --- | --- |
| `contracts.SampleAxis`, `FrequencyAxis` | Rate in Hz and count; increasing frequencies in Hz | Validated axes |
| `stochastic.covariance_from_modes` | Independent PSD (frequency, channel); complex mode ASD (frequency, channel, mode) | `SpectralMatrix` |
| `stochastic.GaussianSpectrumSampler` | `SpectralMatrix` on the exact rFFT grid; explicit NumPy generator | Real samples (sample, channel) |
| `stochastic.coherence` | `SpectralMatrix` | Complex coherency and validity mask |
| `periodogram.periodogram` | Real samples and physical observable | One-sided single-record spectrum |
| `spectral_matrix.welch_matrix` | Real samples, segment, overlap and window | One-sided averaged spectrum with segment metadata |
| `welch_statistics`, `welch_weights` | Sampling metadata and white Gaussian assumption | Bin covariance, parameter uncertainty, admissible weight |
| `spectral_provenance`, `spectral_artifact` | Spectrum with declared provenance and context | Versioned metadata and files |

Conventions: S_ij = E[X_i X_j*], X_k = sum x_n exp(-2 pi i k n / N), one-sided density per Hz, with doubled interior bins and undoubled DC and even-length Nyquist. A positive delay of channel i multiplies X_i by exp(-2 pi i f delay). Invalid input raises `ValueError`; an exceeded byte budget raises `MemoryError`.

## Qualification status and blockers

The evidence level is **numerical fixture**. The data are synthetic, the strain scale is arbitrary, and no detector or astrophysical result is claimed. All content is generated under GPL-3.0-only; no external data are used.

| Open item | Consequence for notebooks |
| --- | --- |
| CORE-02.1, run and chunk manifests | Not available on the main branch; record run configuration with `evidence.json` |
| CORE-03.4, weights beyond white noise | Do not use scalar Welch weights for colored, detrended, nonstationary or multichannel data |
| CORE-04.2, consumer migration | Detector packages do not yet exchange `.gwspec` files |
| CORE-05, releases | Pin commits; no wheel or Conda package is published |
