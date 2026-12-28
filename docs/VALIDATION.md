# Validation

`SampleAxis` and `FrequencyAxis` validate sampling and frequency axes. These are unit-level contracts, not physical detector models.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- CORE-01: Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.
- CORE-02: Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.
- CORE-03: Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.
- CORE-04: Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.
- CORE-05: Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Small-matrix reference

`gw_core.spectral.project_covariance` implements the linear map W C W* for one frequency bin. Seven unit tests cover identity, permutation, complex phase, rank reduction, diagonal covariance, invalid dimensions, nonfinite values, overflow and small numerical scales. Run `PYTHONPATH=src python3 -m unittest discover -s tests -v`. The routine is intended for small analytical fixtures; it does not certify positive semidefiniteness, instrument response, spectral normalization or hardware performance.

## Complex spectral density contract and Welch estimate

- CORE-01.1: `SpectralMatrix` defines schema 1, shape (frequency, channel, channel), unique ordered channel names, common amplitude unit and one-sided spectral density per Hz. Convention: S_ij = E[X_i X_j*]. Validation uses relative bin-local Hermiticity and positive-semidefiniteness tolerance 1e-12; no eigenvalue clipping or unit conversion is performed.
- CORE-03.1 (partial): `welch_matrix` accepts real sampled channels, explicit Hz sampling, periodic Hann or rectangular windows, optional segment-mean removal and segment overlap. It records segment count and discarded samples, not independent degrees of freedom.
- Independent fixtures: Parseval for odd/even lengths, DC/Nyquist weights, complex phase, rank-deficient and subnormal covariances. Cross-spectra are compared against SciPy 1.17.0 with reversed input order because SciPy conjugates its first argument. Relative tolerance 1e-12 and absolute tolerance 1e-15 apply to normalized fixtures; tiny physical spectra use scale-relative comparison.
- Local test stack: NumPy 2.3.5, SciPy 1.17.0. Install `requirements-test.txt` and `.[spectral]`, then run `python -m unittest discover -s tests -v`.
- This is a CPU numerical reference using NumPy FFT and sequential segment accumulation. Distributed streaming, native backend qualification, mixed units, sky maps and effective degrees of freedom remain separate work.
