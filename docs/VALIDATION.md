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
