# GW-Core - Backlog

- [ ] **CORE-01 - Specify data contracts**: Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.
- [ ] **CORE-02 - Define provenance and reproducibility**: Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.
- [ ] **CORE-03 - Establish scientific fixtures**: Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.
- [ ] **CORE-04 - Implement compatibility checks**: Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.
- [ ] **CORE-05 - Package contracts and examples**: Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [x] **CORE-01.1 - Specify complex spectral matrices**: Define frequency/channel axis order, complex cross-spectrum convention, units and sidedness. Test diagonal, correlated, complex Hermitian and invalid shape cases. Evidence: `tests/test_spectral_matrix.py`.
- [x] **CORE-01.2 - Define channel-basis transformations**: Use explicit linear maps and the conjugate transpose. Check identity, permutation, rank reduction and complex phase on tiny analytical fixtures. Evidence: `tests/test_spectral.py`; the small-matrix reference is implemented, not an instrument-specific validation.
- [ ] **CORE-02.1 - Define run and chunk manifests**: Record schema, input checksums, model versions, independent random streams, chunk ranges and precision. Test canonical serialization and missing/duplicate ranges.
- [ ] **CORE-03.1 - Establish spectral and sky fixture contracts**: Define PSD/CSD, sampled-signal and sky-map metadata, including frequency bins, time segments, coordinate frame and pixel ordering. Test incompatible metadata rejection.
- [ ] **CORE-04.1 - Exercise dependency compatibility**: Check independent consumer fixtures against minimum supported and candidate schema versions; reject unsupported versions without implicit physical conversions.

- CORE-03.1 / CORE-04.1 (partial): Added the optional pinned Rust
  streaming Welch reduction behind the same schema with reference
  comparisons, budget and cancellation checks. Sky contracts, complete
  version migration and end-to-end performance qualification remain open.

- CORE-03.1 (partial): Added complex independent/coherent covariance
  construction, masked coherence, and reproducible Gaussian Fourier
  and time-domain realizations with odd/even endpoint normalization.
  Sky map and large distributed generation contracts remain open.

- External artifact identity verification (published MD5, local SHA-256) is implemented; it does not qualify scientific content.

## Observation and spectral qualification checkpoints

- [x] Implement a single-segment, one-sided auto/cross periodogram with explicit strain, fractional-frequency, path-length, frequency and mechanical witness quantities. Direct DFT and discrete Parseval tests cover odd/even records and rectangular/periodic Hann windows (`tests/test_periodogram.py`).
- [ ] Extend the provenance schema to distinguish a theoretical covariance, a single periodogram and an averaged empirical CSD, including sampling, window, band, calibration and source identity. Validate round trips before using them as interchangeable inputs.
