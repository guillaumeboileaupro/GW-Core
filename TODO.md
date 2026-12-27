# GW-Core - Backlog

- [ ] **CORE-01 - Specify data contracts**: Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.
- [ ] **CORE-02 - Define provenance and reproducibility**: Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.
- [ ] **CORE-03 - Establish scientific fixtures**: Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.
- [ ] **CORE-04 - Implement compatibility checks**: Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.
- [ ] **CORE-05 - Package contracts and examples**: Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.
