# GW-Core - Development plan

## 1. CORE-01 - Specify data contracts

Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 2. CORE-02 - Define provenance and reproducibility

Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 3. CORE-03 - Establish scientific fixtures

Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 4. CORE-04 - Implement compatibility checks

Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## 5. CORE-05 - Package contracts and examples

Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

**Deliverable:** implementation, documented interface, reproducible tests and validation evidence for this capability.

**Completion:** unit and integration checks pass; any applicable numerical accuracy and resource measurements are recorded.

## Release sequence

1. Qualify the initial interface and independent synthetic fixtures.
2. Implement the domain-specific functionality and compare against documented references.
3. Integrate compatible dependency releases with contract tests.
4. Qualify Linux distribution artifacts and document limitations.
