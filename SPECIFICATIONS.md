# GW-Core - Requirements

## Purpose

Scientific data contracts, units, conventions and reproducible metadata.

## Deliverables

Versioned data contracts for sampled time series, spectra, catalogues, parameter sets and run manifests.

## Functional requirements

### CORE-01 - Specify data contracts

Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.

### CORE-02 - Define provenance and reproducibility

Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.

### CORE-03 - Establish scientific fixtures

Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.

### CORE-04 - Implement compatibility checks

Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.

### CORE-05 - Package contracts and examples

Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

## Quality requirements

- Inputs, units, conventions and supported parameter domains are documented.
- Invalid inputs fail explicitly rather than producing ambiguous results.
- Public interfaces, configuration schemas and release compatibility are tested.
- Numerical claims require reproducible reference calculations and documented tolerances.
- Performance evidence includes elapsed time, memory use, data size and numerical agreement.
- Linux releases include installation and direct-use examples.

## Operational acceptance

The [implementation sequence](DEV_PLAN.md#implementation-sequence-and-acceptance) defines concrete, independently testable checkpoints for the functional requirements. The [backlog](TODO.md#implementation-checkpoints) tracks the corresponding implementation status.
