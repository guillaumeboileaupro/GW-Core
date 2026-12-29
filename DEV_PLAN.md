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

## Implementation sequence and acceptance

Own detector-neutral data and metadata contracts. The detector repositories own response and instrument-specific conventions; native repositories own accelerated implementations.

Start with contracts and independently runnable synthetic fixtures. Implement model families in isolation; integrate only compatible interfaces. Run scientific reference comparisons separately from software checks.

| Checkpoint | Parent | Work | Acceptance evidence |
| --- | --- | --- | --- |
| CORE-01.1 | CORE-01 | Specify complex spectral matrices | Define frequency/channel axis order, complex cross-spectrum convention, units and sidedness. Test diagonal, correlated, complex Hermitian and invalid shape cases. |
| CORE-01.2 | CORE-01 | Define channel-basis transformations | Use explicit linear maps and the conjugate transpose. Check identity, permutation, rank reduction and complex phase on tiny analytical fixtures. |
| CORE-02.1 | CORE-02 | Define run and chunk manifests | Record schema, input checksums, model versions, independent random streams, chunk ranges and precision. Test canonical serialization and missing/duplicate ranges. |
| CORE-03.1 | CORE-03 | Establish spectral and sky fixture contracts | Define PSD/CSD, sampled-signal and sky-map metadata, including frequency bins, time segments, coordinate frame and pixel ordering. Test incompatible metadata rejection. |
| CORE-04.1 | CORE-04 | Exercise dependency compatibility | Check independent consumer fixtures against minimum supported and candidate schema versions; reject unsupported versions without implicit physical conversions. |

Record the exact test command, input/model versions, expected quantities and tolerance rationale in the validation documentation. Mark a checkpoint complete only when its required evidence exists.

## Spectral provenance acceptance

CORE-02.2a wraps the unchanged v1 SpectralMatrix in a typed metadata
envelope, with deterministic metadata JSON. CORE-02.2b adds durable
value serialization and observation epoch/calibration identity; it must
not infer missing metadata on legacy values. CORE-03.3 must validate
window/overlap-induced dependence with controlled simulations before
independent counts may be used in inference. CORE-04.2 requires real
consumer tests across the mission packages, not just imports.

## Native production gate

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Keep shared axes, units, provenance and serialization in the language-neutral contract. Port spectral reduction, stochastic generation and FFT-facing numeric paths through GW-Rust/GW-CPP; do not make Python contracts mandatory for native callers.

1. Inventory validated reference kernels and boundary contracts.
2. Implement independent Rust production libraries and C++ scientific/GPU kernels by demonstrated need; expose safe PyO3/pybind11 adapters.
3. Compare against Python/reference physics using versioned constants, data, seeds and tolerances.
4. Measure parallel scaling, memory, deterministic CPU behavior and supported GPU/HPC execution through GW-Compute; preserve Linux-only qualification.

Python-only implementation is not production completion.

### CORE-SGWB-01 / CORE-SGWB-02

Implement a detector-neutral independent-mode spectrum sampler in
O(frequency_count * mode_count) memory without a dense covariance or
eigen-decomposition. Match the exact one-sided real-rFFT convention
already used by GaussianSpectrumSampler. Require explicit labels, units,
RNG and sample axis. Test exact, seeded coefficient and endpoint formulas
plus independent ensemble moments and zero-power modes. NumPy's compiled
random/FFT routines remain the seed/FFT interface, not the detector
production response; LISA-TDI owns native geometric sky projection.

### Shared sky and finite-window reference contracts

Use a detector-neutral, frame-labelled solid-angle quadrature with
immutable ordered arrays and explicit right-handed polarization
basis. Verify moments and the weight sum. The exact expected boxcar
periodogram reference is defined for independent interior latent
Fourier modes, not a general nonstationary process. Chunk observation
frequencies, retain positive and negative contributions, reject aliasing
and mismatched grids, and qualify against an independently evaluated
small direct DFT. LISA/ET own the detector response.

### CORE-SGWB-04: common independent sky driver adapter

Reuse the diagonal normalized Fourier sampler instead of introducing a new
random or FFT convention. Given total one-sided strain PSD and ordered sky
quadrature, generate each node and both independent polarizations with
weight w/(8*pi). Explicit SeedSequence root, namespace prefix, realization
and node ensure deterministic disjoint streams. Empty prefix supports
existing legacy LISA seed identity. Reject real endpoints with nonzero power,
invalid node/bin ordering and numeric budget excess. Compare exact seeded
coefficient oracle and empirical normalized cross/auto powers. This adapter
owns no detector projection, signal model or likelihood. Native detector
kernels consume its packed coefficients; NumPy compiled RNG/FFT remain
explicit host interfaces until common native random contract is qualified.
