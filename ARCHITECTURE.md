# GW-Core - Architecture

## Responsibilities

Scientific data contracts, units, conventions and reproducible metadata.

Versioned data contracts for sampled time series, spectra, catalogues, parameter sets and run manifests.

## Component boundary

Own detector-neutral data and metadata contracts. The detector repositories own response and instrument-specific conventions; native repositories own accelerated implementations.

The scientific or technical implementation owns its domain contracts and exposes tested interfaces. Data formats may vary by workload but shared schema versions, units, axes and provenance remain explicit. Native implementations use stable data interfaces and are independently validated. Release dependencies are versioned only when compatible artifacts exist; the initial integration contracts do not imply that dependencies have already been released.

## Dependencies

No required GW package dependencies are planned.

```mermaid
flowchart TD
  USER[User workflow] --> API[Public or local interface]
  API --> IMPL[GW-Core implementation]
  IMPL --> OUT[GW-Core results and diagnostics]


```

## Execution

Rust-first production on Linux; independent C++20 scientific and CUDA/ROCm backends where justified. Python is a reference, notebook/CLI interface or framework-specific adapter, not the sole production engine. PyO3 binds Rust and pybind11 binds C++; common versioned data contracts, parallel CPU and distributed Slurm/HTCondor task design are required from the start. No unconditional CUDA dependency or silent backend fallback.

Keep shared axes, units, provenance and serialization in the language-neutral contract. Port spectral reduction, stochastic generation and FFT-facing numeric paths through GW-Rust/GW-CPP; do not make Python contracts mandatory for native callers.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.


## Shared physical constants

Consume [GW-Constants](https://github.com/guillaumeboileaupro/GW-Constants) at a pinned compatible catalog version when physical or detector reference values are needed. Do not introduce local duplicates. Keep explicit model parameters, actual orbits, and historical reproduction fixtures distinct from the universal catalog.

### Independent stochastic modes

The independent diagonal PSD sampler is a detector-neutral interface to
compiled NumPy random/FFT routines. It stores O(frequency_count * channels)
PSD and scale arrays rather than the dense spectral covariance. The
caller owns the RNG stream hierarchy and physical weights. A detector
adapter owns projection, geometry, observation support and provenance;
latent strain must not be mislabeled as detector fractional frequency.
