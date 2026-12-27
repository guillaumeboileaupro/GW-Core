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

Python. CPU execution is the reference path when applicable. Accelerator and distributed execution are tested independently when implemented. Lightweight fixtures support independent development and avoid unnecessary runtime coupling.

## Versioning

- Independent semantic-versioned releases.
- Version constraints and schema compatibility tests before adding runtime dependencies.
- Native bindings are optional until their platform builds and numerical checks pass.
- No circular dependency between implementation packages.
