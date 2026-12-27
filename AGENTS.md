# GW-Core - Development guide

## Scope

Scientific data contracts, units, conventions and reproducible metadata.

## Ownership and interface boundaries

Own detector-neutral data and metadata contracts. The detector repositories own response and instrument-specific conventions; native repositories own accelerated implementations.

## Working on this repository

- Keep domain responsibilities and interface contracts explicit.
- Maintain documented units, parameter conventions, error handling and validation fixtures.
- Add tests for changed behavior and boundary conditions.
- For numerical changes, record reference comparisons and tolerances.
- For optimization changes, compare elapsed time, peak memory and numerical agreement.
- Keep dependency releases and contracts compatible with their documented versions.

## Development sequence

1. Select a task and checkpoint in [TODO.md](TODO.md); read its acceptance criteria in [DEV_PLAN.md](DEV_PLAN.md).
2. Define input/output contracts, units, supported domain, failure states and the smallest independent fixture before implementing behavior.
3. Keep optional backends independently installable. Compare scientifically meaningful outputs using an independently justified tolerance; record runtime and peak memory for performance changes.
4. Extend tests for normal, boundary and invalid cases. Distinguish contract fixtures from physical reference results. Update the matching task only when evidence exists.

## Domain priorities

- CORE-01.1: Specify complex spectral matrices.
- CORE-01.2: Define channel-basis transformations.
- CORE-02.1: Define run and chunk manifests.
- CORE-03.1: Establish spectral and sky fixture contracts.
- CORE-04.1: Exercise dependency compatibility.

## Checks

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

See [requirements](SPECIFICATIONS.md), [architecture](ARCHITECTURE.md) and [validation](docs/VALIDATION.md).
