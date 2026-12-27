# GW-Core

Scientific data contracts, units, conventions and reproducible metadata.

## Scope

Versioned data contracts for sampled time series, spectra, catalogues, parameter sets and run manifests.

## Development status

`SampleAxis` and `FrequencyAxis` validate sampling and frequency axes. These are unit-level contracts, not physical detector models. The small-matrix reference `project_covariance` computes W C W* for an explicitly supplied channel transformation, including complex cross spectra.

## Technology

Python. Linux is the target platform. Software releases are distributed through GitHub Releases and applicable Python and Conda package channels.

## Dependencies

No required GW package dependencies are planned.

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

- [Requirements](SPECIFICATIONS.md)
- [Architecture](ARCHITECTURE.md)
- [Development plan](DEV_PLAN.md)
- [Tasks](TODO.md)
- [Validation](docs/VALIDATION.md)
- [User workflows](docs/USER_EXPERIENCE.md)

## Licence

GPL-3.0-only. See [LICENSE](LICENSE).
