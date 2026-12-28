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

### Complex spectra and sampled data

Install the optional NumPy backend with `pip install '.[spectral]'` from this repository.

```python
import numpy as np
from gw_core.contracts import SampleAxis
from gw_core.spectral_matrix import welch_matrix

samples = np.random.default_rng(42).normal(size=(1024, 2))
estimate = welch_matrix(
    samples, SampleAxis(16.0, len(samples)), ("x", "y"), "strain",
    segment_samples=256, overlap_samples=128,
)
print(estimate.spectrum.values.shape)  # (129, 2, 2)
```

All channels must share a calibration convention and declared amplitude unit.
The complex matrix uses S_ij = E[X_i X_j*] and one-sided density per Hz.
See [validation](docs/VALIDATION.md) for normalization, tolerances and limitations.

### Optional native Welch backend

For Linux CPython 3.12, install the pinned development extension:

```bash
python -m pip install -r requirements-native.txt -e ".[native]"
```

`gw_core.native_welch.welch_matrix_native` preserves the same one-sided
spectral contract, window normalization and bin conventions as
`welch_matrix`. Specify the numeric working-byte budget, coefficient
batch size and worker count. NumPy performs each FFT and the Rust
extension reduces the ordered batches. The native path is opt-in;
the reference API remains unchanged.

### Correlated noise realizations

`gw_core.stochastic` constructs positive-semidefinite complex spectra
from independent powers and coherent driver ASDs. Its
`GaussianSpectrumSampler` generates real periodic stationary Gaussian
time series on an explicit rFFT grid with reproducible random streams,
including odd/even frequency boundary normalization. See [validation](docs/VALIDATION.md)
for conventions and numerical limits.

The `spectral_provenance` module provides explicit kind, observable,
analysis band, calibration/source identity and sampling/window metadata
for the existing one-sided spectral matrix contract. Canonical metadata
JSON is supported separately from spectral values. See
[validation](docs/VALIDATION.md#metadata-envelope).
