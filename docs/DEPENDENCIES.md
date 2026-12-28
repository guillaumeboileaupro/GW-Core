# Dependency contracts

No planned required GW package dependencies.

Each integration records the compatible release and shared schema version in its manifest. Package dependency constraints are added only after the referenced artifacts and their interfaces are available. Optional GPU, scheduler, model and framework adapters do not prevent basic independent installation.

The optional `spectral` extra requires NumPy >=1.26,<3. The baseline
reference contracts remain standard-library-only. The spectral regression
suite pins NumPy and SciPy in `requirements-test.txt`; SciPy is a test
reference, not a runtime dependency.
