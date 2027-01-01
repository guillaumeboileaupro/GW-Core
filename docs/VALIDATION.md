# Validation

`SampleAxis` and `FrequencyAxis` validate sampling and frequency axes. These are unit-level contracts, not physical detector models.

| Qualification | Evidence |
| --- | --- |
| Contract tests | Valid and invalid inputs, units, dimensions and schema compatibility. |
| Numerical checks | Explicit reference equations or calculations, independent fixtures and tolerances. |
| Integration | Versioned dependencies and reproducible end-to-end examples. |
| Performance | Input size, CPU/GPU model, wall time, peak memory, precision and scaling. |
| Release | Linux installation, artifact integrity and documented limitations. |

## Domain-specific checks

- CORE-01: Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.
- CORE-02: Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.
- CORE-03: Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.
- CORE-04: Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.
- CORE-05: Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

Scientific results and performance targets are not established by documentation or contract tests alone.

## Small-matrix reference

`gw_core.spectral.project_covariance` implements the linear map W C W* for one frequency bin. Seven unit tests cover identity, permutation, complex phase, rank reduction, diagonal covariance, invalid dimensions, nonfinite values, overflow and small numerical scales. Run `PYTHONPATH=src python3 -m unittest discover -s tests -v`. The routine is intended for small analytical fixtures; it does not certify positive semidefiniteness, instrument response, spectral normalization or hardware performance.

## Complex spectral density contract and Welch estimate

- CORE-01.1: `SpectralMatrix` defines schema 1, shape (frequency, channel, channel), unique ordered channel names, common amplitude unit and one-sided spectral density per Hz. Convention: S_ij = E[X_i X_j*]. Validation uses relative bin-local Hermiticity and positive-semidefiniteness tolerance 1e-12; no eigenvalue clipping or unit conversion is performed.
- CORE-03.1 (partial): `welch_matrix` accepts real sampled channels, explicit Hz sampling, periodic Hann or rectangular windows, optional segment-mean removal and segment overlap. It records segment count and discarded samples, not independent degrees of freedom.
- Independent fixtures: Parseval for odd/even lengths, DC/Nyquist weights, complex phase, rank-deficient and subnormal covariances. Cross-spectra are compared against SciPy 1.17.0 with reversed input order because SciPy conjugates its first argument. Relative tolerance 1e-12 and absolute tolerance 1e-15 apply to normalized fixtures; tiny physical spectra use scale-relative comparison.
- Local test stack: NumPy 2.3.5, SciPy 1.17.0. Install `requirements-test.txt` and `.[spectral]`, then run `python -m unittest discover -s tests -v`.
- This is a CPU numerical reference using NumPy FFT and sequential segment accumulation. Distributed streaming, native backend qualification, mixed units, sky maps and effective degrees of freedom remain separate work.

## Optional streaming native Welch integration (CORE-03.1 / CORE-04.1, partial)

The NumPy reference and native adapter share input validation,
window normalization, FFT coefficient generation and one-sided DC,
Nyquist and interior-bin weighting. The native backend passes bounded
batches of serialized little-endian complex128 coefficients to
GW-Rust's compensated deterministic reducer. It returns the same
frequency/channel metadata and validated complex spectral schema.
It does not replace the FFT or imply independent overlapping segments.

The explicit adapter budget covers native numeric state, output and
two coefficient-batch buffers for serialization. Input samples,
single-segment FFT/detrend temporaries, FFT workspace, final schema
validation, allocator overhead and OS thread stacks are excluded.
The bytes conversion copies data; no full coefficient cube is
retained and no zero-copy claim is made. Neither the budget nor the
benchmark constitutes a process-level memory limit.

Integration tests compare odd/even Hann and boxcar estimates, DC and
Nyquist normalization, physical-scale PSDs and cross-spectrum phase
against the existing NumPy implementation and independent SciPy
references (relative tolerance 1e-12; absolute tolerance 1e-15 for
normalized fixtures, 1e-55 for physical-scale fixtures). Chunk and
worker variations must agree bit for bit within one configuration.
Budget rejection and cancellation are also tested. The native CI
installs the pinned binding on Linux CPython 3.12; base CI remains
independent. The separate-process benchmark records CPU wall time and
peak RSS on the same deterministic input with the reference and native
paths. GPU, distributed FFT, zero-copy NumPy integration, sky
contracts and full dependency-version qualification remain open.

Integration run 52345899984 successfully built and imported the pinned
extension and passed all 21 tests (including the four native tests).
The independent benchmark used 32768 samples, six channels, 256-sample
segments, 128-sample overlap and 255 periodograms with eight-segment
native batches. One logical CPU was visible to the CI runner
(`nproc=1`); the CPU model was not captured in this run.

| Backend | Requested workers | Welch wall time (s) | Process peak RSS (KiB) | Integrated trace |
| --- | ---: | ---: | ---: | ---: |
| NumPy | 1 | 0.013766 | 50240 | 5.984272815091497 |
| Native | 1 | 0.010617 | 50828 | 5.984272815091498 |
| Native | 4 | 0.012960 | 50900 | 5.984272815091498 |

The timings are individual runs including FFT and final contract
validation, but excluding sample generation. Peak RSS includes the
Python interpreter, imports and samples. The native one-worker path
is faster on this small fixture, with slightly higher measured RSS.
Four requested workers do not imply four available CPUs, and this
run cannot establish a multicore speedup or a general performance
advantage. Multi-core measurements, repeated trials, larger spectra
and direct array borrowing remain necessary.

## Complex covariance modes and Gaussian spectral realizations (CORE-03.1, partial)

The detector-neutral constructor `covariance_from_modes` forms
C(f)=diag(P_independent(f))+B(f) B(f)^H. Mode columns are independent
normalized drivers with complex output ASD coefficients. It supports
unequal powers, frequency-dependent phase, multiple coherent drivers
and zero modes without arbitrary entry-wise correlations. The returned
matrix uses the existing one-sided spectral schema. Complex coherency
is C_ij/sqrt(C_ii C_jj); its squared magnitude is coherence. Zero-auto
entries have an explicit validity mask and NaN coherency.

`GaussianSpectrumSampler` requires the exact rFFT frequency grid
(with 1e-12 relative grid tolerance, no resampling). It factorizes the
validated covariance at each frequency, with normalized Hermitian
eigendecomposition to handle very small physical PSDs. Only
roundoff-scale negative eigenvalues within the schema tolerance are
clipped and their count is reported. The DC and even-length Nyquist
covariances must be real. For raw rFFT F, E[F F^H]=fs*N*C/g, where
g=2 for interior bins and g=1 at DC and even-N Nyquist. Interior
complex normal draws have unit mean squared magnitude; endpoints are
real Gaussian draws. The inverse real FFT returns sample/channel
arrays for a finite periodic stationary model.

Six tests cover independent/complex coherent modes, undefined
coherence, invalid inputs, odd/even endpoint normalization,
rank-deficient subnormal PSD, independent seeded streams and
the common rectangular-window Welch contract. For each odd/even
fixture, 1600 independent realizations are compared with the
input covariance at absolute tolerance 0.19e-42; the largest
boundary auto standard error is sqrt(2/1600)*2e-42. The direct
single-realization CSD comparison uses 1e-12 relative and 1e-55
absolute tolerance. These are software/numerical fixtures, not a
physical environmental noise simulation. The sampler retains a full
frequency-channel factorization; large distributed/nonstationary
generation and sky contracts remain separate work.

## Metadata envelope

`spectral_provenance.py` separates theoretical covariance, single
periodogram and genuine multi-segment Welch estimates. The five tests
in `tests/test_spectral_provenance.py` verify canonical metadata JSON,
observable/band and exact estimator grid, overlap/tail consistency,
source checksum format and rejection of mismatched/unknown metadata.
Checksums identify inputs supplied by the caller; this envelope does
not verify the bytes or qualify calibration physics. No PSD value
serialization, independent-bin count or effective DOF is implied.

### Independent proper-complex likelihood admission

`gw_core.complex_likelihood.IndependentComplexObservation` requires a
provenance-bearing empirical record, explicitly qualified calibration and
observable, and an external evidence identifier for independent proper-complex
stationary coefficients with the same covariance per bin. It admits only
nonoverlapping rectangular, undetrended records with an interior FFT band
(odd-length highest bin is complex). It rejects mismatched ordered channel labels,
frequency grids, observable, band and calibration in theoretical records.
Nonoverlap alone does not establish independence; no effective DOF is inferred
for windowed or correlated records.

Native evaluation delegates to GW-Rust at 1c4c61a; the low-level NumPy-to-Rust
adapter is also available for controlled independent Fourier simulations. No
silent Python fallback or model jitter. Tests compare all grid points with
independent NumPy determinant/solve, scalar path and worker invariance; the
budget covers packed numerical buffers and returned output, not caller-owned
arrays, amplitude lists or thread stacks. Whole-observation memory and model
provenance/calibration qualification are separate tasks.

### Independent latent Fourier drivers

IndependentSpectrumSampler is the diagonal specialization of the
one-sided real FFT contract. For each interior bin and independent
channel, draw real and imaginary standard normals independently and
multiply by sqrt(fs*N*S/4); at DC and even-length Nyquist the real
standard deviation is sqrt(fs*N*S), imaginary exactly zero. The public
contract supplies sample axis, labels, unit and PSD, with no dense
covariance or hidden seed. Tests use an independently constructed
coefficient oracle, odd/even record lengths, irFFT/rFFT round trip and
4096 independent draws at physical strain PSD scales. This is a
stationary periodic latent realization, not a detector observation.

### Conditional Welch second-moment contract

For normalized real iid Gaussian Fourier coefficients z_(s,k), Isserlis'
theorem gives Cov(|z_(s,k)|^2, |z_(t,l)|^2) = |E[z_(s,k) z*_(t,l)]|^2 +
|E[z_(s,k) z_(t,l)]|^2. The finite average over all K^2 segment pairs
is evaluated by GW-Rust using overlapping window-product DFT powers at
frequency difference and sum. In relative powers the one-sided PSD
normalization cancels. The API requires explicit white Gaussian assumptions
and undetrended sampling metadata, and includes DC and even Nyquist
in moment diagnostics. These bins are still invalid for the independent
proper-complex observation gate.

Equivalent chi-square DOF are 2/Var(P/E P); off-diagonal covariance is
not erased. No distribution or independent sample count is implied by
matching two moments. The separate seeded qualification program compares
the exact native result against 32 independent Monte Carlo batches (512
records each) for boxcar and periodic Hann, zero and nonzero overlap,
odd/even FFT length. It compares all selected covariance entries and
normalized means using six independent-batch standard errors, and reports
both predicted and measured DOF/correlations. Colored noise, nonstationarity,
detrending, complex CSD distribution and approximate likelihood remain
unqualified.

Evidence: [native CI 52484590057](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52484590057), all 44 tests passed, including dense DFT coefficient matrix and exact native moment oracle. Five independent cases, 16,384 realizations each, eight segments per realization. Max covariance discrepancy 2.215 batch standard errors; max normalized mean discrepancy 1.784. Parent CORE-03.3 remains open for colored/nonstationary signals, detrended estimates, full complex CSD likelihood and approximation qualification.

Selected interior bin 7 and adjacent bins 7/8:

| NFFT | overlap | window | predicted DOF | measured DOF | predicted adj. corr | measured adj. corr |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 32 | 0 | boxcar | 16.0000 | 15.8936 | 0.00000 | 0.00089 |
| 32 | 16 | boxcar | 11.1304 | 10.9962 | 0.12494 | 0.11953 |
| 32 | 0 | hann | 16.0000 | 16.0218 | 0.44444 | 0.44886 |
| 32 | 16 | hann | 15.2583 | 15.0873 | 0.45724 | 0.46592 |
| 33 | 24 | hann | 9.6052 | 9.3936 | 0.48576 | 0.48612 |

Full empirical qualification runtime 0.229 s; whole process peak RSS 47,120 KiB. These bounded timings include the simulation and Python; they are not Rust-only scaling evidence. Near DC/even Nyquist or odd highest bins the pseudo-covariance changes the diagonal moments, so no bin-independent effective likelihood is defined.

The [independent driver CI 52483491835](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52483491835)
passed, and the [LISA-TDI SGWB pilot 52485596963](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596963)
used the pinned driver for physically independent sky draws. The exact
frozen-grid empirical CSD RMS error normalized by auto powers was
0.06314 for 256 realizations; paired moving/frozen CSD RMS difference
0.000908 over 48 realizations on one short segment. See LISA-TDI's
stochastic sky validation for the full scope and limitations.

### Shared sky and window expectation

SkyQuadrature preserves frame-labelled right-handed ordered directions
and solid-angle weights. The total-strain fraction per polarization
is w/(8*pi). Tests verify first and second angular moments, 4*pi
normalization, hashes and invalid orientation. The finite-window reference
uses both signs of the latent frequency and the exact rectangular DFT
window, with the one-sided observation endpoint convention. Direct DFT
fixtures use complex channel factors and odd/even observation lengths;
the full matching-grid case recovers the original CSD. No likelihood
independence claim is implied by a theoretical expectation.


### Exact finite stationary colored real Fourier observation

For a single real zero-mean stationary Gaussian sample record of length L,
the caller supplies every lag r(0),...,r(L-1) in observable squared, not a
periodic PSD interpolation. GW-Rust validates finite positive Toeplitz
innovations and projects the Toeplitz operator R into the selected independent
real/imaginary coordinate layout: C = A R A^T. The operator A applies the
explicit window normalization, segment overlap, mean detrending if requested,
and one-sided FFT bin selection with real DC and even Nyquist coordinates.
Finite-lag covariance retains cross-segment correlations even without overlap.
The normalized joint negative log density is
0.5 * (D log(2 pi) + log det C + z^T C^-1 z).
Numerically singular or redundant coordinate selections reject; no jitter,
pseudoinverse, hidden demeaning, PSD extrapolation or independence assumption.
Model and observation adapters bind sampling, observable, channel, calibration
and externally established stationarity/Gaussianity identifiers, and hash the
used record or lag vector. PSD second moments follow from Isserlis' theorem
on the full real coordinate covariance, not a likelihood for averaged power.

The native code is pinned to GW-Rust 961864ff7bc706fe7c910212f23cb99332142843. Independent dense matrix and
NumPy solve tests use both physical strain scales and odd/even sampling,
with the white moment limiting case and invalid covariance checks.
The qualification script uses two independent stationary AR(1) fixtures,
32 batches of 512 independently initialized records per case. It compares all
selected real covariance entries, relative Welch mean and covariance to the
analytic results, using a fixed six-batch-standard-error tolerance. It reports
maximum intersegment correlation and the analytic expected negative log-density
loss from dropping off-segment covariance blocks (Gaussian KL divergence).
These are controlled numerical fixtures, not a detector-specific qualification.
The native path avoids allocating a dense sample Toeplitz matrix but retains
quadratic selected-coordinate storage and cubic dense Cholesky cost. Explicit
numerical work and memory limits do not include the Python process overhead.
Multichannel, nonstationary, distributed, and averaged-complex-CSD likelihoods
remain open; the parent CORE-03.3 is not complete.

Evidence: [native CI 52525240844](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52525240844) passed all 48 tests, including projection/likelihood, white-noise limit and singularity rejection. The independent AR(1) experiments used 16,384 records each (32 batches); maximum coefficient covariance discrepancy 3.151 batch standard errors, maximum relative mean discrepancy 0.832, maximum relative power covariance discrepancy 1.560. The parent CORE-03.3 remains open for nonstationary and multichannel models, averaged CSD probability densities and scaling.

| AR(1) rho | window | overlap | mean detrend | max coefficient covariance SE | max relative power covariance SE | max abs intersegment corr | segment-independent expected NLL loss (nats) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 0.85 | rectangular | 0 | no | 3.151 | 0.747 | 0.181 | 0.156 |
| -0.70 | Hann | 8 | yes | 2.652 | 1.559 | 0.281 | 0.711 |

Both fixtures use NFFT=16, three segments, selected interior bins 1, 3 and 5, and 18 real coordinates. Total qualification script runtime 0.053 s, whole-process peak RSS 45,896 KiB, not a representative-scale solver benchmark.


### Finite multichannel stationary Gaussian Fourier observation

All ordered channels share one physical observable and sample axis. Each
channel has its own explicit calibration ID. The complete finite lag tensor
is R[h,i,j] = E[x_i(t) x_j(t+h)], h=0,...,L-1, with R[-h]=R[h]^T.
Only zero lag is symmetric. The input lag tensor is not a periodic CSD or
an implicitly reconstructed correlation function. The native operator uses
interleaved samples (time, channel) and output (segment, channel, bin,
real/imaginary component). It retains cross-lag orientation, including the
phase of E[X_i X_j*] under the negative-exponent FFT convention.

The native model requires strictly positive finite sample covariance. It
validates the full block-Toeplitz correlation model by dense Cholesky,
accessing lag blocks without duplicating a dense sample matrix. The
projected covariance uses block-Toeplitz segment structure; selected
coordinate redundancy is allowed in covariance output but not in the NLL.
The NLL equilibrates each coordinate by its own standard deviation and
restores its physical log-determinant term. There is no implicit jitter or
pseudoinverse. All numerical buffers and conservative work bounds are
checked; the Python process and caller-owned data are outside these bounds.
A positive semidefinite but singular finite sample model is not admitted.
Validation is quadratic in sample-channel storage and cubic in that count;
selected-coordinate Cholesky also has cubic cost. Structured solvers,
large-scale production qualification, nonstationarity and full averaged CSD
distributions remain open.

Pinned GW-Rust a93c7ae3ba988430fea601a814bbf14a401f3218. Tests use independent dense oriented-lag projections,
odd/even sampling, exact delay phase, scalar limit, channel reorderings,
physical scales spanning seven orders of amplitude and normalized absolute
Gaussian density. Independent simulation uses two delayed latent AR(1)
fixtures, 32 batches of 512 independently initialized records each, with
three channels, three segments, NFFT=12 and bins 1,3,5. Compare normalized
coefficient covariance entries and Mahalanobis squared mean/variance to their
Gaussian values, with a preselected six-batch-standard-error limit. Report
expected Gaussian KL loss from dropping cross-channel covariance. These
synthetic fixtures do not establish detector-specific LISA or ET calibration.

Evidence: [native CI 52542328482](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52542328482) passed all 55 tests. Two independent 16,384-record stationary delayed latent AR(1) experiments (32,768 total), each with 54 real selected coordinates: maximum covariance discrepancy 3.986 batch standard errors, maximum Mahalanobis mean discrepancy 0.955, maximum variance discrepancy 1.373. The exact phase test verifies the sign of the complex cross-spectrum for a positive one-sample delay. Parent CORE-03.3 remains open for nonstationary and averaged-CSD likelihoods and scalable solvers.

| AR(1) rho | window | overlap | detrend | max covariance SE | Mahalanobis mean (expected 54) | Mahalanobis variance (expected 108) | max abs cross-channel corr | channel independence expected NLL loss (nats) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.65 | rectangular | 0 | no | 3.786 | 53.928 | 106.693 | 0.576 | 4.057 |
| -0.5 | Hann | 6 | yes | 3.985 | 54.051 | 108.017 | 0.527 | 3.920 |

Total simulation qualification runtime 0.205 s; whole-process peak RSS
50,240 KiB. These are small synthetic end-to-end measurements, not
large-scale native performance benchmarks. The expected NLL loss is the
Gaussian KL divergence between the full covariance and a model retaining
only within-channel blocks, not an empirical detector statistic.


### Structured finite block-Toeplitz Gaussian innovations

For a repeated window and stationary multichannel sample model, the
selected real Fourier coefficient sequence z_s has an oriented covariance
B[h] = E[z_s z_(s+h)^T]. Negative lags are B[-h]=B[h]^T; only B[0]
is symmetric. The compact model stores K blocks of shape q-by-q rather
than a (K*q)-by-(K*q) covariance. The physical observation, lag hash,
ordered channels, calibration and stationarity assumption are unchanged.
The dense API remains available, expanding the same validated blocks;
there is no implicit fallback from the compact likelihood.

GW-Rust 6078588e8bc5074c3790b234a8244a9e6e90ff20 replaces the full sample admission factor
with forward and backward prediction residual recursions. For order m,
let F and G be the previous forward and backward innovation covariances,
and Delta the oriented cross-covariance of their residuals. The gains
are Delta G^-1 and Delta^T F^-1, evaluated by triangular solves; the
updated F and G are the corresponding Schur complements. The code
checks both innovation factors for resolved positive pivots and checks
reciprocity of independently evaluated directed residuals. Each component
is scaled by its zero-lag standard deviation, restoring the physical
log-determinant. The exact finite Gaussian log density sums conditional
log determinants and whitened prediction residual quadratic forms. It
rejects singular or numerically unresolved models. There is no periodic
extension, ignored cross-lag, inverse, jitter, or approximate CSD density.

For fixed block width q and K blocks, the recurrence uses O(K*q^2)
working storage and O(K^2*q^3) arithmetic rather than dense O(K^2*q^2)
storage and O(K^3*q^3) arithmetic. The sample covariance admission uses
the same recurrence with the time sample count and channel width.
Projection still evaluates the finite-window lag operator; its work,
packed copies and output are explicitly budgeted. The structured path
remains quadratic in the record length and requires stricter numerical
qualification near singularity. Independent dense numerical checks,
physical-scale and phase checks, invalid/overlap-induced redundancy and
an explicit 100,000-byte discriminating budget are exercised in CI.

The controlled benchmark compares both end-to-end model construction
and NLL on identical delayed stationary three-channel AR(1) realizations
and lag hashes, 16/64/128 segments, NFFT=8, bins 1 and 3, 12 real rows
per segment. Separate processes report peak RSS and timings; the measured
NLL discrepancy must be below 5e-9 per coordinate. These are bounded
synthetic records, not representative long LISA/ET observations or GPU
performance. Nonstationary and faster-than-quadratic solvers remain open.

Evidence: [GW-Rust CI 52571519383](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52571519383) passed 26 Rust tests, one doctest and 18 PyO3 tests. [GW-Core CI 52572117214](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52572117214) passed all 59 tests and the independent dense projection/solve benchmarks. At 128 segments and 1,536 real coordinates, compact covariance storage was 147,456 vs 18,874,368 bytes (128x), native likelihood path 0.046019 vs 0.965528 s (21.0x), full-process peak RSS 46,500 vs 101,184 KiB, and absolute NLL discrepancy 2.474e-10. The full model-build plus NLL comparison was 0.156112 vs 1.101468 s. These are bounded synthetic stationary benchmarks, not qualified instrument-scale performance. Subquadratic solvers, numerical stability on near-singular long records, nonstationarity and GPU/parallel scaling remain open.

| Segments | Coordinates | Dense build (s) | Compact build (s) | Dense NLL (s) | Structured NLL (s) | Dense RSS (KiB) | Structured RSS (KiB) | Absolute NLL delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 192 | 0.001347 | 0.001051 | 0.001446 | 0.000754 | 46,564 | 45,904 | 5.457e-12 |
| 64 | 768 | 0.020805 | 0.015187 | 0.094391 | 0.011577 | 59,536 | 46,156 | 2.910e-11 |
| 128 | 1536 | 0.135940 | 0.110093 | 0.965528 | 0.046019 | 101,184 | 46,500 | 2.474e-10 |

Dense and structured model construction both use the new sample-lag
innovations admission; their difference is compact storage vs dense
expansion. The reported NLL timings compare the PyO3 calls (including
packing/decoding where applicable). RSS includes the entire Python
process. Both paths use identical sample and lag hashes. Single-run
wall times are indicative, not a statistical performance distribution.

### Common independent sky sampler

`gw_core.sky_stochastic.IndependentSkySampler` reuses the total one-sided
strain convention, independent diagonal Fourier sampler and shared
quadrature fractions. Each node has a deterministic PCG64 stream
SeedSequence(root, spawn_prefix + (realization_id,node)). An empty
prefix preserves the original two-key hierarchy; use explicitly distinct
nonempty component prefixes for mixtures. Both polarizations are
independent within a node; no projected detector covariance is sampled.
DC and even-length Nyquist must have zero strain power.
The header records frame, ordered sky/PSD hashes, axes and RNG version.

Known numeric grid/template/per-node scratch has a conservative
160 bytes per rFFT bin admission limit (excluding caller arrays,
Python objects and backend workspace); the selected coefficient cube
and one packed copy are bounded at 64 bytes per selected bin/node.
The exact seeded oracle and 1024 independent realization ensemble test
cover unequal quadrature weights, normalized auto/cross powers, zero
bins, odd/even sampling and separate namespaces. This contract does not
qualify detector response, scientific sky convergence or inference.

Evidence: [CI 52574034768](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52574034768) passed on commit `4ca92b53c868c7725cd07b92193c0baf3e796cc1`. Native CI 52574034768 passed all 62 tests including three independent sky sampler tests. The 1,024-realization auto/cross checks and exact odd/even coefficient oracle passed. This is the compiled NumPy RNG adapter contract, not native FFT or detector qualification.


### Finite time-varying linear response with stationary latent drivers

Output observations are zero-mean real Gaussian, without a stationarity
assumption on the observable. The output contract binds sample rate,
segment/window/detrend geometry, exact first sample index on an explicit
external time-grid identity, ordered calibrated channels and physical
observable. The model separately identifies ordered stationary Gaussian
latent channels, common latent observable, response ID, and increasing
nonnegative integer tap delays. The time-grid identity is external
provenance, not an automatic ephemeris or time-system conversion.

For delays d_j, M=max(d_j), H[t,j,o,a] has output/latent amplitude units.
The causal operator is y[t,o]=sum_(j,a) H[t,j,o,a] x[t+M-d_j,a]. The
latent sample record starts M samples before the used output prefix,
with exactly L+M samples and complete finite directed lag matrices
R[h,a,b]=E[x_a(t)x_b(t+h)], R[-h]=R[h]^T. No periodic extension,
implicit padding or fabricated discarded tail. Native application returns
only the used output prefix. The model records SHA-256 of both packed
response and latent lag tensor. Observation records can be evaluated
against different latent model hypotheses on the same physical time grid.

GW-Rust 839a1a9522ae454f589e27533371aae6c270222f validates the full finite latent covariance with structured
innovations and composes the exact windowed real Fourier operator A with
sampled response H. The coefficient covariance is (A H) R (A H)^T. Local
rows of A H have finite support (NFFT + M) per segment; no dense global
H or full latent temporal covariance is formed. Cross-segment covariance
is evaluated for each distinct segment pair, not reused by stationary
lag. The full selected coefficient covariance is generally dense. The
existing real Gaussian NLL uses scale-equilibrated Cholesky; unresolved
positive pivots or redundant output coordinates reject. Native numerical
work/byte budgets include projected local rows and dense selected output;
Python process overhead and caller-owned data are not included.

Independent dense fixtures compare the causal output, exact projected
covariance and fully normalized joint NLL at physical strain scales,
odd/even sampling and endpoints, window/detrend, exact prehistory,
stationary identity limit and invalid/singular input. The deterministic
Monte Carlo qualification uses two independently initialized synthetic
stationary delayed-latent AR(1) models and time-varying real tap weights,
32 batches of 512 records each. All entries of the normalized covariance,
Mahalanobis mean/variance and measured log-density loss of a midpoint
frozen response are compared with the analytic expectation using a
preselected six-batch-standard-error tolerance. The mean log-density
loss is the Gaussian KL divergence, not a physical detector statistic.

This is a finite integer-grid tap response contract, not an ephemeris,
fractional-delay interpolation algorithm, LISA TDI response, ET antenna
or proof that arbitrary time-varying noise is stationary latent noise.
Physical response assembly, interpolation/aliasing qualification and
long-record nonstationary solver development remain open.

Evidence: [native CI 52596297880](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52596297880) passed all 66 tests and the prior stationary regression suite. Two independent 16,384-record experiments (32,768 total), each with 36 selected real coordinates, had maximum normalized covariance discrepancy 4.761 independent-batch standard errors, maximum Mahalanobis mean discrepancy 0.321 and variance discrepancy 1.295. Midpoint-frozen response expected/measured mean NLL loss was 5.979/5.968 nats (positive rho, boxcar) and 11.276/11.321 nats (negative rho, overlapping Hann); both within one independent-batch standard error. These are bounded synthetic fixtures, not a measured LISA/ET bias. Nonstationary solver scaling and physical response assembly remain open.

| AR(1) rho | window | overlap | detrend | max covariance SE | Mahalanobis mean (expected 36) | Mahalanobis variance (expected 72) | frozen response expected NLL loss (nats) | measured loss (nats) |
| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0.65 | rectangular | 0 | no | 4.761 | 36.021 | 73.104 | 5.979 | 5.968 |
| -0.5 | Hann | 6 | yes | 3.475 | 35.982 | 72.237 | 11.276 | 11.321 |

Both experiments use NFFT=12, three segments, two output channels,
bins 1,3,5, two latent channels and tap delays 0 and 2 samples. The
frozen model uses the same latent covariance and response at the midpoint
of the used output record. The simulation runtime was 0.287 s and
whole-process peak RSS 49,348 KiB; these include Python simulation and are
not representative detector-scale benchmarks. The likelihood retains
cross-segment covariance in both models, isolating the response freeze
rather than also changing independence assumptions.


### Explicit centered-stencil support

The sampled response contract retains nonnegative encoded delays d_j and
adds an explicit lookahead P, default zero. Their physical signed delay is
d_j-P. For M=max(d_j), the latent grid starts M-P samples before the
first observed output index and ends P samples after the used output
prefix (exclusive stop). Exactly L+M latent samples and complete finite
lags are required; the unchanged kernel indexing x[t+M-d_j] now refers
to the correct physical grid. This represents centered numerical
fractional-delay stencils without moving the observation epoch, inserting
padding, imposing a periodic boundary or pretending all numerical taps
are causal. Model provenance retains P and the signed physical delays.
The zero-lookahead causal interface is backward compatible. Tests compare
known future/present/past taps and the finite covariance to independent
sample and dense operator oracles. No physical acausality is implied by
an offline interpolation stencil.

### Approximate Welch likelihood weights (CORE-03.3h)

The working likelihood treats averaged powers as independent, with nominal
real DOF nu_k = 2K for complex bins and K for DC and even Nyquist, where K
is the segment count: NLL = 1/2 sum nu_k [ln m_k + P_k/m_k]. Neither K nor
nu_k is an independent count once segments overlap or a taper is applied.

`gw_core.welch_weights` propagates the exact white-Gaussian relative
covariance R to parameters of ln m = ln m0 + D theta. With F = D^T (nu/2) D
and J = D^T (nu/2) R (nu/2) D, the naive covariance is F^-1 and the actual
first-order covariance of the same estimator is F^-1 J F^-1. Their
generalized eigenvalues are the variance inflation of each parameter
combination.

A scalar weight multiplying the NLL is returned only when those values
agree within a tolerance supplied by the caller; the largest inflation is
then used. Otherwise the call is rejected and the corrected covariance must
be used. For example, a broadband amplitude and a single-bin feature have
no common weight under a Hann window.

`tests/test_welch_weights.py` compares with an independent dense DFT
operator and closed forms: unit inflation for nonoverlapping boxcar
segments including DC and Nyquist, and 1 + 2[(m-1)4/9 + (m-2)/36]/m for a
Hann band of m interior bins. `scripts/qualify_welch_weights.py` fits
log-amplitude and log-slope to 8,192 independent seeded white-noise records
per case, with 32 segments and all complex bins. The nominal interval
coverage is 90%; values are log-amplitude / log-slope.

| NFFT | overlap | window | inflation | naive coverage | corrected coverage | scalar-weight coverage |
| ---: | ---: | --- | --- | --- | --- | --- |
| 64 | 0 | boxcar | 1.000 / 1.000 | 0.901 / 0.901 | 0.901 / 0.901 | 0.901 / 0.901 |
| 64 | 0 | hann | 1.765 / 1.919 | 0.762 / 0.786 | 0.901 / 0.904 | 0.901 / 0.916 |
| 64 | 32 | hann | 1.907 / 2.078 | 0.750 / 0.764 | 0.901 / 0.900 | 0.902 / 0.914 |
| 65 | 48 | hann | 3.421 / 3.757 | 0.602 / 0.632 | 0.898 / 0.899 | 0.899 / 0.912 |

The inflation column lists the smallest and largest eigenvalues, which do
not correspond one-to-one to the two parameters. Fitted covariances agree
with the prediction within six batch standard errors, fixed beforehand.

Limitations: one real channel of stationary white Gaussian noise, without
detrending, first order about the true model. Weights for colored,
detrended, nonstationary or multichannel CSD estimates are not qualified.
The weight corrects parameter covariance only; it defines neither a
probability density for the averages nor a valid model-evidence ratio. The
independent proper-complex admission gate is unchanged and still rejects
overlap and tapering. The parameter algebra is a NumPy reference on top of
the native moments.

## Serialized spectral artifacts (CORE-02.2b)

[The artifact format](SPECTRAL_ARTIFACT.md) binds spectral values, the
unchanged v1 provenance and an explicit epoch, frame, channel basis,
response version and calibration version. `tests/test_spectral_artifact.py`
checks:

- exact bytes against an independently written file, including subnormal
  values and complex cross-spectra;
- bit-exact round trips of model, periodogram and Welch records;
- detection of a changed bit in every byte of a file, truncation and a
  separately checked payload digest;
- rejection of other schema versions and of legacy metadata without
  context, with valid checksums so that the schema check itself is tested;
- rejection of missing, unknown or inconsistent header fields;
- exact segment epochs, every consumer identity mismatch, byte budgets and
  refusal to overwrite a file.

Checksums do not authenticate data or qualify calibration physics. No
mission consumer has been migrated (CORE-04.2), and there is no native
reader.
