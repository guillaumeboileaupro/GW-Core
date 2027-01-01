# GW-Core - Backlog

- [ ] **CORE-01 - Specify data contracts**: Define schema versions, dimensional units, channel identifiers, sampling axes and frequency conventions. Validate round trips and rejected invalid fields.
- [ ] **CORE-02 - Define provenance and reproducibility**: Represent model versions, dependency versions, configuration hashes, random seeds and numerical precision. Validate deterministic manifest serialization.
- [ ] **CORE-03 - Establish scientific fixtures**: Provide small synthetic time series, spectra and catalogues, with explicit axis and unit metadata. Verify file adapters independently.
- [ ] **CORE-04 - Implement compatibility checks**: Test backwards-compatible schema changes and explicit rejection of unsupported versions. Provide a migration guide.
- [ ] **CORE-05 - Package contracts and examples**: Build and test Linux wheels and source distributions, Conda recipe and CLI validation. Publish only validated releases.

## Implementation checkpoints

Complete these checkpoints within their parent tasks; keep the parent open until its acceptance checks are satisfied.

- [x] **CORE-01.1 - Specify complex spectral matrices**: Define frequency/channel axis order, complex cross-spectrum convention, units and sidedness. Test diagonal, correlated, complex Hermitian and invalid shape cases. Evidence: `tests/test_spectral_matrix.py`.
- [x] **CORE-01.2 - Define channel-basis transformations**: Use explicit linear maps and the conjugate transpose. Check identity, permutation, rank reduction and complex phase on tiny analytical fixtures. Evidence: `tests/test_spectral.py`; the small-matrix reference is implemented, not an instrument-specific validation.
- [ ] **CORE-02.1 - Define run and chunk manifests**: Record schema, input checksums, model versions, independent random streams, chunk ranges and precision. Test canonical serialization and missing/duplicate ranges.
- [ ] **CORE-03.1 - Establish spectral and sky fixture contracts**: Define PSD/CSD, sampled-signal and sky-map metadata, including frequency bins, time segments, coordinate frame and pixel ordering. Test incompatible metadata rejection.
- [ ] **CORE-04.1 - Exercise dependency compatibility**: Check independent consumer fixtures against minimum supported and candidate schema versions; reject unsupported versions without implicit physical conversions.

- CORE-03.1 / CORE-04.1 (partial): Added the optional pinned Rust
  streaming Welch reduction behind the same schema with reference
  comparisons, budget and cancellation checks. Sky contracts, complete
  version migration and end-to-end performance qualification remain open.

- CORE-03.1 (partial): Added complex independent/coherent covariance
  construction, masked coherence, and reproducible Gaussian Fourier
  and time-domain realizations with odd/even endpoint normalization.
  Sky map and large distributed generation contracts remain open.

- External artifact identity verification (published MD5, local SHA-256) is implemented; it does not qualify scientific content.

## Observation and spectral qualification checkpoints

- [x] Implement a single-segment, one-sided auto/cross periodogram with explicit strain, fractional-frequency, path-length, frequency and mechanical witness quantities. Direct DFT and discrete Parseval tests cover odd/even records and rectangular/periodic Hann windows (`tests/test_periodogram.py`).
- [x] Define the first provenance envelope distinguishing theoretical covariance, single periodogram and averaged empirical CSD; verify metadata round trips and estimator grid. Numerical data serialization and consumer integration remain open (CORE-02.2b / CORE-04.2).

### Spectral provenance and statistical admissibility

- [x] **CORE-02.2a**: Add a versioned metadata envelope distinguishing theoretical covariance, a single periodogram and averaged empirical CSD. Bind observable, calibration/source identity and SHA-256, band, exact one-sided FFT grid and segment/window metadata. Test canonical JSON round-trip and inconsistent metadata rejection.
- [x] **CORE-02.2b**: Bind time origin, segment epoch/frame, detector/channel basis, response generation and calibration version to consumer contracts; add versioned artifact serialization of spectral values with metadata checksum and migration tests. Evidence: [CI 53148417068](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/53148417068) and [format](docs/SPECTRAL_ARTIFACT.md). Consumer migration remains in CORE-04.2.
- [ ] **CORE-03.2**: Add detector-independent sky quadrature/map metadata (solid-angle weights, coordinate frame, polarization convention and ordering); verify normalization and incompatible maps.
- [x] **CORE-03.3**: Distinguish observed Welch segment count from independent complex-bin multiplicity, DC/Nyquist and effective degrees of freedom; measure adjacent-bin/segment correlations for periodic Hann and overlap before defining any approximate likelihood weights. Completed by CORE-03.3a to CORE-03.3h; remaining cases are tracked in CORE-03.4.
- [ ] **CORE-03.4**: Qualify effective weights for colored, detrended, nonstationary and multichannel complex CSD estimates, averaged-CSD probability densities and scalable solvers. Until then, reject those weights or use the exact finite Fourier likelihoods.
- [ ] **CORE-04.2**: Exercise provenance-bearing spectra across pinned LISA-TDI/LISA-Noise/ET-Instrument adapters and inference consumers. Reject mismatched physical observables, bands, unqualified response or unknown calibration rather than silently converting.

## Native-first architecture correction

- [ ] **Native production gate**: Keep shared axes, units, provenance and serialization in the language-neutral contract. Port spectral reduction, stochastic generation and FFT-facing numeric paths through GW-Rust/GW-CPP; do not make Python contracts mandatory for native callers. Record owned native API, shared data schema, independent scientific parity, Linux build, parallel CPU and bounded-memory measurements. Qualify CUDA/ROCm and distributed execution by workload; do not close this gate on documentation or Python-only tests.
- [ ] **Constants and configuration gate**: Audit all physical literals and consume versioned GW-Constants where applicable; retain explicit configuration, reference fixtures and historical parameter sets; test unit and binary64 parity.

- [x] **CORE-03.3a / CORE-04.2a**: Conservative independent proper-complex admission gate and shared pinned GW-Rust likelihood/affine scan adapter. Explicit external calibration and independence evidence; exact ordered channels, observable, band and FFT grid; reject overlap, nonrectangular windows, detrending, DC/even Nyquist. Match independent NumPy solve and native parallel result. This gate is not proof of stationarity or Gaussianity; empirical correlation/effective weights and mission consumer integration remain open.

Evidence: [native CI 52473728907](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52473728907), 39 tests passed on Linux including the full native grid oracle. External independence and calibration remain caller qualifications; overlapping/windowed effective-weight research remains open.

### Independent latent Fourier drivers (GW-Core / LISA-TDI)

- [x] **CORE-SGWB-01**: Qualify the independent diagonal one-sided Fourier driver contract without dense covariance. Explicit observable unit, channel ordering, exact sample rFFT grid, proper-complex interior and real endpoints, explicit RNG; test independent PSD, cross-power, even/odd and analytic normalization. Use this adapter for physical sky modes rather than drawing an already projected CSD.
- [x] **CORE-SGWB-02**: Integrate the independent latent driver contract with native LISA-TDI frozen and moving sky projection; preserve strain reference origin, seed hierarchy, direction/polarization weights and observation support. Compare independently accumulated CSDs and distinguish exact stationary and nonstationary local models.

- [x] **CORE-03.3b - Exact white Gaussian Welch moment diagnostic**: Bind sampling metadata to the native covariance and pseudo-covariance moment kernel, explicit white Gaussian assumption, valid selected bins, actual finite segment count, overlap/window, endpoints and budgets. Check with independent dense coefficient oracle and seeded independent Monte Carlo batches, report variance-equivalent DOF and off-diagonal correlation. Do not pass these scalar moments as independent counts; colored/nonstationary likelihood and detrending remain open.

Evidence: [native CI 52484590057](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52484590057), all 44 tests passed, including dense DFT coefficient matrix and exact native moment oracle. Five independent cases, 16,384 realizations each, eight segments per realization. Max covariance discrepancy 2.215 batch standard errors; max normalized mean discrepancy 1.784. Parent CORE-03.3 remains open for colored/nonstationary signals, detrended estimates, full complex CSD likelihood and approximation qualification.

Evidence: [GW-Core independent-driver CI 52483491835](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52483491835) and [LISA-TDI ESA SGWB run 52485596963](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52485596963) passed. This is a bounded frozen and one moving-segment experiment, not a fully qualified nonstationary process.

- [ ] **CORE-03.2a / CORE-SGWB-03**: Qualify a shared ordered sky quadrature with frame identity, independent polarization fractions and exact content digest; move the finite-window CSD expectation reference into GW-Core. Cross-check with direct DFT and match-grid limits; consume the shared contracts in LISA and ET. HEALPix/anisotropy, effective degrees of freedom and native FFT generation remain open.

- [x] **CORE-03.3c - Finite stationary colored Fourier likelihood**: Bind exact selected real Fourier coordinates and complete finite autocovariance to native covariance and Gaussian likelihood. Validate independent dense projections, physical units, odd/even endpoint rules, overlap, detrending, redundancy rejection and white-noise limit. Qualify against independent stationary AR(1) realizations and quantify the expected error of discarding intersegment covariance. No averaged-Welch/CSD density, multichannel likelihood or nonstationary approximation implied. Qualified on bounded stationary single-real-channel fixtures.

Evidence: [native CI 52525240844](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52525240844) passed all 48 tests, including projection/likelihood, white-noise limit and singularity rejection. The independent AR(1) experiments used 16,384 records each (32 batches); maximum coefficient covariance discrepancy 3.151 batch standard errors, maximum relative mean discrepancy 0.832, maximum relative power covariance discrepancy 1.560. The parent CORE-03.3 remains open for nonstationary and multichannel models, averaged CSD probability densities and scaling.

- [x] **CORE-03.3d - Finite multichannel stationary Fourier likelihood**: Bind directed finite cross-lag matrices, ordered channels, common observable, per-channel calibration and external Gaussian/stationary assumption to native coefficient covariance and real NLL. Validate independent dense delayed-latent projections, physical scales, phase sign, scalar limit, channel permutation and invalid/singular models. Qualify against independent stationary delayed AR(1) realizations and quantify loss from discarding interchannel correlation. Keep multichannel nonstationarity, averaged CSD probability densities, structured solvers and instrument-specific models open. Qualified on bounded stationary multichannel synthetic records.

Evidence: [native CI 52542328482](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52542328482) passed all 55 tests. Two independent 16,384-record stationary delayed latent AR(1) experiments (32,768 total), each with 54 real selected coordinates: maximum covariance discrepancy 3.986 batch standard errors, maximum Mahalanobis mean discrepancy 0.955, maximum variance discrepancy 1.373. The exact phase test verifies the sign of the complex cross-spectrum for a positive one-sample delay. Parent CORE-03.3 remains open for nonstationary and averaged-CSD likelihoods and scalable solvers.

- [x] **CORE-03.3e - Compact finite stationary multichannel likelihood**: Bind exact oriented segment-lag covariance blocks to the structured native Gaussian innovations solver. Preserve dense compatibility, strict model/observation metadata, phase sign, scalar/analytic and independent dense projection/solve parity. Compare native end-to-end NLL, covariance storage, runtime and peak RSS for increasing bounded segment counts; test a memory gate discriminating structured from dense. Keep nonstationarity, representative mission records and subquadratic/parallel solvers open. Qualified on bounded stationary multichannel synthetic records.

Evidence: [GW-Rust CI 52571519383](https://github.com/guillaumeboileaupro/GW-Rust/actions/runs/52571519383) passed 26 Rust tests, one doctest and 18 PyO3 tests. [GW-Core CI 52572117214](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52572117214) passed all 59 tests and the independent dense projection/solve benchmarks. At 128 segments and 1,536 real coordinates, compact covariance storage was 147,456 vs 18,874,368 bytes (128x), native likelihood path 0.046019 vs 0.965528 s (21.0x), full-process peak RSS 46,500 vs 101,184 KiB, and absolute NLL discrepancy 2.474e-10. The full model-build plus NLL comparison was 0.156112 vs 1.101468 s. These are bounded synthetic stationary benchmarks, not qualified instrument-scale performance. Subquadratic solvers, numerical stability on near-singular long records, nonstationarity and GPU/parallel scaling remain open.

- [x] **CORE-SGWB-04**: Share a detector-neutral independent sky sampler on the explicit real periodic rFFT grid. Reuse IndependentSpectrumSampler, ordered SkyQuadrature fractions and explicit namespaced seed hierarchy; bound numeric grid and packed latent cube, retain zero endpoints and independent node/polarization draws. Test exact seeded coefficients and empirical auto/cross powers. ET-Cosmology consumes this contract; LISA migration must preserve its existing seed identities and published evidence.

Evidence: [CI 52574034768](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52574034768) passed. Native CI 52574034768 passed all 62 tests including three independent sky sampler tests. The 1,024-realization auto/cross checks and exact odd/even coefficient oracle passed. This is the compiled NumPy RNG adapter contract, not native FFT or detector qualification.

- [x] **CORE-03.3f - Finite nonstationary linear-response Gaussian observation**: Bind an explicitly time-indexed real observation and separately ordered stationary latent response model to the pinned Rust causal sampled tap operator, complete multi-channel cross-lags, full selected covariance and real joint NLL. Validate independent dense projection/response, physical scales, odd/even endpoints, window/detrend, exact prehistory, stationary identity limit, metadata mismatches and invalid/singular models. Qualify against independent delayed stationary latent AR(1) realizations and measure actual expected/measured density loss of a midpoint-frozen response. Integer-grid sampled tap operator and bounded dense coefficient covariance only. Mission-specific response assembly/qualification and scalable nonstationary solvers remain open. Qualified on bounded nonstationary synthetic sampled responses.

Evidence: [native CI 52596297880](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52596297880) passed all 66 tests and the prior stationary regression suite. Two independent 16,384-record experiments (32,768 total), each with 36 selected real coordinates, had maximum normalized covariance discrepancy 4.761 independent-batch standard errors, maximum Mahalanobis mean discrepancy 0.321 and variance discrepancy 1.295. Midpoint-frozen response expected/measured mean NLL loss was 5.979/5.968 nats (positive rho, boxcar) and 11.276/11.321 nats (negative rho, overlapping Hann); both within one independent-batch standard error. These are bounded synthetic fixtures, not a measured LISA/ET bias. Nonstationary solver scaling and physical response assembly remain open.

- [x] **CORE-03.3g - Explicit centered fractional-delay stencil support**: Represent signed physical lags with nonnegative encoded delays and declared lookahead; preserve the physical output epoch, exact latent start/stop, zero-lookahead compatibility and finite native covariance. Require independent explicit future/present/past sample and dense covariance tests. Instrument-specific interpolation accuracy is qualified in the detector repository.

  Evidence: [native and reference CI 52599412743](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/52599412743), 68 tests, passed. [LISA-TDI integration CI 52600640166](https://github.com/guillaumeboileaupro/LISA-TDI/actions/runs/52600640166) also passed the full 36-coordinate covariance and NLL qualification on the moving affine link fixture. Physical mission-specific models and scaling remain open.

- [x] **CORE-03.3h - Approximate Welch likelihood weights**: Propagate exact white-Gaussian bin and segment covariance to log-PSD parameters, distinguish endpoint DOF, and return a scalar weight only for a common variance inflation. Check closed forms, an independent dense operator and seeded fit coverage. One real channel of stationary white noise without detrending.

  Evidence: [native CI 53147745912](https://github.com/guillaumeboileaupro/GW-Core/actions/runs/53147745912) passed all 75 tests and the seeded coverage qualification. See [validation](docs/VALIDATION.md).
