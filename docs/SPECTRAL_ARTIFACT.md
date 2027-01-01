# Spectral artifacts

A schema-1 artifact stores one spectral matrix, its v1 provenance and the observation or model context in a single file. The layout is language-neutral. All integers and floating-point values in the binary sections are little-endian.

| Section | Size in bytes | Content |
| --- | --- | --- |
| Magic | 8 | ASCII `GWCSPEC` followed by a line feed |
| Header size | 8 | Unsigned 64-bit integer |
| Header | Header size | ASCII JSON object |
| Frequencies | 8 F | binary64, Hz, strictly increasing |
| Values | 16 F C^2 | binary64 real and imaginary parts, ordered by frequency, row, column |
| Checksum | 32 | SHA-256 of all preceding bytes |

F is `spectrum.frequency_count` and C is the number of `spectrum.channels`. Values follow S_ij = E[X_i X_j*] per Hz, one-sided.

## Header

| Field | Content |
| --- | --- |
| `schema_version` | Integer 1 |
| `context` | Fields listed below |
| `provenance` | Unchanged schema-1 `SpectralProvenance` object |
| `spectrum` | `schema_version`, `sidedness`, `channels`, `amplitude_unit`, `frequency_count`, `dtype` (`complex128-le`), `order` (`frequency,row,column`) |
| `payload_sha256` | SHA-256 of the frequencies and values |

| Context field | Meaning |
| --- | --- |
| `epoch` | First sample: `time_scale` (TCB, TDB, TT, TAI or GPS), named `origin`, integer `seconds` and `nanoseconds` since that origin. Required for empirical spectra; `null` on a model without a declared evaluation time. |
| `frame_id` | Reference frame |
| `channel_basis_id` | Meaning of the ordered channel labels, for example the TDI generation |
| `response_id`, `response_version` | Response model that produced the observable |
| `calibration_version` | Version of the `calibration_id` in the provenance |

UTC is not accepted because elapsed seconds are ambiguous across leap seconds. Epoch resolution is one nanosecond; finer clock or ranging offsets belong to instrument data products.

## Reading and writing

```python
from gw_core.spectral_artifact import SpectralArtifact, read_artifact, write_artifact

digest = write_artifact("spectrum.gwspec", SpectralArtifact(record, context))
artifact = read_artifact("spectrum.gwspec", max_bytes=10_000_000, expected_sha256=digest)
record = artifact.require(
    channels=("X", "Y", "Z"), frame_id="SSB-ICRS", channel_basis_id="TDI2-XYZ",
    response_id="my-response", response_version="1",
    calibration_id="my-calibration", calibration_version="1",
)
```

`require` has no optional argument: a consumer states every identity it expects, and any mismatch is an error. `segment_start` gives exact segment epochs. The writer sorts JSON keys, omits whitespace, publishes the file atomically and never overwrites an existing one.

## Compatibility

The reader accepts schema 1 only. Other versions, metadata-only `SpectralProvenance` JSON, missing, duplicate or unknown header fields and non-finite numbers are rejected. To migrate older data, construct a new artifact with an explicitly supplied context; no missing field is inferred.

## Limits

- Checksums detect corruption. They do not authenticate the writer, verify source data or qualify the calibration. Record the returned digest separately to identify a file.
- Identifiers are compared as exact strings; their meaning is defined by the detector repositories.
- The whole artifact is held in memory. Chunked access and a native Rust reader are not implemented.
