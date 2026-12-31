# Run and chunk manifests

GW-Core schema 1 records provenance and an exact partition on a named
logical axis. The JSON is language-neutral. GW-Compute can carry the
manifest alongside scheduler metadata.

| Field | Contract |
| --- | --- |
| `schema_version` | Required integer, currently 1. |
| `axis`, `item_count` | A nonempty label and a positive integer giving the number of items on that axis. |
| `input_sha256`, `config_sha256` | Named input artifact digests and one configuration digest as lowercase SHA-256 hex strings. Synthetic runs can have an empty input map. |
| `model_versions`, `dependency_versions` | Identifiers mapped to exact version labels. At least one model version is required. |
| `precision` | `binary32` or `binary64` for the real components used by the run. |
| `rng_algorithm`, `rng_seed` | The caller's RNG and seed derivation identifier, and root seed. |
| `chunks` | Objects with integer `start`, `stop`, and `stream_id`. Ranges are half-open and must cover `[0, item_count)` exactly. Stream IDs are unique within a run. |

Integer fields reject booleans and stay within the exact JSON integer
range 0 through 9,007,199,254,740,991. Labels and versions use printable
ASCII without leading or trailing whitespace. Serialization sorts all
object keys lexicographically and lists chunks by start position, with
no added whitespace or final newline. Duplicate JSON keys, unknown
fields and versions, gaps, duplicate ranges, overlaps and repeated
stream IDs are rejected.

A retry reuses the same RNG algorithm, root seed and stream ID from its
chunk. The caller implements that algorithm and seed derivation. Separate
stream identifiers are checked here. Statistical independence and
identical output after repartitioning need separate qualification.

```python
from gw_core.run_manifest import ChunkManifest, RunManifest

run = RunManifest(
    axis="frequency-bin",
    item_count=4,
    input_sha256={},
    config_sha256="b" * 64,  # fixture digest
    model_versions={"synthetic-spectrum": "1"},
    dependency_versions={"numpy": "2.3.5"},
    precision="binary64",
    rng_algorithm="PCG64/SeedSequence-v1",
    rng_seed=73,
    chunks=(ChunkManifest(0, 1, 4), ChunkManifest(1, 4, 8)),
)
assert RunManifest.from_json(run.to_json()) == run
```

The test fixture in `tests/test_run_manifest.py` compares exact JSON
against an independently written byte sequence and exercises invalid
inputs. The manifest records supplied checksums and version labels.
File verification, data units, detector conventions, scheduler behavior
and distributed execution remain separate contracts.
