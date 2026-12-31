# SPDX-License-Identifier: GPL-3.0-only
"""Versioned run provenance and contiguous chunk metadata."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
import re
from types import MappingProxyType

# Use the exact integer domain shared by ordinary JSON number readers.
MAX_JSON_INTEGER = (1 << 53) - 1
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _integer(value: int) -> bool:
    return type(value) is int and 0 <= value <= MAX_JSON_INTEGER


def _text(value: str) -> bool:
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and all(" " <= character <= "~" for character in value))


def _digest(value: str) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _pairs_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class ChunkManifest:
    """A half-open output range with a stream identifier local to the run."""

    start: int
    stop: int
    stream_id: int

    def __post_init__(self) -> None:
        if not _integer(self.start) or not _integer(self.stop) or self.start >= self.stop:
            raise ValueError("chunk range must have nonnegative start and strictly greater stop")
        if not _integer(self.stream_id):
            raise ValueError("invalid chunk stream ID")


@dataclass(frozen=True)
class RunManifest:
    """Reproducibility metadata for a complete one-axis partition."""

    axis: str
    item_count: int
    input_sha256: Mapping[str, str]
    config_sha256: str
    model_versions: Mapping[str, str]
    dependency_versions: Mapping[str, str]
    precision: str
    rng_algorithm: str
    rng_seed: int
    chunks: tuple[ChunkManifest, ...]
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported run manifest schema version")
        if not _text(self.axis) or not _integer(self.item_count) or self.item_count == 0:
            raise ValueError("a named axis and positive item count are required")
        if not _digest(self.config_sha256):
            raise ValueError("invalid configuration SHA-256")
        if self.precision not in ("binary32", "binary64"):
            raise ValueError("precision must be binary32 or binary64")
        if not _text(self.rng_algorithm) or not _integer(self.rng_seed):
            raise ValueError("RNG algorithm and valid integer root seed required")
        for field in ("input_sha256", "model_versions", "dependency_versions"):
            entries = getattr(self, field)
            if not isinstance(entries, Mapping):
                raise ValueError(f"{field} must be a mapping")
            entries = dict(entries)
            value_check = _digest if field == "input_sha256" else _text
            if (field == "model_versions" and not entries
                    or any(not _text(key) or not value_check(value)
                           for key, value in entries.items())):
                raise ValueError(f"invalid {field} entry or missing model version")
            object.__setattr__(self, field, MappingProxyType(entries))

        if (not isinstance(self.chunks, (list, tuple)) or not self.chunks
                or any(not isinstance(chunk, ChunkManifest) for chunk in self.chunks)):
            raise ValueError("at least one declared chunk is required")
        chunks = tuple(sorted(self.chunks, key=lambda chunk: chunk.start))
        next_start = 0
        streams = set()
        for chunk in chunks:
            if chunk.start != next_start:
                raise ValueError("missing, duplicate or overlapping chunk range")
            if chunk.stream_id in streams:
                raise ValueError("duplicate chunk stream ID")
            streams.add(chunk.stream_id)
            next_start = chunk.stop
        if next_start != self.item_count:
            raise ValueError("chunks must cover the declared axis exactly")
        object.__setattr__(self, "chunks", chunks)

    def to_json(self) -> str:
        """Serialize v1 using sorted object keys and ascending chunk starts."""
        record = {
            "axis": self.axis,
            "item_count": self.item_count,
            "input_sha256": dict(self.input_sha256),
            "config_sha256": self.config_sha256,
            "model_versions": dict(self.model_versions),
            "dependency_versions": dict(self.dependency_versions),
            "precision": self.precision,
            "rng_algorithm": self.rng_algorithm,
            "rng_seed": self.rng_seed,
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "schema_version": self.schema_version,
        }
        return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, serialized: str) -> "RunManifest":
        """Read a v1 manifest and reject missing, duplicate or unknown fields."""
        record = json.loads(serialized, object_pairs_hook=_pairs_without_duplicates)
        if not isinstance(record, dict) or not isinstance(record.get("chunks"), list):
            raise ValueError("expected a run manifest object with a chunk array")
        if "schema_version" not in record:
            raise ValueError("run manifest requires an explicit schema version")
        try:
            record["chunks"] = tuple(ChunkManifest(**item) for item in record["chunks"])
            return cls(**record)
        except TypeError as exc:
            raise ValueError("invalid run manifest fields") from exc
