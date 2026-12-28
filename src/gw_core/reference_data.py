# SPDX-License-Identifier: GPL-3.0-only
"""Verify immutable external scientific inputs without redistributing them.

Checksums establish file identity, not scientific validity.
"""
import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.parse import urlparse
from urllib.request import urlopen


@dataclass(frozen=True)
class Artifact:
    identifier: str
    filename: str
    url: str
    license: str
    kind: str
    md5: str

    def __post_init__(self):
        if not all(isinstance(x, str) and x.strip() for x in asdict(self).values()):
            raise ValueError("all artifact fields are required")
        if Path(self.filename).name != self.filename or self.filename in (".", ".."):
            raise ValueError("expected a single filename")
        if urlparse(self.url).scheme != "https" or not urlparse(self.url).hostname:
            raise ValueError("expected an HTTPS archive URL")
        if self.kind not in ("measured", "reference_simulation", "reference_model"):
            raise ValueError("invalid scientific source kind")
        if len(self.md5) != 32 or any(c not in "0123456789abcdef" for c in self.md5):
            raise ValueError("expected the archive's published MD5 digest")


def verify(spec: Artifact, path: Path) -> dict:
    """Stream the whole artifact; check published identity and record SHA-256."""
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            md5.update(chunk)
            sha.update(chunk)
            size += len(chunk)
    if not size or md5.hexdigest() != spec.md5:
        raise ValueError(f"archive checksum mismatch: {spec.filename}")
    return {"artifact": asdict(spec), "bytes": size, "sha256": sha.hexdigest(),
            "status": "identity_verified", "physics_qualified": False}


def fetch(spec: Artifact, directory: Path) -> dict:
    """Download to a temporary file and publish only a checksum-matching file.

    Never replace a mismatched existing file; no synthetic fallback.
    """
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec.filename
    if target.exists():
        return verify(spec, target)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temp = Path(stream.name)
        try:
            with urlopen(spec.url, timeout=60) as response:
                if urlparse(response.geturl()).scheme != "https":
                    raise ValueError("archive redirected outside HTTPS")
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            stream.flush()
            evidence = verify(spec, temp)
            # Atomic publication without replacing a concurrently added file.
            target.hardlink_to(temp)
            return evidence
        finally:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("verify", "fetch"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    specs = [Artifact(**item) for item in json.loads(args.manifest.read_text())]
    if not specs or len({s.filename for s in specs}) != len(specs):
        parser.error("manifest must contain distinct artifact filenames")
    for spec in specs:
        result = (fetch(spec, args.directory) if args.operation == "fetch"
                  else verify(spec, args.directory / spec.filename))
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
