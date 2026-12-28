# SPDX-License-Identifier: GPL-3.0-only
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from io import BytesIO

from gw_core.reference_data import Artifact, fetch, verify


class ReferenceDataTests(unittest.TestCase):
    def test_identity_and_no_fallback(self):
        raw = b"contract fixture, not physical measurements"
        spec = Artifact("fixture", "data.bin", "https://example.invalid/data.bin",
                        "fixture", "reference_simulation", hashlib.md5(raw).hexdigest())
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            class Response(BytesIO):
                def geturl(self):
                    return spec.url
            with patch("gw_core.reference_data.urlopen", return_value=Response(raw)):
                result = fetch(spec, root)
            self.assertEqual(result["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertFalse(result["physics_qualified"])
            with patch("gw_core.reference_data.urlopen", side_effect=AssertionError):
                self.assertEqual(fetch(spec, root), result)
            (root / spec.filename).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                verify(spec, root / spec.filename)
            with self.assertRaises(ValueError):
                fetch(spec, root)
            self.assertEqual((root / spec.filename).read_bytes(), b"corrupt")
            (root / spec.filename).unlink()
            with patch("gw_core.reference_data.urlopen", return_value=Response(b"corrupt")):
                with self.assertRaises(ValueError):
                    fetch(spec, root)
            self.assertEqual(list(root.iterdir()), [])
