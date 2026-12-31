import json
from dataclasses import replace
import unittest

from gw_core.run_manifest import ChunkManifest, MAX_JSON_INTEGER, RunManifest


class RunManifestTests(unittest.TestCase):
    def manifest(self, **overrides):
        fields = dict(
            axis="time-index", item_count=4,
            input_sha256={"orbit": "a" * 64, "calibration": "b" * 64},
            config_sha256="c" * 64, model_versions={"response": "1.2.0"},
            dependency_versions={"numpy": "2.3.5"}, precision="binary64",
            rng_algorithm="PCG64/SeedSequence-v1", rng_seed=73,
            chunks=(ChunkManifest(0, 1, 4), ChunkManifest(1, 4, 8)),
        )
        return RunManifest(**(fields | overrides))

    def test_canonical_json_and_retry_identity(self):
        manifest = self.manifest()
        expected = (
            '{"axis":"time-index","chunks":[{"start":0,"stop":1,"stream_id":4},'
            '{"start":1,"stop":4,"stream_id":8}],"config_sha256":"' + "c" * 64
            + '","dependency_versions":{"numpy":"2.3.5"},"input_sha256":{"calibration":"'
            + "b" * 64 + '","orbit":"' + "a" * 64
            + '"},"item_count":4,"model_versions":{"response":"1.2.0"},'
            '"precision":"binary64","rng_algorithm":"PCG64/SeedSequence-v1",'
            '"rng_seed":73,"schema_version":1}'
        )
        self.assertEqual(manifest.to_json(), expected)
        reordered = self.manifest(
            input_sha256={"calibration": "b" * 64, "orbit": "a" * 64},
            chunks=list(reversed(manifest.chunks)),
        )
        self.assertEqual(reordered.to_json(), expected)
        self.assertEqual(RunManifest.from_json(expected), manifest)
        self.assertEqual(RunManifest.from_json(json.dumps(json.loads(expected), indent=2)).to_json(), expected)

    def test_immutable_metadata_and_synthetic_inputs(self):
        versions = {"response": "1.2.0"}
        manifest = self.manifest(input_sha256={}, dependency_versions={}, model_versions=versions)
        versions["response"] = "2"
        self.assertEqual(manifest.model_versions["response"], "1.2.0")
        with self.assertRaises(TypeError):
            manifest.model_versions["response"] = "2"

    def test_missing_duplicate_overlapping_or_excess_ranges(self):
        partitions = (
            (),
            (ChunkManifest(1, 4, 0),),
            (ChunkManifest(0, 2, 0),),
            (ChunkManifest(0, 5, 0),),
            (ChunkManifest(0, 1, 0), ChunkManifest(2, 4, 1)),
            (ChunkManifest(0, 3, 0), ChunkManifest(2, 4, 1)),
            (ChunkManifest(0, 2, 0), ChunkManifest(0, 2, 1), ChunkManifest(2, 4, 2)),
        )
        for chunks in partitions:
            with self.subTest(chunks=chunks), self.assertRaises(ValueError):
                self.manifest(chunks=chunks)

    def test_duplicate_streams_and_invalid_integers(self):
        with self.assertRaisesRegex(ValueError, "duplicate chunk stream ID"):
            self.manifest(chunks=(ChunkManifest(0, 2, 7), ChunkManifest(2, 4, 7)))
        for args in ((True, 1, 0), (0, 0, 0), (0, -1, 0), (0, 1, -1),
                     (0, 1, True), (0, MAX_JSON_INTEGER + 1, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ChunkManifest(*args)
        self.assertEqual(ChunkManifest(0, MAX_JSON_INTEGER, MAX_JSON_INTEGER).stop, MAX_JSON_INTEGER)

    def test_invalid_provenance_fields(self):
        manifest = self.manifest()
        for fields in (
            {"schema_version": 2}, {"schema_version": True}, {"config_sha256": "A" * 64},
            {"input_sha256": {"orbit": "a" * 63}}, {"input_sha256": []},
            {"axis": " "}, {"item_count": 0}, {"rng_seed": -1},
            {"rng_seed": False}, {"rng_seed": MAX_JSON_INTEGER + 1},
            {"rng_algorithm": ""}, {"precision": "float"}, {"model_versions": {}},
            {"dependency_versions": {"numpy": " "}},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                replace(manifest, **fields)

    def test_invalid_or_ambiguous_json(self):
        manifest = self.manifest()
        fields = json.loads(manifest.to_json())
        del fields["schema_version"]
        invalid = (
            "[]", "null", json.dumps(fields),
            manifest.to_json().replace('"schema_version":1', '"schema_version":1,"schema_version":1'),
            manifest.to_json().replace('"response":"1.2.0"', '"response":"1.2.0","response":"2"'),
            manifest.to_json().replace('"start":0', '"start":0,"start":1'),
            manifest.to_json().replace('"schema_version":1', '"schema_version":2'),
            manifest.to_json().replace('"axis":', '"extra":0,"axis":'),
            manifest.to_json().replace('"start":0', '"extra":0,"start":0'),
            manifest.to_json().replace('"rng_seed":73', '"rng_seed":NaN'),
        )
        for serialized in invalid:
            with self.subTest(serialized=serialized), self.assertRaises(ValueError):
                RunManifest.from_json(serialized)
