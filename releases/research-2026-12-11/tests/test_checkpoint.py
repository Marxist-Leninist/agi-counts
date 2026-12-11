import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("checkpoint", Path(__file__).parents[1] / "tools" / "checkpoint.py")
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.out = Path(self.temp.name)
        self.parts = [b"first part", b"second part"]
        self.artifact = {"name": "model.bin", "size": sum(map(len, self.parts)),
                         "sha256": hashlib.sha256(b"".join(self.parts)).hexdigest(),
                         "parts": [{"index": i, "path": f"parts/{i}", "size": len(b),
                                    "sha256": hashlib.sha256(b).hexdigest()} for i, b in enumerate(self.parts)]}

    def tearDown(self):
        self.temp.cleanup()

    def opener(self, url):
        return io.BytesIO(self.parts[int(url.rsplit("/", 1)[1])])

    def restore(self, opener=None):
        with contextlib.redirect_stdout(io.StringIO()):
            return checkpoint.restore(self.artifact, self.out, "https://example.invalid/", opener or self.opener)

    def test_stream_restore_and_verified_skip(self):
        self.assertEqual(self.restore()["status"], "verified")
        self.assertEqual((self.out / "model.bin").read_bytes(), b"".join(self.parts))
        self.assertFalse((self.out / "model.bin.partial").exists())
        self.assertEqual(self.restore(lambda u: self.fail("redownload"))["status"], "already_verified")

    def test_failure_rolls_back_only_incomplete_part_then_resumes(self):
        def broken(url):
            return self.opener(url) if url.endswith("/0") else io.BytesIO(b"short")
        with self.assertRaises(ValueError):
            self.restore(broken)
        self.assertEqual((self.out / "model.bin.partial").read_bytes(), self.parts[0])
        self.assertEqual(self.restore()["status"], "verified")

    def test_corrupt_existing_file_not_overwritten(self):
        p = self.out / "model.bin"
        p.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            self.restore()
        self.assertEqual(p.read_bytes(), b"existing")

    def test_corrupt_part_never_finalized(self):
        with self.assertRaises(ValueError):
            self.restore(lambda u: io.BytesIO(b"x" * len(self.parts[int(u.rsplit("/", 1)[1])])) )
        self.assertFalse((self.out / "model.bin").exists())
        self.assertEqual((self.out / "model.bin.partial").stat().st_size, 0)

    def test_unidentified_partial_rejected(self):
        (self.out / "model.bin.partial").write_bytes(b"unrelated")
        with self.assertRaises(ValueError):
            self.restore()

    def test_invalid_paths_and_indices(self):
        for name in ["../escape", "/absolute", "a\\b", "."]:
            bad = dict(self.artifact, name=name)
            with self.assertRaises(ValueError):
                checkpoint.validate_artifact(bad)
        bad = json.loads(json.dumps(self.artifact))
        bad["parts"][0]["path"] = "../escape"
        with self.assertRaises(ValueError):
            checkpoint.validate_artifact(bad)
        bad = json.loads(json.dumps(self.artifact))
        bad["parts"].reverse()
        with self.assertRaises(ValueError):
            checkpoint.validate_artifact(bad)


if __name__ == "__main__":
    unittest.main()
