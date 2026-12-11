import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "tools" / "storage_report.py"
spec = importlib.util.spec_from_file_location("storage_report", MODULE)
storage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(storage)


class StorageAccountingTests(unittest.TestCase):
    def test_multipart_parent_not_double_counted(self):
        doc = {"entries": 10, "artifacts": [{"name": "m.cntflat.zst", "size": 30,
            "parts": [{"index": 0, "path": "p0", "size": 10},
                      {"index": 1, "path": "p1", "size": 20}]}],
            "metadata": {"receipt.json": {"size": 5}}}
        r = storage.report(doc, forecast_entries=20)
        self.assertEqual(r["listed_bytes"], 35)
        self.assertEqual(r["components_bytes"], {"metadata": 5, "table": 30})
        self.assertEqual(r["forecast"]["table_scales_non_table_stays_fixed_bytes"], 65)
        self.assertEqual(r["forecast"]["all_listed_components_scale_linearly_bytes"], 70)

    def test_rejects_incomplete_or_reordered_parts(self):
        for parts in ([{"index": 0, "path": "a", "size": 9}],
                      [{"index": 1, "path": "a", "size": 10}]):
            with self.assertRaises(storage.ManifestError):
                storage.report({"artifacts": [{"name": "model", "size": 10, "parts": parts}]})

    def test_dedup_claim_does_not_claim_physical_space(self):
        sha = "a" * 64
        r = storage.report({"files": [{"path": "a", "size": 8, "sha256": sha},
                                      {"path": "b", "size": 8, "sha256": sha.upper()}]})
        self.assertEqual(r["logical_duplicate_bytes"], 8)
        self.assertEqual(r["unique_content_bytes_lower_bound"], 8)
        self.assertIsNone(r["physical_space_reclaimable_bytes"])

    def test_conflicting_hash_size_is_rejected(self):
        with self.assertRaises(storage.ManifestError):
            storage.report({"files": [{"path": "a", "size": 8, "sha256": "a" * 64},
                                      {"path": "b", "size": 9, "sha256": "a" * 64}]})

    def test_identical_repeated_path_counts_once(self):
        row = {"path": "model", "size": 12}
        r = storage.report({"files": [row, row]})
        self.assertEqual(r["listed_bytes"], 12)
        self.assertEqual(r["logical_duplicate_bytes"], 0)

    def test_missing_hashes_are_explicit(self):
        r = storage.report({"files": [{"path": "a", "size": 12}]})
        self.assertEqual(r["sha256_unavailable_bytes"], 12)

    def test_local_verification_and_corruption(self):
        data = b"counts fixture"
        doc = {"files": [{"path": "a", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a"
            path.write_bytes(data)
            self.assertTrue(storage.verify_local(doc, tmp)["all_verified"])
            path.write_bytes(b"X" + data[1:])
            self.assertFalse(storage.verify_local(doc, tmp)["all_verified"])

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(storage.ManifestError):
                storage.verify_local({"files": [{"path": "../outside", "size": 0}]}, tmp)

    def test_invalid_numbers_and_hashes_are_rejected(self):
        for doc in ({"entries": 0, "files": [{"path": "x", "size": 1}]},
                    {"files": [{"path": "x", "size": True}]},
                    {"files": [{"path": "x", "size": -1}]},
                    {"files": [{"path": "x", "size": 1, "sha256": "wrong"}]}):
            with self.assertRaises(storage.ManifestError):
                storage.report(doc)


if __name__ == "__main__":
    unittest.main()
