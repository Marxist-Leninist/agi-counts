import json
import math
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from generate import COMPOSITIONS, COPY_TEMPLATES, generate, transform
from protocol import composite_score, read_jsonl, sha256_file, verified_manifest, write_jsonl
from evaluate import evaluate_run, rank_results
from baselines import ByteMarkov


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root / "data"
        generate(self.dataset, seed=42, train_n=4, dev_n=4, test_n=4)

    def tearDown(self):
        self.tmp.cleanup()

    def make_run(self, correct=True, bpb=4.0, missing_loss=False):
        labels = read_jsonl(self.dataset / "test/labels.jsonl")
        predictions = [{"id": row["id"], "output": row["answer"] if correct else "incorrect",
                        "gold_nll_nats": len(row["answer"].encode()) * bpb * math.log(2)} for row in labels]
        if missing_loss:
            del predictions[0]["gold_nll_nats"]
        pred = self.root / "predictions.jsonl"
        write_jsonl(pred, predictions)
        run = self.root / "run.json"
        run.write_text(json.dumps({"model_name": "fixture", "track": "neural_alone", "split": "test",
                                  "manifest_sha256": sha256_file(self.dataset / "manifest.json"),
                                  "retention_mode": "context_only",
                                  "gold_loss_policy": "teacher_forced_answer_utf8_bytes_no_eos"}))
        return pred, run

    def test_determinism_and_split_disjointness(self):
        other = self.root / "second"
        generate(other, seed=42, train_n=4, dev_n=4, test_n=4)
        manifest, digest = verified_manifest(self.dataset)
        self.assertEqual(digest, sha256_file(other / "manifest.json"))
        pools = {split: set(values) for split, values in manifest["value_pools"].items()}
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
            self.assertFalse(pools[left] & pools[right])
            self.assertFalse(set(COPY_TEMPLATES[left]) & set(COPY_TEMPLATES[right]))
            self.assertFalse(set(COMPOSITIONS[left]) & set(COMPOSITIONS[right]))
        self.assertTrue(all("answer" not in row and "values" not in row
                            for row in read_jsonl(self.dataset / "test/prompts.jsonl")))

    def test_frozen_integrity_and_no_overwrite(self):
        with self.assertRaises(ValueError):
            generate(self.dataset)
        path = self.dataset / "test/labels.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "changed after freezing"):
            verified_manifest(self.dataset)

    def test_one_shot_has_single_write_before_retention_and_reset(self):
        events = read_jsonl(self.dataset / "test/episode_events.jsonl")
        groups = {}
        for event in events:
            groups.setdefault(event["episode_id"], []).append(event)
        for episode in groups.values():
            self.assertEqual(episode[0]["event"], "reset")
            writes = 0
            for event in episode:
                writes += event["event"] == "write"
                if event["event"] == "probe":
                    self.assertEqual(writes, 2 if event["stage"] == "revision" else 1)

    def test_composition_and_binding_unambiguous(self):
        self.assertEqual(transform(["a", "b", "c"], ("reverse", "rotate_left")), ["b", "a", "c"])
        rows = read_jsonl(self.dataset / "test/audit.jsonl")
        for row in rows:
            if row["stratum"] == "binding/distractors":
                key = row["values"][0]
                self.assertEqual(row["prompt"].count(f"{key} contains"), 1)

    def test_exact_score_and_missing_loss_never_ranks(self):
        pred, run = self.make_run()
        result = evaluate_run(self.dataset, "test", pred, run)
        self.assertAlmostEqual(result["combined_index_0_100"], 75.0)
        self.assertEqual(result["macro_stratum_exact_accuracy"], 1.0)
        pred, run = self.make_run(missing_loss=True)
        incomplete = evaluate_run(self.dataset, "test", pred, run)
        self.assertFalse(incomplete["index_rankable"])
        self.assertIsNone(incomplete["combined_index_0_100"])
        self.assertEqual(len(rank_results([incomplete])["ordered_best_to_worst"]), 0)

    def test_duplicate_and_missing_predictions_rejected(self):
        pred, run = self.make_run()
        rows = read_jsonl(pred)
        write_jsonl(pred, rows + rows[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate_run(self.dataset, "test", pred, run)
        write_jsonl(pred, rows[1:])
        with self.assertRaisesRegex(ValueError, "every id"):
            evaluate_run(self.dataset, "test", pred, run)

    def test_persistent_reset_requires_boolean_true(self):
        pred, run = self.make_run()
        metadata = json.loads(run.read_text())
        metadata.update(retention_mode="persistent_memory", episode_reset_confirmed="false")
        run.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "confirm reset"):
            evaluate_run(self.dataset, "test", pred, run)

    def test_loss_and_ranking_monotonicity_and_comparison_guard(self):
        self.assertEqual(composite_score(0, 8), 0)
        self.assertEqual(composite_score(1, 0), 100)
        self.assertGreater(composite_score(.5, 3), composite_score(.5, 4))
        pred, run = self.make_run()
        high = evaluate_run(self.dataset, "test", pred, run)
        low = {**high, "model_name": "lower", "combined_index_0_100": 30}
        ranked = rank_results([low, high])["ordered_best_to_worst"]
        self.assertEqual([r["model_name"] for r in ranked], ["fixture", "lower"])
        bad = {**low, "retention_mode": "persistent_memory"}
        with self.assertRaisesRegex(ValueError, "retention mode"):
            rank_results([bad, high])

    def test_byte_model_normalizes_and_backs_off(self):
        model = ByteMarkov(3, .1)
        model.fit([b"hello\n", b"hello\n"])
        counts, denominator = model.distribution(b"el")
        self.assertAlmostEqual(sum((counts.get(b, 0) + model.alpha) / denominator for b in range(256)), 1)
        self.assertGreater(model.nll(b"never seen", b"z"), 0)


if __name__ == "__main__":
    unittest.main()
