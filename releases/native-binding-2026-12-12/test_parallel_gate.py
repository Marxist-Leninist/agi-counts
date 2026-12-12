import datetime as dt
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluate_existing import collect_training


class ParallelGateChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.runs = {seed: self.root/f"run{seed}" for seed in (11, 22, 33)}
        self.settings = {"max_updates_per_model": 4096, "batch_size": 32,
                         "learning_rate": .001, "optimizer": "AdamW", "threads": 1,
                         "checkpoints": [256, 1024, 4096], "dev_check_every": 128,
                         "early_stop": "frozen", "checkpoint_selection": "fit-qualified-dev"}
        for seed, root in self.runs.items():
            root.mkdir()
            (root/"experiment.json").write_text(json.dumps({"manifest_sha256": "data",
                "native_cache_sha256": "cache", "training": self.settings}))
            for mode in ("pointer_alone", "hybrid"):
                directory = root/f"seed{seed}"/mode
                directory.mkdir(parents=True)
                content = f"software-fixture-{seed}-{mode}".encode()
                (directory/"best.pt").write_bytes(content)
                summary = {"seed": seed, "mode": mode, "training_fit_gate_passed": True,
                           "selected": {"training_probe": {"macro_exact_accuracy": .96}},
                           "stop_reason": "max_updates", "selected_checkpoint_file": "best.pt",
                           "checkpoint_sha256": hashlib.sha256(content).hexdigest()}
                (directory/"training.json").write_text(json.dumps(summary))

    def tearDown(self):
        self.temp.cleanup()

    def test_complete_gate_accepts_six_identified_fit_models(self):
        selected, reasons, _ = collect_training(self.runs, "data", "cache")
        self.assertEqual(len(selected), 6)
        self.assertEqual(reasons, [])

    def test_missing_or_underfit_model_blocks_gate(self):
        path = self.runs[33]/"seed33/hybrid/training.json"
        summary = json.loads(path.read_text())
        summary["selected"]["training_probe"]["macro_exact_accuracy"] = .94
        path.write_text(json.dumps(summary))
        self.assertTrue(collect_training(self.runs, "data", "cache")[1])
        path.unlink()
        selected, reasons, _ = collect_training(self.runs, "data", "cache")
        self.assertEqual(len(selected), 5)
        self.assertTrue(reasons)

    def test_settings_and_checkpoint_mismatch_block_gate(self):
        experiment = self.runs[22]/"experiment.json"
        body = json.loads(experiment.read_text())
        body["training"]["learning_rate"] = .002
        experiment.write_text(json.dumps(body))
        self.assertTrue(any("settings" in r for r in collect_training(self.runs, "data", "cache")[1]))
        (self.runs[11]/"seed11/hybrid/best.pt").write_bytes(b"changed")
        self.assertTrue(any("hash mismatch" in r for r in collect_training(self.runs, "data", "cache")[1]))

    def test_budget_exhaustion_or_late_completion_blocks_gate(self):
        (self.runs[22]/"completion.json").write_text(json.dumps({"budget_exhausted": True, "test_unsealed": False}))
        self.assertTrue(any("budget exhausted" in r for r in collect_training(self.runs, "data", "cache")[1]))
        deadline = dt.datetime.now(dt.timezone.utc)-dt.timedelta(seconds=60)
        self.assertTrue(any("deadline" in r for r in collect_training(self.runs, "data", "cache", deadline)[1]))


if __name__ == "__main__":
    unittest.main()
