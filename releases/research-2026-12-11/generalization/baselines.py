#!/usr/bin/env python3
"""Run a reproducible UTF-8 byte Markov baseline; no external dependencies."""
from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from protocol import read_jsonl, render_prompt, sha256_file, verified_manifest, write_jsonl


class ByteMarkov:
    def __init__(self, order: int = 4, alpha: float = 0.1):
        if order < 1 or not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("order must be >=1 and alpha positive")
        self.order = order
        self.alpha = alpha
        self.counts: dict[bytes, Counter] = defaultdict(Counter)

    def fit(self, texts: list[bytes]) -> None:
        for text in texts:
            for i, byte in enumerate(text):
                for n in range(min(i, self.order - 1) + 1):
                    self.counts[text[i-n:i]][byte] += 1

    def distribution(self, context: bytes) -> tuple[Counter, float]:
        for n in range(min(len(context), self.order - 1), -1, -1):
            key = context[-n:] if n else b""
            counts = self.counts.get(key)
            if counts:
                return counts, sum(counts.values()) + 256 * self.alpha
        return Counter(), 256 * self.alpha

    def nll(self, prefix: bytes, target: bytes) -> float:
        context = prefix[-(self.order - 1):] if self.order > 1 else b""
        loss = 0.0
        for byte in target:
            counts, denominator = self.distribution(context)
            loss -= math.log((counts.get(byte, 0) + self.alpha) / denominator)
            context = (context + bytes([byte]))[-(self.order - 1):] if self.order > 1 else b""
        return loss

    def generate(self, prefix: bytes, max_output_bytes: int) -> str:
        context = prefix[-(self.order - 1):] if self.order > 1 else b""
        output = bytearray()
        for _ in range(max_output_bytes):
            counts, _ = self.distribution(context)
            byte = min(counts, key=lambda b: (-counts[b], b)) if counts else 0
            if byte == 10:
                break
            output.append(byte)
            context = (context + bytes([byte]))[-(self.order - 1):] if self.order > 1 else b""
        return output.decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        data = {"order": self.order, "alpha": self.alpha,
                "counts": {key.hex(): dict(sorted(value.items())) for key, value in sorted(self.counts.items())}}
        path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def run(dataset: Path, output: Path, split: str = "test", order: int = 4,
        alpha: float = 0.1, max_output_bytes: int = 128) -> dict:
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    if max_output_bytes <= 0:
        raise ValueError("max_output_bytes must be positive")
    _, manifest_hash = verified_manifest(dataset)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Run directory must be absent or empty")
    output.mkdir(parents=True, exist_ok=True)
    train_path = dataset / "train" / "training.jsonl"
    train = read_jsonl(train_path)
    prompts = read_jsonl(dataset / split / "prompts.jsonl")
    labels = {r["id"]: r["answer"] for r in read_jsonl(dataset / split / "labels.jsonl")}
    texts = [(render_prompt(row) + row["answer"] + "\n").encode("utf-8") for row in train]
    model = ByteMarkov(order, alpha)
    fit_start = time.perf_counter()
    model.fit(texts)
    fit_time = time.perf_counter() - fit_start
    model_path = output / "model.json"
    model.save(model_path)
    predictions = []
    generation_start = time.perf_counter()
    # Label bytes are read only after generating each output. No fitted counts are updated here.
    for row in prompts:
        prefix = render_prompt(row).encode("utf-8")
        answer = model.generate(prefix, max_output_bytes)
        nll = model.nll(prefix, labels[row["id"]].encode("utf-8"))
        predictions.append({"id": row["id"], "output": answer, "gold_nll_nats": nll})
    write_jsonl(output / "predictions.jsonl", predictions)
    elapsed = time.perf_counter() - generation_start
    # Linux reports KiB; macOS reports bytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    metadata = {
        "model_name": f"byte-markov-order-{order}", "track": "markov", "split": split,
        "manifest_sha256": manifest_hash, "retention_mode": "context_only",
        "gold_loss_policy": "teacher_forced_answer_utf8_bytes_no_eos",
        "fit_time_seconds": fit_time, "serialized_model_bytes": model_path.stat().st_size,
        "end_to_end_inference_seconds": elapsed, "peak_process_rss_bytes": peak_bytes,
        "training_examples": len(train), "training_tokens": sum(map(len, texts)),
        "training_data_sha256": sha256_file(train_path),
        "model_revision": sha256_file(model_path), "hardware": platform.platform(),
        "context_policy": "canonical full message serialization; Markov suffix only",
        "memory_policy": "fixed fitted byte counts; no online updates", "seed": 0,
        "notes": ["Training tokens are UTF-8 bytes for this baseline.",
                  "End-to-end inference includes prompt serialization, generation, teacher-forced scoring and prediction serialization.",
                  "Peak RSS includes interpreter, dataset, training and inference; it is not a model-only memory measurement.",
                  "This is a harness baseline, not AGI Counts and not an architecture winner."],
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--max-output-bytes", type=int, default=128)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.output, args.split, args.order, args.alpha,
                         args.max_output_bytes), indent=2))


if __name__ == "__main__":
    main()
