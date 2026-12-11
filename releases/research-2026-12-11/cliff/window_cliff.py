#!/usr/bin/env python3
"""Executable suffix-collision explanation; does not load production Counts.

This is replay of the same synthetic records used for fitting. It is not a
held-out generalisation benchmark, tokenizer test, neural model, or 6.2B run.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


class SuffixCounter:
    def __init__(self, max_order=8):
        if max_order < 1:
            raise ValueError("max_order must be positive")
        self.max_order = max_order
        self.tables = defaultdict(Counter)

    def observe(self, context, target, weight=1):
        if weight < 1:
            raise ValueError("weight must be positive")
        for order in range(min(self.max_order, len(context)) + 1):
            key = tuple(context[-order:]) if order else ()
            self.tables[key][target] += weight

    def distribution(self, context):
        for order in range(min(self.max_order, len(context)), -1, -1):
            key = tuple(context[-order:]) if order else ()
            if key in self.tables:
                counts = self.tables[key]
                total = sum(counts.values())
                return {token: count / total for token, count in counts.items()}
        raise ValueError("counter has not been fitted")

    def predict(self, context):
        dist = self.distribution(context)
        return min(dist, key=lambda token: (-dist[token], token))


def cases(records, shared_tokens):
    if records < 2 or shared_tokens < 0:
        raise ValueError("records >= 2 and shared_tokens >= 0 are required")
    common = list(range(3000, 3000 + shared_tokens))
    return [{"record_id": f"synthetic-{i:04d}", "shared_tokens": shared_tokens,
             "context_token_ids": [1000 + i] + common, "target_token_id": 5000 + i}
            for i in range(records)]


def evaluate(records=64, max_order=8, suffix_lengths=range(13), weight=1):
    rows, dataset = [], []
    baseline_bits = math.log2(records)
    for suffix in suffix_lengths:
        data = cases(records, suffix)
        model = SuffixCounter(max_order)
        for case in data:
            model.observe(case["context_token_ids"], case["target_token_id"], weight)
        correct, loss, equivalence = 0, 0.0, defaultdict(Counter)
        for case in data:
            context, gold = case["context_token_ids"], case["target_token_id"]
            correct += model.predict(context) == gold
            loss -= math.log2(model.distribution(context)[gold])
            equivalence[tuple(context[-max_order:])][gold] += 1
        loss /= records
        accuracy = 100 * correct / records
        prediction_score = 100 * max(0.0, min(1.0, (baseline_bits - loss) / baseline_bits))
        rows.append({"shared_tokens": suffix, "correct": correct, "total": records,
                     "accuracy_percent": accuracy, "answer_bits_per_token": loss,
                     "unigram_baseline_bits_per_token": baseline_bits,
                     "combined_index": 0.5 * accuracy + 0.5 * prediction_score,
                     "distinct_max_order_keys": len(equivalence),
                     "deterministic_key_only_max_correct": sum(max(c.values()) for c in equivalence.values())})
        dataset.extend(data)
    rows.sort(key=lambda row: (-row["combined_index"], row["shared_tokens"]))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    serialized = "".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in dataset)
    return {"schema": "counts.suffix-cliff-explanation.v1",
            "evidence_class": "synthetic structural replay; not production Counts evaluation",
            "held_out": False, "checkpoint": None,
            "max_order": max_order, "records_per_condition": records, "fit_weight": weight,
            "combined_index_formula": "0.5*accuracy_percent + 0.5*clip(100*(unigram_bits-answer_bits)/unigram_bits,0,100)",
            "dataset_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "ranking": rows}, serialized


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", type=int, default=64)
    ap.add_argument("--max-order", type=int, default=8)
    ap.add_argument("--max-shared", type=int, default=12)
    ap.add_argument("--weight", type=int, default=1)
    ap.add_argument("--dataset-output", type=Path)
    args = ap.parse_args()
    if not 2 <= args.records <= 512 or not 1 <= args.max_order <= 32 or not 0 <= args.max_shared <= 64 or args.weight < 1:
        ap.error("require 2..512 records, max-order 1..32, max-shared 0..64 and positive weight")
    result, data = evaluate(args.records, args.max_order, range(args.max_shared + 1), args.weight)
    result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if args.dataset_output:
        with args.dataset_output.open("x") as stream:
            stream.write(data)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
