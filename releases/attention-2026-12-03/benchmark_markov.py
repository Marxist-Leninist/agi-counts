"""Replay real held-out bytes; compare Counts with fixed-order add-one Markov chains."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from counts import Counts, MODES, VOCABULARY


def fixed_markov(model, prefix, order):
    if len(prefix) < order:
        return [1.0 / VOCABULARY] * VOCABULARY
    key = int.from_bytes(prefix[-order:], "big") if order else 0
    total, followers = model.tables[order].get(key, (0, ()))
    den = total + VOCABULARY
    p = [1.0 / den] * VOCABULARY
    for b, count in followers:
        p[b] += count / den
    return p


def evaluate(data, predict):
    prefix = bytearray()
    bits = 0.0
    correct = 0
    start = time.perf_counter()
    for byte in data:
        p = predict(prefix)
        bits -= math.log2(p[byte])
        correct += max(range(VOCABULARY), key=p.__getitem__) == byte
        prefix.append(byte)
    return {"bits_per_byte": bits / len(data), "correct_next_byte": correct,
            "next_byte_accuracy": correct / len(data), "score_seconds": time.perf_counter() - start}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--train-bytes", type=int, default=524288)
    p.add_argument("--test-start", type=int, default=524288)
    p.add_argument("--test-bytes", type=int, default=1000)
    p.add_argument("--source-sha256")
    args = p.parse_args()
    if not 0 < args.train_bytes <= args.test_start or args.test_bytes <= 0:
        p.error("require a positive train prefix and a nonoverlapping positive test slice")
    with args.corpus.open("rb") as f:
        expected_sha = hashlib.file_digest(f, "sha256").hexdigest()
        if args.source_sha256 and expected_sha != args.source_sha256.lower():
            p.error("corpus SHA-256 mismatch")
        f.seek(args.test_start)
        test = f.read(args.test_bytes)
    if len(test) != args.test_bytes:
        p.error("corpus does not contain the requested test slice")
    model = Counts.load(args.checkpoint)
    if model.tables[0].get(0, (0, ()))[0] != args.train_bytes:
        p.error("checkpoint's byte total differs from the declared training prefix")
    score = {label: evaluate(test, lambda b, m=label: model.predict(b, m)) for label in MODES}
    for order in (1, 2, 4, 8):
        score["markov-" + str(order)] = evaluate(test, lambda b, k=order: fixed_markov(model, b, k))
    rank = sorted(score, key=lambda m: (score[m]["bits_per_byte"], -score[m]["next_byte_accuracy"], m))
    print(json.dumps({"source_sha256": expected_sha,
                      "test_sha256": hashlib.sha256(test).hexdigest(),
                      "train_offset": 0, "train_bytes": args.train_bytes,
                      "test_offset": args.test_start, "test_bytes": len(test),
                      "method": "Teacher-forced replay; prefix reset at test start. Rank by bits/byte (lower is better).",
                      "ranking": rank, "scores": score}, indent=2))


if __name__ == "__main__":
    main()
