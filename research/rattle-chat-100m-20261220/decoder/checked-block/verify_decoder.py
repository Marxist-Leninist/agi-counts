#!/usr/bin/env python3
"""Independent table oracle and differential tests for native Counts lookup.

This checks generated token sequences, not conversational ability or a timing
guarantee. Fixtures include more rows than the direct-mapped cache capacity.
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures"
BOS = (1 << 18) - 1


def bucket(key: int) -> int:
    return (key ^ (key >> 8) ^ (key >> 16) ^ (key >> 24) ^
            (key >> 32) ^ (key >> 40) ^ (key >> 48) ^ (key >> 56)) & 255


def packed(tag: int, left: int, middle: int, target: int) -> int:
    return (tag << 54) | (left << 36) | (middle << 18) | target


def signature(tokens: list[int]) -> int:
    result = 0
    for token in tokens:
        result = (33 * result + token + 1) & BOS
    return result


def fixtures():
    FIXTURE.mkdir(exist_ok=True)
    rows = {}
    for token in range(1, 65):
        rows[packed(0, 0, 0, token)] = 1 + token % 13
    for previous in range(1, 33):
        for token in range(1, 65):
            rows[packed(1, 0, previous, token)] = 1 + (previous + 3 * token) % 17
    for left in range(1, 33):
        for middle in range(1, 33):
            for token in range(1, 65):
                rows[packed(2, left, middle, token)] = 1 + (left + middle + token) % 19
    user_seen = [7, 11, 17]
    for previous in [BOS, *range(1, 33)]:
        for token in range(1, 33):
            rows[packed(3, signature(user_seen), previous, token)] = 1 + token % 7
    ordered = sorted(rows.items(), key=lambda pair: (bucket(pair[0]), pair[0]))
    n = len(ordered)
    data = b"SGCT100M" + struct.pack("<QQI", n, 999_999, 1)
    data += b"".join(struct.pack("<QI", *row) for row in ordered)
    digest = hashlib.sha256(data).digest()
    counts = [0] * 256
    distribution = defaultdict(list)
    for key, count in ordered:
        counts[bucket(key)] += 1
        distribution[key >> 18].append((key & BOS, count))
    stops = [0]
    for count in counts:
        stops.append(stops[-1] + count)
    index = b"SGIDX100" + digest + struct.pack("<257Q", *stops)
    prior = [(2, 7), (8, 2), (31, 5)]
    opening = b"SGOPEN01" + digest + struct.pack("<I", len(prior))
    opening += b"".join(struct.pack("<II", *pair) for pair in prior)
    (FIXTURE / "table.bin").write_bytes(data)
    (FIXTURE / "buckets.idx").write_bytes(index)
    fences = []
    for begin, end in zip(stops, stops[1:]):
        for at in range(begin, end, 128):
            fences.append(ordered[min(at + 128, end) - 1][0])
    (FIXTURE / "buckets.idx.blocks").write_bytes(
        b"SGBLK128" + digest + b"".join(struct.pack("<Q", key) for key in fences))
    (FIXTURE / "opening.bin").write_bytes(opening)
    return n, distribution, prior


def oracle(distribution, user, prompt, length, seed, prior):
    answer = []
    previous_reply = BOS
    for _ in range(length):
        keys = [(3 << 36) | (signature(user) << 18) | previous_reply,
                (2 << 36) | (prompt[-2] << 18) | prompt[-1],
                (1 << 36) | prompt[-1], 0]
        support = []
        for order, key in enumerate(keys):
            support = distribution.get(key, [])
            mass = sum(count for _, count in support)
            if order == 0 and mass < 4:
                if previous_reply == BOS and prior:
                    support = prior
                    break
                continue
            if mass:
                break
        assert support
        if seed == 0:
            token = min(support, key=lambda pair: (-pair[1], pair[0]))[0]
        else:
            seed = seed * 48271 % 2147483647
            ticket = seed % sum(count for _, count in support)
            for token, count in support:
                ticket -= count
                if ticket < 0:
                    break
        answer.append(token)
        prompt = [*prompt, token]
        previous_reply = token
    return answer


def invoke(binary, n, user, prompt, length, seed, opening=False,
           table="table.bin", index="buckets.idx"):
    args = [str(ROOT / binary), str(FIXTURE / table), str(FIXTURE / index),
            str(n), ",".join(map(str, user)), ",".join(map(str, prompt)),
            str(length), str(seed), "4"]
    if opening:
        args.append(str(FIXTURE / "opening.bin"))
    return subprocess.run(args, capture_output=True, text=True, timeout=30)


def main():
    binaries = sys.argv[1:] or ["stock-local", "cached-local"]
    n, distribution, prior = fixtures()
    cases = []
    started = time.time()
    for user in ([7, 11, 17], [9, 10], [400, 401]):
        for seed in (0, 77, 2147483646):
            for length, opening in ((8, False), (64, False), (64, True), (256, True)):
                prompt = [1, 2, 3] if user != [400, 401] else [999, 998]
                expected = oracle(distribution, user, prompt, length, seed,
                                  prior if opening else [])
                for binary in binaries:
                    result = invoke(binary, n, user, prompt, length, seed, opening)
                    assert result.returncode == 0, (binary, result.stderr)
                    actual = [int(x) for x in result.stdout.split()]
                    assert actual == expected, (binary, user, seed, length, opening)
                cases.append({"user": user, "seed": seed, "length": length,
                              "opening_prior": opening, "matched": True})
    malformed = []
    data = (FIXTURE / "table.bin").read_bytes()
    (FIXTURE / "short.bin").write_bytes(data[:-1])
    bad = bytearray(data)
    bad[0] ^= 1
    (FIXTURE / "magic.bin").write_bytes(bad)
    index = bytearray((FIXTURE / "buckets.idx").read_bytes())
    index[40:48] = struct.pack("<Q", 1)
    (FIXTURE / "bad-index.idx").write_bytes(index)
    invalid = [dict(table="short.bin"), dict(table="magic.bin"),
               dict(index="bad-index.idx"), dict(length=0), dict(length=257),
               dict(seed=2147483647), dict(user=[BOS]), dict(prompt=[1])]
    for override in invalid:
        kwargs = dict(n=n, user=[9, 10], prompt=[1, 2], length=8, seed=77)
        kwargs.update(override)
        for binary in binaries:
            result = invoke(binary, **kwargs)
            assert result.returncode != 0, (binary, override)
        malformed.append({"input": override, "both_rejected": True})
    receipt = {"schema": "counts-cache-fixture-v1", "rows": n,
               "binaries": {binary: hashlib.sha256((ROOT / binary).read_bytes()).hexdigest()
                            for binary in binaries},
               "fixture_sha256": hashlib.sha256(data).hexdigest(),
               "matched_sequences": len(cases),
               "tokens_compared_per_binary": sum(x["length"] for x in cases),
               "malformed_rejections_per_binary": len(malformed),
               "cases": cases, "malformed": malformed,
               "wall_seconds": time.time() - started,
               "scope": "Independent finite oracle tests; no formal equivalence or speed guarantee."}
    output_name = "fixture-receipt.json" if binaries == ["stock-local", "cached-local"] else "block-fixture-receipt.json"
    (ROOT / output_name).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items()
                      if key not in ("cases", "malformed")}, indent=2))


if __name__ == "__main__":
    main()
