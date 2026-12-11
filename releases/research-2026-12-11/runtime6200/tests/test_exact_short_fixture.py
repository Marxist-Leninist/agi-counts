"""Synthetic format/scorer checks, not a model-quality benchmark."""
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

import zstandard

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("exact_short", ROOT / "inference6200" / "exact_short.py")
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def fixture(path):
    # Nine retained rows and nine training tokens; three unigram counts sum to 9.
    rows = {0: [(1, 4), (2, 3), (3, 2)],
            1: [(1, 2, 2), (1, 3, 1), (2, 1, 2), (3, 1, 1)],
            2: [(1, 2, 3, 1), (2, 1, 2, 1)]}
    header = reader.HDR.pack(b"CNTFLAT1", 9, 9, 201000, 8, 0.1, 0.05,
                             3, 4, 2, 0, 0, 0, 0, 0, 0, 0)
    z = zstandard.ZstdCompressor(level=3)
    compressed_header = z.compress(header)
    output = bytearray(compressed_header + bytes(512 - len(compressed_header)))
    index, position = [], 0
    for order, values in rows.items():
        words = [x for row in values for x in row]
        raw = struct.pack("<" + "I" * len(words), *words)
        encoded = z.compress(raw)
        key = list(values[0][:max(1, order)])
        key += [0] * (8 - len(key))
        index.append(reader.IDX.pack(len(output), position, len(encoded), len(words), order, *key, 0))
        output.extend(encoded)
        position += len(words)
    offset = len(output)
    output.extend(reader.SIDE.pack(0x184d2a50, 16 + 64 * len(index), b"CNTIDX01", len(index)))
    output.extend(b"".join(index))
    output.extend(reader.SIDE.pack(0x184d2a50, 16, b"CNTLOC01", offset))
    path.write_bytes(output)
    return rows


def direct_score(rows, context, token, decoder):
    counts = dict(rows[0])
    prior = (counts.get(token, 0) + 0.1) / (9 + 0.1 * 201000)
    matches = []
    for order in range(min(8, len(context)), 0, -1):
        key = tuple(context[-order:][::-1])
        group = [r for r in rows.get(order, []) if r[:order] == key]
        total = sum(r[-1] for r in group)
        count = sum(r[-1] for r in group if r[-2] == token)
        if total:
            if decoder == "fast":
                return 0.95 * count / total + 0.05 * prior
            matches.append((count, total))
    if decoder != "fast":
        tau = {"cascade96": 96.0, "cascade128": 128.0}[decoder]
        for count, total in reversed(matches):
            prior = (count + tau * prior) / (total + tau)
    return prior


class ReaderFixtureTests(unittest.TestCase):
    def test_indexed_scores_equal_direct_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.cntflat.zst"
            rows = fixture(path)
            model = reader.ExactCounts(path, 9)
            try:
                for context in ([], [1], [2], [3], [2, 1], [1, 2], [99, 99]):
                    for target in (0, 1, 2, 3, 10):
                        for decoder in ("fast", "cascade96", "cascade128"):
                            self.assertAlmostEqual(model.score(context, target, decoder),
                                                   direct_score(rows, context, target, decoder), places=14)
                self.assertEqual(sum(model.uni), 9)
            finally:
                model.close()

    def test_wrong_expected_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.cntflat.zst"
            fixture(path)
            with self.assertRaises(ValueError):
                reader.ExactCounts(path, 10)

    def test_corrupt_locator_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixture.cntflat.zst"
            fixture(path)
            data = bytearray(path.read_bytes())
            data[-16] ^= 1
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                reader.ExactCounts(path, 9)


if __name__ == "__main__":
    unittest.main()
