"""AGI Counts: sparse byte backoff, causal suffix retrieval, and rare-context gating."""
import argparse
from collections import Counter
import math
import random
import struct
import sys

VOCABULARY = 256
ALPHA = (256.0, 256.0, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125, 0.125)
BETA = 4.0
MAX_DEPTH = 8
MAX_KEY = (1 << 64) - 1
HEADER = struct.Struct("<4sI")
CONTEXT = struct.Struct("<BQIH")
ENTRY = struct.Struct("<BI")
DEFAULT_MODE = "retrieval-temperature"
MODES = ("native", "retrieval", "temperature", DEFAULT_MODE,
         "gated-anti", "retrieval-gated-anti", "naive-anti")

def read_exact(stream, n):
    value = stream.read(n)
    if len(value) != n:
        raise ValueError("truncated CNT1")
    return value


def fit_corpus(data):
    """Tally preceding byte strings of lengths 0–8 with no virtual padding."""
    tables = [{} for _ in ALPHA]
    rolling = 0
    masks = tuple((1 << (8 * d)) - 1 for d in range(MAX_DEPTH + 1))
    for i, b in enumerate(data):
        for d in range(min(i, MAX_DEPTH) + 1):
            k = rolling & masks[d]
            tbl = tables[d]
            if k not in tbl:
                tbl[k] = {}
            counts = tbl[k]
            counts[b] = counts.get(b, 0) + 1
        rolling = ((rolling << 8) | b) & MAX_KEY
    return Counts([{k: (sum(c.values()), tuple(sorted(c.items())))
                    for k, c in table.items()} for table in tables])


def retrieval_followers(prefix):
    """Count followers after longest repeated suffix of 9–32 already-seen bytes."""
    i = len(prefix)
    for length in range(min(32, i - 1), 8, -1):
        needle = prefix[i - length:]
        found = prefix.find(needle, 0, i - 1)  # exclude matches with no seen follower
        if found < 0:
            continue
        followers = Counter()
        while found >= 0:
            followers[prefix[found + length]] += 1
            found = prefix.find(needle, found + 1, i - 1)
        return followers, length
    return Counter(), 0


class Counts:
    def __init__(self, tables):
        if len(tables) != MAX_DEPTH + 1:
            raise ValueError("expected nine count tables")
        self.tables = tables

    @classmethod
    def load(cls, path):
        tables = [{} for _ in ALPHA]
        with open(path, "rb") as f:
            magic, size = HEADER.unpack(read_exact(f, HEADER.size))
            if magic != b"CNT1":
                raise ValueError("not a CNT1 checkpoint")
            for _ in range(size):
                d, k, n, distinct = CONTEXT.unpack(read_exact(f, CONTEXT.size))
                if d > MAX_DEPTH or k >= 1 << (8 * d) or not 0 < distinct <= VOCABULARY:
                    raise ValueError("invalid CNT1 context")
                if k in tables[d]:
                    raise ValueError("duplicate CNT1 context")
                entries = tuple(ENTRY.unpack(read_exact(f, ENTRY.size)) for _ in range(distinct))
                if len({b for b, _ in entries}) != distinct or any(c == 0 for _, c in entries) or sum(c for _, c in entries) != n:
                    raise ValueError("invalid CNT1 follower counts")
                tables[d][k] = n, entries
            if f.read(1):
                raise ValueError("unexpected trailing CNT1 data")
        return cls(tables)

    def save(self, path):
        """Write deterministic CNT1; refuse to replace another checkpoint."""
        with open(path, "xb") as f:
            f.write(HEADER.pack(b"CNT1", sum(map(len, self.tables))))
            for d, table in enumerate(self.tables):
                for k, (n, entries) in sorted(table.items()):
                    f.write(CONTEXT.pack(d, k, n, len(entries)))
                    for b, c in entries:
                        f.write(ENTRY.pack(b, c))

    def native(self, prefix, max_depth=MAX_DEPTH):
        """Return the native distribution and support of the exact 8-byte context."""
        p = [1.0 / VOCABULARY] * VOCABULARY
        support8 = 0
        k = 0
        for d in range(min(max_depth, len(prefix)) + 1):
            if d:
                k |= prefix[-d] << (8 * (d - 1))
            z = self.tables[d].get(k)
            if z is None:  # exact reference semantics: no update for missing key
                continue
            n, entries = z
            if d == MAX_DEPTH:
                support8 = n
            a = ALPHA[d] + BETA * len(entries)
            den = n + a
            scale = a / den
            p = [v * scale for v in p]
            for byte, count in entries:
                p[byte] += count / den
        return p, support8

    def predict(self, prefix, mode=DEFAULT_MODE):
        """Predict a distribution over 256 bytes using observed prefix bytes only."""
        if mode not in MODES:
            raise ValueError("unknown prediction mode")
        p, support8 = self.native(prefix)
        if mode in ("retrieval", DEFAULT_MODE, "retrieval-gated-anti"):
            followers, _ = retrieval_followers(prefix)
            n = followers.total()
            if n:
                mix = 0.5 * n / (n + 3.0)
                p = [(1.0 - mix) * v for v in p]
                for b, c in followers.items():
                    p[b] += mix * (c / n)
        if support8 > 3:
            return p
        if mode in ("temperature", DEFAULT_MODE):
            return anti_temperature(p, 0.65)
        if mode in ("gated-anti", "retrieval-gated-anti"):
            return self.sibling_contrast(prefix, p)
        if mode == "naive-anti":
            p6, _ = self.native(prefix, 6)
            p0, _ = self.native(prefix, 0)
            return _log_correct(p, (math.log(a/b) for a, b in zip(p0, p6)), 0.5)
        return p

    def sibling_contrast(self, prefix, p):
        for d in range(min(MAX_DEPTH, len(prefix)), 2, -1):
            k = int.from_bytes(prefix[-d:], "big")
            child = self.tables[d].get(k)
            if child is not None:
                parent = self.tables[d - 1].get(k & ((1 << (8 * (d - 1))) - 1))
                break
        else:
            return p
        if parent is None:
            return p
        nc, cc = child
        np, cp = parent
        ns = np - nc
        if nc <= 0 or ns <= 0:
            return p
        siblings = Counter(dict(cp))
        siblings.subtract(dict(cc))
        if any(v < 0 for v in siblings.values()):
            return p  # a structurally inconsistent external checkpoint
        q, _ = self.native(prefix, d - 2)
        correction = (math.log(v / ((siblings[b] + 16 * v) / (ns + 16))) for b, v in enumerate(q))
        trust = nc / (nc + 3) * ns / (ns + 16)
        return _log_correct(p, correction, 0.5 * trust)


def _log_correct(p, corrections, scale):
    bound = math.log(4)
    q = [v * math.exp(scale * max(-bound, min(bound, c))) for v, c in zip(p, corrections)]
    z = sum(q)
    return [v / z for v in q]


def anti_temperature(p, exponent):
    """Flatten a distribution with exponent in (0,1); preserve support."""
    if not 0 < exponent <= 1:
        raise ValueError("exponent must be in (0,1]")
    q = [v ** exponent for v in p]
    z = sum(q)
    return [v / z for v in q]


def generate(model, prompt, length, mode, seed):
    """Sample continuation bytes (not necessarily valid UTF-8)."""
    rng = random.Random(seed)
    prefix = bytearray(prompt)
    for _ in range(length):
        p = model.predict(prefix, mode)
        prefix.append(rng.choices(range(VOCABULARY), weights=p, k=1)[0])
    return bytes(prefix[len(prompt):])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--generate", type=int, default=64, metavar="BYTES")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE,
                        help="temperature flattens; gated-anti uses sibling counter-evidence (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--raw", action="store_true", help="write raw continuation bytes instead of UTF-8 with replacement")
    args = parser.parse_args()
    if args.generate < 0:
        parser.error("--generate must be nonnegative")
    model = Counts.load(args.checkpoint)
    result = generate(model, args.prompt.encode("utf-8"), args.generate, args.mode, args.seed)
    if args.raw:
        sys.stdout.buffer.write(result)
    else:
        print(result.decode("utf-8", errors="replace"))


if __name__ == "__main__":
    main()
