"""Train a CNT1 byte-count model from a contiguous training prefix."""
import argparse
import hashlib
import json
from pathlib import Path
from counts import fit_corpus


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--train-bytes", type=int, default=524288)
    p.add_argument("--source-sha256")
    a = p.parse_args()
    if a.train_bytes < 1:
        p.error("--train-bytes must be positive")
    with a.corpus.open("rb") as f:
        data = f.read(a.train_bytes)
    if len(data) != a.train_bytes:
        p.error("corpus is shorter than the requested training prefix")
    source_hash = None
    if a.source_sha256:
        with a.corpus.open("rb") as f:
            source_hash = hashlib.file_digest(f, "sha256").hexdigest()
        if source_hash != a.source_sha256.lower():
            p.error("corpus SHA-256 mismatch")
    model = fit_corpus(data)
    model.save(a.output)
    with a.output.open("rb") as f:
        output_hash = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps({"checkpoint_sha256": output_hash,
                      "source_sha256": source_hash, "train_bytes": len(data),
                      "train_prefix_sha256": hashlib.sha256(data).hexdigest(),
                      "table_entries_by_depth": [len(t) for t in model.tables],
                      "checkpoint_bytes": a.output.stat().st_size}, sort_keys=True))


if __name__ == "__main__":
    main()
