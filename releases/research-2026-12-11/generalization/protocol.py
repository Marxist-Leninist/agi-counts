"""Shared, dependency-free Counts generalization protocol definitions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROTOCOL_VERSION = "counts-generalization-v1"
TRACKS = (
    "counts_alone", "neural_alone", "hybrid", "context_ablated",
    "memory_ablated", "markov", "transformer", "count_memory_reference",
)
RETENTION_MODES = ("context_only", "persistent_memory", "weights_updated")
STRATA = (
    "copy/new_values", "copy/paraphrase", "select/order",
    "binding/new_values", "binding/distractors", "chain/new_values",
    "transform/composition", "memory/acquisition", "memory/retention",
    "memory/revision",
)
BASELINE_BPB = 8.0  # Fixed uniform model over the 256 possible UTF-8 bytes.


def canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: each row must be an object")
        rows.append(row)
    return rows


def render_prompt(row: dict) -> str:
    """Canonical byte-LM input. Adapters may use messages but must document it."""
    messages = row.get("messages")
    if messages:
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant: "
    return "user: " + row["prompt"] + "\nassistant: "


def normalized_output(text: str) -> str:
    # Only transport whitespace is removed. Case, punctuation, order and wording matter.
    return text.strip()


def composite_score(macro_exact_accuracy: float, bits_per_byte: float) -> float:
    loss_skill = max(0.0, min(1.0, 1.0 - bits_per_byte / BASELINE_BPB))
    return 50.0 * macro_exact_accuracy + 50.0 * loss_skill


def verified_manifest(dataset: Path) -> tuple[dict, str]:
    path = dataset / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Unsupported protocol version")
    for rel, expected in manifest["files_sha256"].items():
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("Unsafe path in manifest")
        if sha256_file(dataset / rel) != expected:
            raise ValueError(f"Dataset was changed after freezing: {rel}")
    return manifest, sha256_file(path)
