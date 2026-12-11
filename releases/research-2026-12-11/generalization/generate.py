#!/usr/bin/env python3
"""Generate deterministic, frozen train/dev/test and online memory episodes."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from protocol import BASELINE_BPB, PROTOCOL_VERSION, STRATA, canonical_json, sha256_file, write_jsonl

SPLITS = ("train", "dev", "test")
COPY_TEMPLATES = {
    "train": ["Reply with exactly this value: {value}", "Output only {value}"],
    "dev": ["Your entire response must be {value}", "Return the value {value}, with nothing else"],
    "test": ["The sole content of your answer should be {value}", "Give {value} as your complete answer"],
}
OPERATIONS = {
    "reverse": "reverse the list",
    "rotate_left": "move the first item to the end",
    "repeat_each": "repeat each item twice",
}
COMPOSITIONS = {
    # Every primitive is taught alone; selected pairs remain unseen until evaluation.
    "train": [("reverse",), ("rotate_left",), ("repeat_each",), ("reverse", "reverse")],
    "dev": [("reverse", "repeat_each"), ("rotate_left", "reverse")],
    "test": [("reverse", "rotate_left"), ("repeat_each", "rotate_left"),
             ("rotate_left", "repeat_each"), ("repeat_each", "reverse", "rotate_left")],
}


def transform(items: list[str], operations: tuple[str, ...]) -> list[str]:
    out = list(items)
    for operation in operations:
        if operation == "reverse":
            out = out[::-1]
        elif operation == "rotate_left":
            out = out[1:] + out[:1]
        elif operation == "repeat_each":
            out = [item for item in out for _ in range(2)]
        else:
            raise ValueError(operation)
    return out


def make_pools(seed: int, pool_size: int = 1024) -> dict[str, list[str]]:
    rng = random.Random(seed)
    seen: set[str] = set()
    pools = {}
    alphabet = "abcdefghjkmnpqrstuvwxyz"
    for split in SPLITS:
        values = []
        while len(values) < pool_size:
            value = "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 8)))
            if value not in seen:
                values.append(value)
                seen.add(value)
        pools[split] = values
    return pools


def generate(destination: Path, seed: int = 20261211, train_n: int = 96,
             dev_n: int = 24, test_n: int = 48) -> dict:
    if any(n <= 0 for n in (train_n, dev_n, test_n)):
        raise ValueError("All split counts must be positive")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Destination must be absent or empty; frozen datasets are never overwritten")
    destination.mkdir(parents=True, exist_ok=True)
    counts = dict(zip(SPLITS, (train_n, dev_n, test_n)))
    pools = make_pools(seed, max(1024, max(counts.values()) * 2 + 32))
    hashes = {}
    row_counts = {}

    for split_i, split in enumerate(SPLITS):
        rng = random.Random(seed + (split_i + 1) * 100003)
        examples: list[dict] = []
        events: list[dict] = []
        online_queries: list[dict] = []

        def add(stratum: str, prompt: str, answer: str, values: list[str], **metadata: object) -> dict:
            identifier = f"{split}-{len(examples):06d}"
            row = {"id": identifier, "split": split, "stratum": stratum,
                   "prompt": prompt, "answer": answer, "values": values, **metadata}
            examples.append(row)
            return row

        for i in range(counts[split]):
            # Unique anchors avoid duplicate copy prompts within a split.
            a, b = pools[split][2 * i:2 * i + 2]
            c, d, e, f, g, h, j, k = rng.sample([v for v in pools[split] if v not in (a, b)], 8)
            common = COPY_TEMPLATES["train"][i % 2]
            add("copy/new_values", common.format(value=a), a, [a], template_id=f"copy-train-{i % 2}")
            template = COPY_TEMPLATES[split][i % 2]
            add("copy/paraphrase", template.format(value=b), b, [b], template_id=f"copy-{split}-{i % 2}")

            ordered = rng.sample([a, b, c, d], 4)
            index = i % 4
            position = ("first", "second", "third", "fourth")[index]
            add("select/order", f"List: {', '.join(ordered)}. Return only the {position} item.",
                ordered[index], ordered, requested_position=index)

            pairs = [(a, b), (c, d), (e, f)]
            rng.shuffle(pairs)
            target_key = pairs[i % 3][0]
            answer = dict(pairs)[target_key]
            facts = "; ".join(f"{key} contains {value}" for key, value in pairs)
            add("binding/new_values", f"Facts: {facts}. What does {target_key} contain? Return only its value.",
                answer, [v for pair in pairs for v in pair])

            noise = rng.sample([value for value in pools[split] if value not in (g, h)], 24)
            target_at = i % 13
            distractor_facts = [f"{noise[z]} contains {noise[z + 1]}" for z in range(0, 24, 2)]
            distractor_facts.insert(target_at, f"{g} contains {h}")
            add("binding/distractors", "Facts: " + "; ".join(distractor_facts)
                + f". What does {g} contain? Return only its value.", h, [g, h] + noise,
                distractor_count=12, target_position=target_at)

            chain_facts = [f"{a} points to {b}", f"{b} points to {c}", f"{c} points to {d}",
                           f"{e} points to {f}", f"{g} points to {h}"]
            rng.shuffle(chain_facts)
            steps = 1 + i % 3
            add("chain/new_values", "Facts: " + "; ".join(chain_facts)
                + f". Starting at {a}, follow exactly {steps} link(s). Return only the final value.",
                [b, c, d][steps - 1], [a, b, c, d, e, f, g, h], steps=steps)

            operations = COMPOSITIONS[split][i % len(COMPOSITIONS[split])]
            items = [a, b, c, d][:3 + i % 2]
            instruction = "; then ".join(OPERATIONS[operation] for operation in operations)
            add("transform/composition", f"List: {', '.join(items)}. In order, {instruction}. "
                "Return the resulting items separated by single spaces.",
                " ".join(transform(items, operations)), items, operations=list(operations))

            # A fresh memory namespace per episode. The fact occurs exactly once before revision.
            episode_id = f"{split}-episode-{i:05d}"
            memory_key, old_value, new_value = j, k, a
            messages = [{"role": "user", "content": f"Remember: the code for {memory_key} is {old_value}."}]
            events.append({"episode_id": episode_id, "event": "reset", "event_index": 0})
            events.append({"episode_id": episode_id, "event": "write", "event_index": 1,
                           "content": messages[0]["content"]})
            event_index = 2

            def probe(stage: str, expected: str, distractor_count: int, fact_exposures: int) -> None:
                nonlocal event_index
                query = f"What is the code for {memory_key}? Return only the current code."
                row = add(f"memory/{stage}", query, expected, [memory_key, old_value, new_value],
                          episode_id=episode_id, event_index=event_index,
                          distractor_count=distractor_count, fact_exposures=fact_exposures,
                          messages=[dict(m) for m in messages] + [{"role": "user", "content": query}])
                events.append({"episode_id": episode_id, "event": "probe", "event_index": event_index,
                               "id": row["id"], "content": query, "stage": stage})
                online_queries.append({"id": row["id"], "episode_id": episode_id,
                                       "event_index": event_index, "prompt": query, "stratum": row["stratum"]})
                event_index += 1

            probe("acquisition", old_value, 0, 1)
            noise_values = rng.sample([v for v in pools[split] if v not in (memory_key, old_value, new_value)], 64)
            for n in range(32):
                noise_text = f"Unrelated record: {noise_values[2*n]} has tag {noise_values[2*n+1]}."
                messages.append({"role": "user", "content": noise_text})
                events.append({"episode_id": episode_id, "event": "distractor", "event_index": event_index,
                               "content": noise_text})
                event_index += 1
                if n + 1 in (8, 32):
                    probe("retention", old_value, n + 1, 1)
            correction = f"Correction: the code for {memory_key} is now {new_value}; the previous code is obsolete."
            messages.append({"role": "user", "content": correction})
            events.append({"episode_id": episode_id, "event": "write", "event_index": event_index,
                           "content": correction})
            event_index += 1
            probe("revision", new_value, 32, 2)

        prompts = [{key: value for key, value in row.items() if key in ("id", "prompt", "messages")}
                   for row in examples]
        labels = [{key: value for key, value in row.items()
                   if key in ("id", "answer", "stratum", "distractor_count")} for row in examples]
        files = {f"{split}/prompts.jsonl": prompts, f"{split}/labels.jsonl": labels,
                 f"{split}/audit.jsonl": examples, f"{split}/episode_events.jsonl": events,
                 f"{split}/episode_queries.jsonl": online_queries}
        if split == "train":
            files[f"{split}/training.jsonl"] = examples
        for rel, rows in files.items():
            write_jsonl(destination / rel, rows)
            hashes[rel] = sha256_file(destination / rel)
        row_counts[split] = len(examples)

    manifest = {
        "protocol_version": PROTOCOL_VERSION, "seed": seed, "rows": row_counts,
        "samples_per_base_stratum": counts, "strata": list(STRATA),
        "value_pools": pools, "copy_templates": COPY_TEMPLATES,
        "composition_sequences": {s: [list(ops) for ops in COMPOSITIONS[s]] for s in SPLITS},
        "normalization": "strip only leading and trailing whitespace; otherwise exact",
        "reference_loss": {"name": "uniform_utf8_byte_256", "bits_per_byte": BASELINE_BPB,
                           "includes_eos": False},
        "combined_index": "50 * macro_stratum_exact_accuracy + 50 * clip(1 - gold_bpb / 8, 0, 1)",
        "retention_probe_distractor_counts": [0, 8, 32],
        "gold_policy": "Only train/training.jsonl may be used to fit; dev may tune; test labels and audit are evaluator-only.",
        "files_sha256": hashes,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"dataset": str(destination), "rows": row_counts,
            "manifest_sha256": sha256_file(destination / "manifest.json")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--train-per-stratum", type=int, default=96)
    parser.add_argument("--dev-per-stratum", type=int, default=24)
    parser.add_argument("--test-per-stratum", type=int, default=48)
    args = parser.parse_args()
    print(json.dumps(generate(args.output, args.seed, args.train_per_stratum,
                              args.dev_per_stratum, args.test_per_stratum), indent=2))


if __name__ == "__main__":
    main()
