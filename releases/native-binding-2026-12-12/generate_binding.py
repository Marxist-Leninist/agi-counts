#!/usr/bin/env python3
"""Freeze a one-native-token binding task. Requires tiktoken; no model calls.

All prompt token positions remain eligible. Labels/category/record metadata are
evaluator fields and must not be passed to the model. No ID parser is needed by
the model: record formatting belongs only to the dataset generator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

KEYS = ("alpha", "beta", "gamma", "delta")
FACTS = ("{key} has value {value}.", "The value of {key} is {value}.")
TRAIN_Q = (
    "Return the value for {key}.",
    "Give the value of {key}.",
    "What value belongs to {key}?",
    "Reply with {key}'s value.",
)
DEV_Q = ("Return the value of {key}.", "Give the value for {key}.")
TEST_Q = ("Reply with the value of {key}.", "What is the value for {key}?")

def digest(b):
    return hashlib.sha256(b).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))

def make_prompt(records, key, fact_template, query_template, pads):
    facts = " ".join(fact_template.format(key=k, value=v) for k, v in records)
    question = query_template.format(key=key)
    padding = "\nIgnore padding:" + " pad" * pads if pads else ""
    return "User: " + facts + "\n" + question + padding + "\nAssistant:"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=620011)
    ap.add_argument("--train", type=int, default=1024)
    ap.add_argument("--dev", type=int, default=256)
    ap.add_argument("--test", type=int, default=512)
    args = ap.parse_args()
    if min(args.train, args.dev, args.test) < 16 or args.test % 4:
        raise ValueError("At least 16 examples per split; test count divisible by four")
    if args.output.exists():
        raise FileExistsError("Dataset output already exists; preserve the frozen split")
    import tiktoken
    enc = tiktoken.get_encoding("o200k_base")
    rng = random.Random(args.seed)
    template_text = " ".join(KEYS + FACTS + TRAIN_Q + DEV_Q + TEST_Q) + " User Assistant Ignore padding pad has is value belongs with of for"
    forbidden = set(re.findall(r"[a-z]+", template_text.lower()))
    pool = []
    for token in range(enc.n_vocab):
        try:
            text = enc.decode_single_token_bytes(token).decode("utf8")
        except (KeyError, UnicodeDecodeError):
            continue
        if re.fullmatch(r" [a-z]{3,10}", text) and text.strip() not in forbidden:
            if enc.encode_ordinary(text) == [token]:
                pool.append((text.strip(), token))
    pool.sort()
    rng.shuffle(pool)
    if len(pool) < 224:
        raise RuntimeError("Insufficient one-token value pool")
    pools = {"train": pool[:128], "dev": pool[128:160], "test": pool[160:224]}
    tokens_by_word = dict(pool)
    all_rows = {}
    seen_prompts = set()
    for split, number in (("train", args.train), ("dev", args.dev), ("test", args.test)):
        rows = []
        for i in range(number):
            # Target position is exactly balanced; label identity is independent.
            target_position = i % 4
            while True:
                keys = list(KEYS)
                rng.shuffle(keys)
                values = rng.sample([v for v, _ in pools[split]], 4)
                records = list(zip(keys, values))
                query_key = keys[target_position]
                answer = values[target_position]
                fact_template = FACTS[rng.randrange(len(FACTS))]
                if split == "train":
                    category = "train"
                    query_template = TRAIN_Q[rng.randrange(len(TRAIN_Q))]
                    pads = rng.choice((0, 2, 4, 6))
                elif split == "dev":
                    category = "new_values" if (i // 4) % 2 == 0 else "new_wording"
                    qs = TRAIN_Q if category == "new_values" else DEV_Q
                    query_template = qs[rng.randrange(len(qs))]
                    pads = rng.choice((0, 2, 4, 6))
                else:
                    category = ("new_values", "new_wording", "distance_8", "distance_32")[i // (number // 4)]
                    qs = TEST_Q if category == "new_wording" else TRAIN_Q
                    query_template = qs[rng.randrange(len(qs))]
                    pads = 8 if category == "distance_8" else 32 if category == "distance_32" else rng.choice((0, 2, 4, 6))
                prompt = make_prompt(records, query_key, fact_template, query_template, pads)
                if prompt not in seen_prompts:
                    seen_prompts.add(prompt)
                    break
            tokens = enc.encode_ordinary(prompt)
            target = tokens_by_word[answer]
            if target not in tokens or any(t >= 201000 for t in tokens):
                raise AssertionError("Native target missing or vocabulary incompatible")
            rows.append({"id": f"{split}-{i:06d}", "split": split,
                         "category": category, "prompt": prompt, "tokens": tokens,
                         "target": target, "answer": enc.decode([target]),
                         "prompt_sha256": digest(prompt.encode()),
                         "audit": {"records": records, "query_key": query_key,
                                   "target_position": target_position,
                                   "fact_template": fact_template, "query_template": query_template,
                                   "padding_tokens": pads}})
        all_rows[split] = rows
    train_ids = {t for row in all_rows["train"] for t in row["tokens"]}
    for split in ("dev", "test"):
        if any(t in train_ids for _, t in pools[split]):
            raise AssertionError("A held-out value token appears in a training prompt")
    # Paired interventions are diagnostic controls, not extra independent cases.
    controls = []
    for original in all_rows["test"]:
        a = original["audit"]
        records = a["records"]
        for kind, changed in (("permuted_records", records[1:] + records[:1]),
                              ("target_record_removed", [r for r in records if r[0] != a["query_key"]])):
            prompt = make_prompt(changed, a["query_key"], a["fact_template"], a["query_template"], a["padding_tokens"])
            tokens = enc.encode_ordinary(prompt)
            if kind == "target_record_removed" and original["target"] in tokens:
                raise AssertionError("Removal control retained answer token")
            controls.append({"id": original["id"] + "-" + kind, "split": "control",
                             "category": kind, "parent_id": original["id"],
                             "prompt": prompt, "tokens": tokens, "target": original["target"],
                             "answer": original["answer"], "prompt_sha256": digest(prompt.encode())})
    args.output.mkdir(parents=True)
    files = {}
    for split, rows in all_rows.items():
        write_jsonl(args.output / f"{split}.jsonl", rows)
    write_jsonl(args.output / "controls.jsonl", controls)
    dump(args.output / "value_pools.json", {k: [{"text": s, "token": t} for s, t in v] for k, v in pools.items()})
    for p in sorted(args.output.iterdir()):
        files[p.name] = {"sha256": digest(p.read_bytes()), "bytes": p.stat().st_size}
    manifest = {"schema": "counts-native-binding-v1", "seed": args.seed,
                "generator_sha256": digest(Path(__file__).read_bytes()), "tokenizer": "o200k_base",
                "counts_native_vocabulary_size": 201000,
                "task": "Select one native token from all prompt positions by binding a requested label to its value",
                "counts": {k: len(v) for k, v in all_rows.items()}, "paired_controls": len(controls),
                "max_prompt_tokens": max(len(r["tokens"]) for rows in all_rows.values() for r in rows),
                "keys_seen_in_training": list(KEYS), "heldout_value_tokens_absent_from_training": True,
                "train_query_templates": TRAIN_Q, "dev_query_templates": DEV_Q, "test_query_templates": TEST_Q,
                "permutation_policy": "Record order and query label vary; target position balanced in blocks of four",
                "outputs": "Exactly one native token. This does not evaluate multi-token answers or stopping.",
                "count_cache_contract": "Cache actual Counts probabilities for unique prompt tokens and the unrestricted native argmax. Cache construction need not read target labels.",
                "files": files}
    dump(args.output / "manifest.json", manifest)
    print(json.dumps({"manifest_sha256": digest((args.output / "manifest.json").read_bytes()),
                      "counts": manifest["counts"], "controls": len(controls),
                      "max_prompt_tokens": manifest["max_prompt_tokens"]}, sort_keys=True))

if __name__ == "__main__":
    main()
