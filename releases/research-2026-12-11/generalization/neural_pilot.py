#!/usr/bin/env python3
"""Bounded GRU/count-memory reference pilot. Requires torch; no pretrained assets."""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import resource
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from baselines import ByteMarkov
from evaluate import evaluate_run, rank_results
from protocol import read_jsonl, render_prompt, sha256_file, verified_manifest, write_jsonl


class TinyGRU(nn.Module):
    def __init__(self, embedding: int = 16, hidden: int = 32):
        super().__init__()
        self.embedding = nn.Embedding(257, embedding, padding_idx=256)
        self.gru = nn.GRU(embedding, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 256)

    def forward(self, tokens):
        states, _ = self.gru(self.embedding(tokens))
        return self.head(states)

    def prefix(self, prefixes: list[bytes]):
        lengths = [len(prefix) for prefix in prefixes]
        tokens = torch.full((len(prefixes), max(lengths)), 256, dtype=torch.long)
        for i, prefix in enumerate(prefixes):
            tokens[i, :len(prefix)] = torch.tensor(list(prefix))
        packed = pack_padded_sequence(self.embedding(tokens), lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.head(hidden[-1]), hidden

    def step(self, tokens, hidden):
        states, hidden = self.gru(self.embedding(tokens[:, None]), hidden)
        return self.head(states[:, 0]), hidden


def training_batch(rows: list[dict], context_bytes: int):
    sequences = []
    targets = []
    exposure_bytes = 0
    answer_bytes = 0
    for row in rows:
        prefix = render_prompt(row).encode("utf-8")[-context_bytes:]
        answer = row["answer"].encode("utf-8") + b"\n"
        sequences.append(prefix + answer[:-1])
        targets.append([-100] * (len(prefix) - 1) + list(answer))
        exposure_bytes += len(prefix) + len(answer)
        answer_bytes += len(answer)
    max_length = max(map(len, sequences))
    x = torch.full((len(rows), max_length), 256, dtype=torch.long)
    y = torch.full((len(rows), max_length), -100, dtype=torch.long)
    for i, (sequence, target) in enumerate(zip(sequences, targets)):
        x[i, :len(sequence)] = torch.tensor(list(sequence))
        y[i, :len(target)] = torch.tensor(target)
    return x, y, exposure_bytes, answer_bytes


class CountMemory:
    """Static byte Markov counts plus a prompt-only cache. No symbolic executor."""
    def __init__(self, static: ByteMarkov, prefix: bytes, cache_weight: float = .5):
        self.static = static
        self.cache_weight = cache_weight
        self.cache = ByteMarkov(static.order, static.alpha)
        if cache_weight:
            self.cache.fit([prefix])

    @staticmethod
    def probabilities(model: ByteMarkov, context: bytes):
        counts, total = model.distribution(context)
        return torch.tensor([(counts.get(b, 0) + model.alpha) / total for b in range(256)], dtype=torch.float64)

    def distribution(self, context: bytes):
        static = self.probabilities(self.static, context)
        if not self.cache_weight:
            return static
        return (1 - self.cache_weight) * static + self.cache_weight * self.probabilities(self.cache, context)


def prefix_for(row: dict, context_bytes: int, ablated: bool = False) -> bytes:
    # An intentionally severe, explicit control: all prompt content is removed.
    return b"assistant: " if ablated else render_prompt(row).encode("utf-8")[-context_bytes:]


@torch.no_grad()
def gold_probabilities(model: TinyGRU, rows: list[dict], labels: dict[str, str], static: ByteMarkov,
                       context_bytes: int, cache_weight: float, ablated: bool = False,
                       batch_size: int = 16):
    output = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prefixes = [prefix_for(row, context_bytes, ablated) for row in batch]
        answers = [labels[row["id"]].encode("utf-8") for row in batch]
        sequences = [prefix + answer[:-1] for prefix, answer in zip(prefixes, answers)]
        tokens = torch.full((len(batch), max(map(len, sequences))), 256, dtype=torch.long)
        for i, sequence in enumerate(sequences):
            tokens[i, :len(sequence)] = torch.tensor(list(sequence))
        logits = model(tokens).double()
        for i, (row, prefix, answer) in enumerate(zip(batch, prefixes, answers)):
            positions = logits[i, len(prefix) - 1:len(prefix) - 1 + len(answer)]
            neural = positions.softmax(-1).gather(1, torch.tensor(list(answer))[:, None]).flatten()
            memory = CountMemory(static, prefix, cache_weight)
            memory_probs = []
            context = prefix
            for byte in answer:
                memory_probs.append(memory.distribution(context)[byte].item())
                context += bytes([byte])
            output[row["id"]] = (neural, torch.tensor(memory_probs, dtype=torch.float64))
    return output


@torch.no_grad()
def generate_outputs(model: TinyGRU, rows: list[dict], static: ByteMarkov, context_bytes: int,
                     memory_weight: float, cache_weight: float, max_output_bytes: int,
                     ablated: bool = False, batch_size: int = 32):
    output = {}
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prefixes = [prefix_for(row, context_bytes, ablated) for row in batch]
        contexts = list(prefixes)
        memories = [CountMemory(static, prefix, cache_weight) for prefix in prefixes]
        logits, hidden = model.prefix(prefixes)
        generated = [bytearray() for _ in batch]
        done = [False] * len(batch)
        for _ in range(max_output_bytes):
            probabilities = logits.double().softmax(-1)
            if memory_weight:
                count_probabilities = torch.stack([memory.distribution(context)
                                                   for memory, context in zip(memories, contexts)])
                probabilities = (1 - memory_weight) * probabilities + memory_weight * count_probabilities
            next_bytes = probabilities.argmax(-1)
            for i, byte in enumerate(next_bytes.tolist()):
                if done[i]:
                    continue
                if byte == 10:
                    done[i] = True
                else:
                    generated[i].append(byte)
                    contexts[i] += bytes([byte])
            if all(done):
                break
            logits, hidden = model.step(next_bytes, hidden)
        output.update({row["id"]: text.decode("utf-8", errors="replace") for row, text in zip(batch, generated)})
    return output


def score_mode(model, static, prompts, labels, args, output, common, mode, memory_weight,
               cache_weight=.5, ablated=False):
    mode_dir = output / mode
    mode_dir.mkdir(parents=True)
    start = time.perf_counter()
    # Free generation happens first. Gold probabilities are a separate evaluation pass.
    generated = generate_outputs(model, prompts, static, args.context_bytes, memory_weight,
                                 cache_weight, args.max_output_bytes, ablated, args.eval_batch_size)
    gold = gold_probabilities(model, prompts, labels, static, args.context_bytes, cache_weight,
                             ablated, args.eval_batch_size)
    predictions = []
    for row in prompts:
        neural, memory = gold[row["id"]]
        probabilities = (1 - memory_weight) * neural + memory_weight * memory
        predictions.append({"id": row["id"], "output": generated[row["id"]],
                            "gold_nll_nats": -probabilities.log().sum().item()})
    write_jsonl(mode_dir / "predictions.jsonl", predictions)
    elapsed = time.perf_counter() - start
    metadata = {**common, "model_name": f"reference-{mode}-seed{common['seed']}-step{common['training_steps']}",
                "track": mode, "end_to_end_inference_seconds": elapsed,
                "memory_interpolation_weight": memory_weight, "prompt_cache_weight": cache_weight,
                "context_policy": "all prompt removed; fixed assistant prefix" if ablated
                                  else f"same last {args.context_bytes} UTF-8 bytes for neural model and count cache",
                "memory_policy": "disabled; neural checkpoint alone" if memory_weight == 0 else
                                  "static byte Markov plus prompt cache; no cross-episode persistence" if cache_weight else
                                  "static byte Markov only; prompt cache disabled"}
    model_bytes = common["neural_checkpoint_bytes"] if memory_weight < 1 else 0
    if memory_weight:
        model_bytes += common["static_counts_bytes"]
    metadata["serialized_model_bytes"] = model_bytes
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metadata["peak_process_rss_bytes"] = peak if sys.platform == "darwin" else peak * 1024
    if 0 < memory_weight < 1:
        metadata["fit_time_seconds"] += common["count_fit_time_seconds"]
    if memory_weight == 1:
        metadata["fit_time_seconds"] = common["count_fit_time_seconds"]
        metadata["trainable_parameters"] = 0
        metadata["training_examples"] = common["count_training_examples"]
        metadata["training_tokens"] = common["count_training_tokens"]
    if mode in ("count_memory_reference", "markov"):
        metadata["model_revision"] = common["count_model_revision"]
        metadata["reference_neural_training_steps"] = common["training_steps"]
        metadata["training_steps"] = 0
    metadata["notes"] = common["notes"] + [
        "This generic runner computes auxiliary neural/count distributions even when their weight is zero; timings are experiment wall times, not optimized deployment speeds.",
        "Serialized footprint excludes temporary prompt cache; measured peak RSS includes all loaded components."]
    (mode_dir / "run.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    result = evaluate_run(args.dataset, "test", mode_dir / "predictions.jsonl", mode_dir / "run.json")
    (mode_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="11,22,33")
    parser.add_argument("--checkpoints", default="32,128")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--context-bytes", type=int, default=512)
    parser.add_argument("--max-output-bytes", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.003)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    seeds = [int(value) for value in args.seeds.split(",")]
    checkpoints = sorted(set(int(value) for value in args.checkpoints.split(",")))
    if not seeds or not checkpoints or min(checkpoints) < 1 or min(args.batch_size, args.context_bytes, args.threads) < 1:
        raise ValueError("Positive seeds/budgets/settings are required")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Pilot output must be absent or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, manifest_hash = verified_manifest(args.dataset)
    train = read_jsonl(args.dataset / "train/training.jsonl")
    dev = read_jsonl(args.dataset / "dev/prompts.jsonl")
    test = read_jsonl(args.dataset / "test/prompts.jsonl")
    dev_labels = {row["id"]: row["answer"] for row in read_jsonl(args.dataset / "dev/labels.jsonl")}
    test_labels = {row["id"]: row["answer"] for row in read_jsonl(args.dataset / "test/labels.jsonl")}
    experiment = {"kind": "generic reference pilot, not deployed AGI Counts", "manifest_sha256": manifest_hash,
                  "seeds": seeds, "checkpoint_updates": checkpoints, "batch_size": args.batch_size,
                  "context_bytes": args.context_bytes, "memory_weight_candidates_dev_only": [0, .25, .5, .75, 1],
                  "architecture": "byte embedding16, single GRU32, 256-byte output, answer-only training",
                  "optimizer": "AdamW", "learning_rate": args.learning_rate,
                  "max_output_bytes": args.max_output_bytes, "threads": args.threads}
    experiment["runner_source_sha256"] = sha256_file(Path(__file__))
    (args.output / "experiment.json").write_text(json.dumps(experiment, indent=2, sort_keys=True) + "\n")
    count_start = time.perf_counter()
    static = ByteMarkov(order=4, alpha=.1)
    count_texts = [render_prompt(row).encode("utf-8")[-args.context_bytes:]
                   + row["answer"].encode("utf-8") + b"\n" for row in train]
    static.fit(count_texts)
    count_fit_time = time.perf_counter() - count_start
    counts_path = args.output / "static_counts.json"
    static.save(counts_path)
    all_results = []

    for seed in seeds:
        torch.manual_seed(seed)
        rng = random.Random(seed)
        model = TinyGRU()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0)
        fit_time = 0.0
        seen_bytes = 0
        seen_answer_bytes = 0
        for step in range(1, max(checkpoints) + 1):
            model.train()
            tick = time.perf_counter()
            batch = [train[rng.randrange(len(train))] for _ in range(args.batch_size)]
            x, y, byte_count, answer_count = training_batch(batch, args.context_bytes)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            fit_time += time.perf_counter() - tick
            seen_bytes += byte_count
            seen_answer_bytes += answer_count
            if step not in checkpoints:
                continue
            model.eval()
            output = args.output / f"seed{seed}" / f"step{step}"
            output.mkdir(parents=True)
            checkpoint_path = output / "neural_checkpoint.pt"
            torch.save({"state_dict": model.state_dict(), "seed": seed, "step": step,
                        "architecture": experiment["architecture"]}, checkpoint_path)
            dev_start = time.perf_counter()
            dev_probs = gold_probabilities(model, dev, dev_labels, static, args.context_bytes, .5,
                                           batch_size=args.eval_batch_size)
            scores = {}
            for weight in experiment["memory_weight_candidates_dev_only"]:
                scores[str(weight)] = sum(-((1-weight)*neural + weight*memory).log().sum().item()
                                         for neural, memory in dev_probs.values())
            selected = min(experiment["memory_weight_candidates_dev_only"], key=lambda w: (scores[str(w)], w))
            dev_time = time.perf_counter() - dev_start
            (output / "dev_selection.json").write_text(json.dumps({"total_gold_nll_nats": scores,
                "selected_memory_weight": selected, "selection_time_seconds": dev_time,
                "rule": "minimize pooled dev answer NLL; ties choose smaller memory weight"}, indent=2) + "\n")
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            common = {"split": "test", "manifest_sha256": manifest_hash, "seed": seed,
                "retention_mode": "context_only", "gold_loss_policy": "teacher_forced_answer_utf8_bytes_no_eos",
                "model_revision": sha256_file(checkpoint_path), "parent_run": sha256_file(checkpoint_path),
                "fit_time_seconds": fit_time, "count_fit_time_seconds": count_fit_time,
                "neural_checkpoint_bytes": checkpoint_path.stat().st_size, "static_counts_bytes": counts_path.stat().st_size,
                "count_training_examples": len(train), "count_training_tokens": sum(map(len, count_texts)),
                "count_model_revision": sha256_file(counts_path), "training_examples": step * args.batch_size,
                "experiment_training_time_seconds": fit_time + count_fit_time + dev_time,
                "dev_selection_time_seconds": dev_time,
                "training_steps": step, "training_tokens": seen_bytes, "answer_training_bytes": seen_answer_bytes,
                "trainable_parameters": sum(p.numel() for p in model.parameters()),
                "training_data_sha256": sha256_file(args.dataset / "train/training.jsonl"),
                "hardware": platform.platform(), "peak_process_rss_bytes": peak if sys.platform == "darwin" else peak*1024,
                "notes": ["Generic GRU plus byte-count reference pilot; not production Counts.",
                    "Neural, hybrid, memory-ablated and context-ablated tracks share exactly one neural checkpoint.",
                    "Hybrid interpolation chosen on development only; test never selects settings.",
                    "Count model sees all training examples once; neural exposure is sampled repeated presentations.",
                    "Inference time includes free generation, separate teacher-forced gold scoring and serialization.",
                    "Experiment training time is this checkpoint's cumulative fitting plus its own dev selection; earlier checkpoint evaluations are excluded.",
                    "Training token counts mean input+answer UTF-8 bytes, including repeated presentations.",
                    f"Only last {args.context_bytes} prompt bytes are visible; long retention cases can exceed this."]}
            modes = [("neural_alone", 0, .5, False), ("count_memory_reference", 1, .5, False),
                     ("hybrid", selected, .5, False), ("memory_ablated", 0, .5, False),
                     ("context_ablated", selected, .5, True), ("markov", 1, 0, False)]
            checkpoint_results = []
            for mode, memory_weight, cache_weight, ablated in modes:
                result = score_mode(model, static, test, test_labels, args, output, common,
                                    mode, memory_weight, cache_weight, ablated)
                checkpoint_results.append(result)
                all_results.append(result)
                print(json.dumps({"seed": seed, "step": step, "mode": mode,
                                  "index": result["combined_index_0_100"],
                                  "macro_exact": result["macro_stratum_exact_accuracy"],
                                  "bpb": result["gold_bits_per_utf8_byte"]}), flush=True)
            if sha256_file(output / "neural_alone/predictions.jsonl") != sha256_file(output / "memory_ablated/predictions.jsonl"):
                raise RuntimeError("Same-checkpoint memory-off control changed neural predictions")
            (output / "ranking.json").write_text(json.dumps(rank_results(checkpoint_results), indent=2) + "\n")
    # Report seed dispersion for each budget, without selecting a seed or claiming a production winner.
    summary = []
    for step in checkpoints:
        for mode in ("neural_alone", "count_memory_reference", "hybrid", "memory_ablated", "context_ablated", "markov"):
            rows = [r for r in all_results if r["track"] == mode and r["model_name"].endswith(f"step{step}")]
            values = [r["combined_index_0_100"] for r in rows]
            summary.append({"training_steps": step, "track": mode, "seeds": len(rows),
                            "independent_neural_initializations": 0 if mode in ("count_memory_reference", "markov") else len(rows),
                            "count_reference_shared_single_fit": True,
                            "mean_index": sum(values)/len(values), "min_index": min(values), "max_index": max(values),
                            "mean_macro_exact": sum(r["macro_stratum_exact_accuracy"] for r in rows)/len(rows),
                            "mean_bpb": sum(r["gold_bits_per_utf8_byte"] for r in rows)/len(rows),
                            "memory_interpolation_weights_by_seed": {
                                str(r["provenance"]["seed"]): r["provenance"]["memory_interpolation_weight"] for r in rows},
                            "hybrid_endpoint_seeds": [r["provenance"]["seed"] for r in rows
                                if mode == "hybrid" and r["provenance"]["memory_interpolation_weight"] in (0, 1)]})
    summary.sort(key=lambda row: (row["training_steps"], -row["mean_index"], row["track"]))
    (args.output / "exposure_summary.json").write_text(json.dumps({"ordered_per_budget": summary,
        "claim": "Narrow synthetic reference pilot; no deployed Counts or Transformer result is implied.",
        "count_seed_note": "The deterministic count model is fitted once and shared across budgets and neural seeds; repeated rows are not independent count fits or data splits."}, indent=2) + "\n")


if __name__ == "__main__":
    main()
