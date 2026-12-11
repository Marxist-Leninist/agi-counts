#!/usr/bin/env python3
"""Score prediction JSONL and rank model tracks on the frozen protocol."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from protocol import (BASELINE_BPB, RETENTION_MODES, TRACKS, composite_score,
                      normalized_output, read_jsonl, verified_manifest)


def finite_nonnegative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number")
    return float(value)


def keyed(rows: list[dict], name: str) -> dict[str, dict]:
    output = {}
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"Missing string id in {name}")
        if identifier in output:
            raise ValueError(f"Duplicate id {identifier} in {name}")
        output[identifier] = row
    return output


def evaluate_run(dataset: Path, split: str, prediction_path: Path, run_path: Path) -> dict:
    manifest, manifest_hash = verified_manifest(dataset)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if split not in ("dev", "test"):
        raise ValueError("Score dev or test; training scores cannot enter the ranking")
    if run.get("manifest_sha256") != manifest_hash or run.get("split") != split:
        raise ValueError("Run metadata does not match the frozen dataset and split")
    if run.get("track") not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    if run.get("retention_mode") not in RETENTION_MODES:
        raise ValueError(f"retention_mode must be one of {RETENTION_MODES}")
    if not isinstance(run.get("model_name"), str) or not run["model_name"]:
        raise ValueError("model_name is required")
    if run.get("gold_loss_policy") != "teacher_forced_answer_utf8_bytes_no_eos":
        raise ValueError("gold_loss_policy must be teacher_forced_answer_utf8_bytes_no_eos")
    if run.get("retention_mode") != "context_only" and run.get("episode_reset_confirmed") is not True:
        raise ValueError("Online memory runs must confirm reset between episodes")

    labels = keyed(read_jsonl(dataset / split / "labels.jsonl"), "labels")
    predictions = keyed(read_jsonl(prediction_path), "predictions")
    if set(labels) != set(predictions):
        missing = sorted(set(labels) - set(predictions))
        extra = sorted(set(predictions) - set(labels))
        raise ValueError(f"Predictions must cover every id once; missing={missing[:5]}, extra={extra[:5]}")

    groups: dict[str, list[bool]] = defaultdict(list)
    retention: dict[int, list[bool]] = defaultdict(list)
    total_nats = 0.0
    total_bytes = 0
    nll_count = 0
    cases = []
    for identifier, label in labels.items():
        pred = predictions[identifier]
        output = pred.get("output")
        if not isinstance(output, str):
            raise ValueError(f"output must be a string for {identifier}")
        passed = normalized_output(output) == normalized_output(label["answer"])
        groups[label["stratum"]].append(passed)
        if label["stratum"] in ("memory/acquisition", "memory/retention"):
            retention[label["distractor_count"]].append(passed)
        nats = pred.get("gold_nll_nats")
        if nats is not None:
            total_nats += finite_nonnegative(nats, f"gold_nll_nats[{identifier}]")
            total_bytes += len(label["answer"].encode("utf-8"))
            nll_count += 1
        cases.append({"id": identifier, "stratum": label["stratum"], "exact_match": passed})

    if set(groups) != set(manifest["strata"]):
        raise ValueError("Dataset is missing required strata")
    strata = {name: {"correct": sum(flags), "total": len(flags),
                     "exact_accuracy": sum(flags) / len(flags)} for name, flags in sorted(groups.items())}
    macro = sum(group["exact_accuracy"] for group in strata.values()) / len(strata)
    complete_loss = nll_count == len(labels)
    bpb = total_nats / (math.log(2) * total_bytes) if complete_loss else None
    resources = {}
    for field in ("fit_time_seconds", "serialized_model_bytes", "end_to_end_inference_seconds",
                  "peak_process_rss_bytes", "training_tokens", "training_examples", "trainable_parameters",
                  "experiment_training_time_seconds", "dev_selection_time_seconds"):
        value = run.get(field)
        resources[field] = finite_nonnegative(value, field) if value is not None else None
    elapsed = resources["end_to_end_inference_seconds"]
    byte_output = sum(len(pred["output"].encode("utf-8")) for pred in predictions.values())
    resources["output_utf8_bytes"] = byte_output
    resources["output_bytes_per_second_end_to_end"] = byte_output / elapsed if elapsed else None
    result = {
        "model_name": run["model_name"], "track": run["track"], "split": split,
        "manifest_sha256": manifest_hash, "retention_mode": run["retention_mode"],
        "index_rankable": complete_loss,
        "combined_index_0_100": composite_score(macro, bpb) if bpb is not None else None,
        "macro_stratum_exact_accuracy": macro,
        "micro_exact_accuracy": sum(sum(v) for v in groups.values()) / len(labels),
        "gold_bits_per_utf8_byte": bpb, "fixed_reference_bpb": BASELINE_BPB,
        "loss_coverage": {"scored": nll_count, "required": len(labels)},
        "strata": strata,
        "retention_by_distractor_count": {str(n): {"correct": sum(v), "total": len(v),
                                                   "exact_accuracy": sum(v) / len(v)}
                                           for n, v in sorted(retention.items())},
        "resources": resources,
        "provenance": {key: run.get(key) for key in
                       ("model_revision", "training_data_sha256", "hardware", "context_policy",
                        "memory_policy", "parent_run", "seed", "notes", "episode_reset_confirmed",
                        "memory_interpolation_weight", "prompt_cache_weight", "training_steps",
                        "reference_neural_training_steps", "count_model_revision")},
        "case_results": cases,
        "limitations": [
            "Synthetic diagnostic tasks do not measure general intelligence.",
            "The uniform-byte loss baseline is fixed and weak; this index is not a calibrated intelligence scale.",
            "Quality ranking does not imply matched training data, compute, model size, or deployability.",
        ],
    }
    if not complete_loss:
        result["limitations"].append("Missing teacher-forced loss prevents the combined ranking; accuracy remains available.")
    return result


def rank_results(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No results to rank")
    comparison_keys = ("manifest_sha256", "split", "retention_mode")
    if len({tuple(r.get(key) for key in comparison_keys) for r in results}) != 1:
        raise ValueError("Ranking requires identical frozen dataset, split, and retention mode")
    ranked = [r for r in results if r.get("index_rankable")]
    unranked = [r for r in results if not r.get("index_rankable")]
    ranked.sort(key=lambda r: (-r["combined_index_0_100"], r["model_name"]))
    previous_score = None
    previous_rank = None
    rows = []
    for position, result in enumerate(ranked, 1):
        score = result["combined_index_0_100"]
        rank = previous_rank if previous_score is not None and math.isclose(score, previous_score, abs_tol=1e-9, rel_tol=0) else position
        rows.append({"rank": rank, **{key: result[key] for key in
                    ("model_name", "track", "combined_index_0_100", "macro_stratum_exact_accuracy",
                     "gold_bits_per_utf8_byte", "resources")}})
        previous_score, previous_rank = score, rank
    return {"ordered_best_to_worst": rows,
            "unranked_missing_loss": [{"model_name": r["model_name"], "track": r["track"],
                                      "macro_stratum_exact_accuracy": r["macro_stratum_exact_accuracy"]}
                                     for r in unranked],
            "comparison": {key: results[0][key] for key in comparison_keys},
            "index_definition": "50% macro exact task accuracy + 50% fixed uniform-byte-normalized loss skill"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score")
    score.add_argument("--dataset", type=Path, required=True)
    score.add_argument("--split", choices=("dev", "test"), default="test")
    score.add_argument("--predictions", type=Path, required=True)
    score.add_argument("--run", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    rank = sub.add_parser("rank")
    rank.add_argument("results", type=Path, nargs="+")
    rank.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "score":
        result = evaluate_run(args.dataset, args.split, args.predictions, args.run)
    else:
        result = rank_results([json.loads(path.read_text(encoding="utf-8")) for path in args.results])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {key: value for key, value in result.items() if key not in ("case_results", "strata", "provenance", "limitations")}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
