#!/usr/bin/env python3
"""Evaluate six completed, fit-qualified checkpoints; perform no training.

All gate failures return before parsing test/controls JSONL. The original source
is imported so inference and candidate semantics remain exactly the same.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
import math
import time
from pathlib import Path
import torch
from learned_pointer import (Features, InternalPointer, evaluate, evaluate_native,
                             file_hash, read_jsonl, save_json, verified_cache,
                             verified_data, verify_rows, write_predictions)


def utc_time(value):
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(dt.timezone.utc)


def collect_training(seed_runs, manifest_hash, cache_hash, deadline=None):
    selected = []
    reasons = []
    reference_settings = None
    training_keys = ("max_updates_per_model", "batch_size", "learning_rate", "optimizer",
                     "threads", "checkpoints", "dev_check_every", "early_stop", "checkpoint_selection")
    for seed, run_root in sorted(seed_runs.items()):
        experiment_path = run_root/"experiment.json"
        if not experiment_path.exists():
            reasons.append(f"seed{seed}: missing experiment.json")
            continue
        experiment = json.loads(experiment_path.read_text())
        if experiment["manifest_sha256"] != manifest_hash or experiment["native_cache_sha256"] != cache_hash:
            reasons.append(f"seed{seed}: dataset/cache identity mismatch")
        settings = {key: experiment["training"][key] for key in training_keys}
        if reference_settings is None:
            reference_settings = settings
        elif settings != reference_settings:
            reasons.append(f"seed{seed}: training settings differ")
        completion_path = run_root/"completion.json"
        if completion_path.exists():
            completion = json.loads(completion_path.read_text())
            if completion.get("budget_exhausted"):
                reasons.append(f"seed{seed}: worker budget exhausted")
            if completion.get("test_unsealed"):
                reasons.append(f"seed{seed}: worker already unsealed test")
        for mode in ("pointer_alone", "hybrid"):
            directory = run_root/f"seed{seed}"/mode
            summary_path = directory/"training.json"
            if not summary_path.exists():
                reasons.append(f"seed{seed}/{mode}: missing completed training summary")
                continue
            summary = json.loads(summary_path.read_text())
            if summary["seed"] != seed or summary["mode"] != mode:
                reasons.append(f"seed{seed}/{mode}: summary identity mismatch")
            if (not summary["training_fit_gate_passed"] or
                summary["selected"]["training_probe"]["macro_exact_accuracy"] < .95):
                reasons.append(f"seed{seed}/{mode}: training fit below95%")
            if summary["stop_reason"] == "total_wall_cap":
                reasons.append(f"seed{seed}/{mode}: training interrupted at wall cap")
            filename = summary["selected_checkpoint_file"]
            if Path(filename).name != filename:
                reasons.append(f"seed{seed}/{mode}: invalid checkpoint filename")
                continue
            checkpoint = directory/filename
            if not checkpoint.exists() or file_hash(checkpoint) != summary["checkpoint_sha256"]:
                reasons.append(f"seed{seed}/{mode}: checkpoint hash mismatch")
                continue
            if deadline is not None and summary_path.stat().st_mtime > deadline.timestamp():
                reasons.append(f"seed{seed}/{mode}: training completion exceeded original wall deadline")
            selected.append({"seed": seed, "mode": mode, "directory": directory,
                             "checkpoint": checkpoint, "summary": summary,
                             "experiment": experiment})
    if len(selected) != 6:
        reasons.append(f"Only{len(selected)} of6 planned artifacts complete")
    return selected, reasons, reference_settings


def paired_changes(left, right):
    a = {p["id"]: p for p in left}
    b = {p["id"]: p for p in right}
    if a.keys() != b.keys():
        raise ValueError("Paired case IDs differ")
    return {"n": len(a), "fixed": sum(not a[k]["correct"] and b[k]["correct"] for k in a),
            "broken": sum(a[k]["correct"] and not b[k]["correct"] for k in a),
            "output_changed": sum(a[k]["predicted_token"] != b[k]["predicted_token"] for k in a)}


def aggregate_modes(results):
    groups = {}
    for result in results:
        groups.setdefault(result["mode"], []).append(result)
    summary = []
    for mode, rows in groups.items():
        index = [r["combined_index_0_100"] for r in rows]
        categories = rows[0]["strata"].keys()
        summary.append({"mode": mode, "independent_neural_seeds": len(rows) if "seed" in rows[0] else 0,
                        "native_checkpoint_fits": 1 if mode.startswith("counts_") else None,
                        "cases_per_seed": rows[0]["n"],
                        "mean_index": sum(index)/len(rows), "min_index": min(index), "max_index": max(index),
                        "mean_macro_exact_accuracy": sum(r["macro_exact_accuracy"] for r in rows)/len(rows),
                        "mean_gold_nll_bits": sum(r["mean_gold_nll_bits"] for r in rows)/len(rows),
                        "mean_counts_weight": sum(r.get("mean_counts_weight", 1.) for r in rows)/len(rows),
                        "mean_stratum_accuracy": {cat: sum(r["strata"][cat]["accuracy"] for r in rows)/len(rows) for cat in categories}})
    summary.sort(key=lambda r: (-r["mean_index"], r["mode"]))
    previous = None
    rank = 0
    for position, row in enumerate(summary, 1):
        if previous is None or not math.isclose(row["mean_index"], previous, abs_tol=1e-12, rel_tol=0):
            rank = position
        row["rank"] = rank
        previous = row["mean_index"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-receipt", type=Path, required=True)
    parser.add_argument("--seed-run", action="append", required=True,
                        help="Exactly11=RUN_DIR,22=RUN_DIR,33=RUN_DIR; original directory may hold other partial runs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-start-utc", default="2026-12-11T23:35:46Z")
    parser.add_argument("--wall-deadline-utc", default="2026-12-12T00:05:46Z")
    parser.add_argument("--original-cpu-seconds", type=float,
                        help="Observed original worker process CPU seconds from supervisor; omitted means unavailable")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refuse to overwrite evaluation")
    seed_runs = {}
    for value in args.seed_run:
        seed, path = value.split("=", 1)
        seed = int(seed)
        if seed in seed_runs:
            raise ValueError("Duplicate seed mapping")
        seed_runs[seed] = Path(path)
    if set(seed_runs) != {11, 22, 33}:
        raise ValueError("All three planned seeds are required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    _, manifest_hash = verified_data(args.dataset)
    cache, native_receipt = verified_cache(args.cache, args.cache_receipt)
    selected, reasons, settings = collect_training(seed_runs, manifest_hash, file_hash(args.cache),
                                                   utc_time(args.wall_deadline_utc))
    args.output.mkdir(parents=True)
    gate = {"schema": "counts-parallel-evaluation-gate-v1", "planned_seeds": [11, 22, 33],
            "manifest_sha256": manifest_hash, "cache_sha256": file_hash(args.cache),
            "selected_artifacts": [{"seed": x["seed"], "mode": x["mode"],
                                     "checkpoint_sha256": x["summary"]["checkpoint_sha256"],
                                     "training_fit": x["summary"]["selected"]["training_probe"]["macro_exact_accuracy"],
                                     "selected_update": x["summary"]["selected"]["update"]} for x in selected],
            "training_settings": settings, "gate_passed": not reasons, "reasons": reasons,
            "test_unsealed": False, "original_start_utc": args.original_start_utc,
            "wall_deadline_utc": args.wall_deadline_utc,
            "source_hashes": {name: file_hash(Path(__file__).parent/name) for name in
                              ("learned_pointer.py", "learned_pointer_parallel.py", "evaluate_existing.py")},
            "operational_amendment": "Up to3 concurrent seedworkers, each oneCPUthread; original training math/init/dataorder and evaluation contract unchanged; common original wall deadline"}
    save_json(args.output/"gate.json", gate)
    if reasons:
        save_json(args.output/"completion.json", {"test_unsealed": False, "gate_passed": False,
                  "reasons": reasons, "website_deployed": False})
        print(json.dumps({"test_unsealed": False, "reasons": reasons}), flush=True)
        return
    # No test or control JSONL is parsed or scored until the complete gate passed.
    evaluation_start = time.perf_counter()
    evaluation_cpu = time.process_time()
    test = read_jsonl(args.dataset/"test.jsonl")
    controls = read_jsonl(args.dataset/"controls.jsonl")
    verify_rows(test+controls, cache)
    gate["test_unsealed"] = True
    save_json(args.output/"gate.json", gate)
    features = Features()
    results = []
    predictions_by_model = {}
    for name in ("counts_current", "counts_short"):
        result, predictions = evaluate_native(test, cache, name)
        result.update(mode=name, independent_fits=1, model_revision=native_receipt["checkpoint_revision"], mean_counts_weight=1.)
        save_json(args.output/f"{name}.json", result)
        write_predictions(args.output/f"{name}-predictions.jsonl", predictions)
        results.append(result)
        predictions_by_model[(0, name)] = predictions
    for item in selected:
        seed, trained_mode, summary = item["seed"], item["mode"], item["summary"]
        payload = torch.load(item["checkpoint"], map_location="cpu", weights_only=True)
        if payload["manifest_sha256"] != manifest_hash or payload["native_cache_sha256"] != file_hash(args.cache):
            raise ValueError("Embedded checkpoint provenance mismatch")
        model = InternalPointer()
        model.load_state_dict(payload["state_dict"])
        modes = [(trained_mode, trained_mode == "hybrid")]
        if trained_mode == "hybrid":
            modes.append(("hybrid_memory_off", False))
        for name, use_counts in modes:
            directory = args.output/f"seed{seed}"/name
            directory.mkdir(parents=True)
            result, predictions = evaluate(model, test, cache, features, use_counts, mode=name)
            result.update(seed=seed, mode=name, checkpoint_sha256=summary["checkpoint_sha256"],
                          training_fit_gate_passed=True, selected_update=summary["selected"]["update"])
            save_json(directory/"test.json", result)
            write_predictions(directory/"test-predictions.jsonl", predictions)
            control_result, control_predictions = evaluate(model, controls, cache, features, use_counts, mode=name)
            by_id = {p["id"]: p for p in predictions}
            permutations = [p for p in control_predictions if p["category"] == "permuted_records"]
            control_result["permutation_consistent_predictions"] = sum(
                p["predicted_token"] == by_id[p["id"].removesuffix("-permuted_records")]["predicted_token"] for p in permutations)
            control_result["permutation_pairs"] = len(permutations)
            save_json(directory/"controls.json", control_result)
            write_predictions(directory/"control-predictions.jsonl", control_predictions)
            results.append(result)
            predictions_by_model[(seed, name)] = predictions
            print(json.dumps({"seed": seed, "mode": name, "correct": result["correct"],
                              "n": result["n"], "index": result["combined_index_0_100"]}), flush=True)
    paired = []
    for seed in (11, 22, 33):
        for before, after in (("pointer_alone", "hybrid"), ("hybrid_memory_off", "hybrid")):
            paired.append({"seed": seed, "before": before, "after": after,
                           **paired_changes(predictions_by_model[(seed, before)], predictions_by_model[(seed, after)])})
    save_json(args.output/"seed-results.json", results)
    save_json(args.output/"ranking.json", aggregate_modes(results))
    save_json(args.output/"paired-changes.json", paired)
    measured_worker_cpu = 0.
    missing_cpu = []
    for seed, directory in seed_runs.items():
        completion_file = directory/"completion.json"
        cpu = None
        if seed == 11:
            cpu = args.original_cpu_seconds
        elif completion_file.exists():
            cpu = json.loads(completion_file.read_text()).get("process_cpu_seconds_including_selection")
        if cpu is None:
            missing_cpu.append(seed)
        else:
            measured_worker_cpu += cpu
    cpu_eval = time.process_time()-evaluation_cpu
    completion = {"test_unsealed": True, "gate_passed": True, "test_used_for_selection": False,
                  "trained_models": 6, "website_deployed": False,
                  "evaluation_wall_seconds": time.perf_counter()-evaluation_start,
                  "evaluation_process_cpu_seconds": cpu_eval,
                  "measured_worker_cpu_seconds": measured_worker_cpu,
                  "missing_worker_cpu_measurements_for_seeds": missing_cpu,
                  "aggregate_process_cpu_seconds": None if missing_cpu else measured_worker_cpu+cpu_eval,
                  "total_wall_seconds_since_original_launch": (dt.datetime.now(dt.timezone.utc)-utc_time(args.original_start_utc)).total_seconds(),
                  "sum_recorded_component_fit_wall_seconds": sum(x["summary"]["fitting_seconds"] for x in selected),
                  "timing_note": "Worker CPU covers fitting and devselection; separate evaluation CPU is added. Imports/startup and native cache construction are excluded. Per-component fitting wall durations overlap and are not aggregate elapsed wall time.",
                  "claim_scope": "Frozen nativeCounts plus learned internal token-binding experiment; samecheckpointexclusion isolates native-table contribution; no chat deployment claim."}
    save_json(args.output/"completion.json", completion)
    print(json.dumps(completion), flush=True)


if __name__ == "__main__":
    main()
