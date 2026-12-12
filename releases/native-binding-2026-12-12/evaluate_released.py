#!/usr/bin/env python3
"""Reproduce the primary binding scores from public NPZ weights and frozen cache.

No fitting or network requests occur. This runs the small learned model only;
the cached native distributions avoid downloading the42GB Counts table.
"""
import argparse
import json
from pathlib import Path
import time
import torch
from load_npz import read_index, load_model_module, load_checkpoint, sha256

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Extracted archive root containing data/ and native-cache.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refuse to overwrite a replication")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    index = read_index(args.release_root)
    source = load_model_module(args.release_root, index)
    _, manifest_hash = source.verified_data(args.data_root/"data")
    cache, receipt = source.verified_cache(args.data_root/"native-cache.jsonl", args.data_root/"native-cache-receipt.json")
    if manifest_hash != index["manifest_sha256"] or sha256(args.data_root/"native-cache.jsonl") != index["native_cache_sha256"]:
        raise ValueError("Data/cache differs from the original selected model evidence")
    models = []
    for entry in index["checkpoints"]:
        model, metadata = load_checkpoint(args.release_root, entry["seed"], entry["mode"], index, source)
        models.append((model, metadata))
    # Original fit gate, all six tensor contracts and data identities passed.
    test = source.read_jsonl(args.data_root/"data/test.jsonl")
    controls = source.read_jsonl(args.data_root/"data/controls.jsonl")
    source.verify_rows(test+controls, cache)
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    features = source.Features()
    results = []
    comparisons = []
    for mode in ("counts_current", "counts_short"):
        result, predictions = source.evaluate_native(test, cache, mode)
        result.update(mode=mode, model_revision=receipt["checkpoint_revision"])
        source.save_json(args.output/(mode+".json"), result)
        source.write_predictions(args.output/(mode+"-predictions.jsonl"), predictions)
        results.append(result)
    for model, metadata in models:
        seed, trained_mode = metadata["seed"], metadata["mode"]
        modes = [(trained_mode, trained_mode == "hybrid")]
        if trained_mode == "hybrid":
            modes.append(("hybrid_memory_off", False))
        for mode, use_counts in modes:
            destination = args.output/f"seed{seed}"/mode
            destination.mkdir(parents=True)
            result, predictions = source.evaluate(model, test, cache, features, use_counts, mode=mode)
            result.update(mode=mode, seed=seed, npz_sha256=metadata["npz_sha256"],
                          original_checkpoint_sha256=metadata["original_torch_checkpoint_sha256"])
            source.save_json(destination/"test.json", result)
            source.write_predictions(destination/"test-predictions.jsonl", predictions)
            control_result, control_predictions = source.evaluate(model, controls, cache, features, use_counts, mode=mode)
            source.save_json(destination/"controls.json", control_result)
            source.write_predictions(destination/"control-predictions.jsonl", control_predictions)
            results.append(result)
            reference_path = args.release_root/"results/primary"/f"seed{seed}"/mode/"test-predictions.jsonl"
            if reference_path.exists():
                reference = {r["id"]: r for r in source.read_jsonl(reference_path)}
                if set(reference) != {r["id"] for r in predictions}:
                    raise ValueError("Published reference case IDs differ")
                comparisons.append({"seed": seed, "mode": mode, "cases": len(predictions),
                                    "different_argmax_outputs": sum(r["predicted_token"] != reference[r["id"]]["predicted_token"] for r in predictions),
                                    "max_gold_loss_difference_bits": max(abs(r["gold_nll_bits"]-reference[r["id"]]["gold_nll_bits"]) for r in predictions)})
            print(json.dumps({"seed": seed, "mode": mode, "correct": result["correct"], "n": result["n"]}), flush=True)
    groups = {}
    for result in results:
        groups.setdefault(result["mode"], []).append(result)
    ranking = [{"mode": mode, "neural_seeds": len(rows) if "seed" in rows[0] else 0,
                "mean_index": sum(r["combined_index_0_100"] for r in rows)/len(rows),
                "mean_exact_accuracy": sum(r["macro_exact_accuracy"] for r in rows)/len(rows),
                "mean_gold_nll_bits": sum(r["mean_gold_nll_bits"] for r in rows)/len(rows)}
               for mode, rows in groups.items()]
    ranking.sort(key=lambda row: (-row["mean_index"], row["mode"]))
    source.save_json(args.output/"ranking.json", ranking)
    source.save_json(args.output/"reference-comparison.json", comparisons)
    source.save_json(args.output/"replication.json", {"fitting_performed": False, "new_selection_performed": False,
                     "native_table_downloaded": False, "original_gate_identity_verified": True,
                     "source_gate_sha256": index["selection_gate"]["sha256"],
                     "manifest_sha256": manifest_hash, "native_cache_sha256": index["native_cache_sha256"],
                     "elapsed_evaluation_seconds": time.perf_counter()-started,
                     "torch_version": torch.__version__, "scope": "Released one-token binding task and cached native distributions; no standalone chat evaluation"})

if __name__ == "__main__":
    main()
