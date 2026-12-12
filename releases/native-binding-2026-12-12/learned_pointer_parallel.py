#!/usr/bin/env python3
"""Train an internal token pointer with actual, frozen native Counts scores.

This is a one-token selection task. There are no answer dictionaries, ID parsers,
hand-selected value spans or semantic task branches in this model.
"""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import math
import platform
import random
import time
from pathlib import Path
import torch
from torch import nn

FEATURES = 48
WIDTH = 64
NATIVE_VOCAB = 201000

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")

def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]

@torch.no_grad()
def token_feature(token):
    """Defined for every native ID; no learned embedding for a held-out value."""
    raw = hashlib.sha512(f"counts-pointer-token-v1:{token}".encode()).digest()
    return torch.tensor([(raw[i] - 127.5) / 73.90027063549903 for i in range(FEATURES)])

class Features:
    def __init__(self):
        self.cache = {}
    def __call__(self, token):
        if token not in self.cache:
            self.cache[token] = token_feature(token)
        return self.cache[token]

class InternalPointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(FEATURES, WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH, 4, 128, dropout=0.0,
                                          batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.position_score = nn.Linear(WIDTH, 1)
        self.gate = nn.Linear(WIDTH, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
    def forward(self, features, padding_mask):
        batch, length, _ = features.shape
        positions = torch.arange(length, device=features.device, dtype=features.dtype)[:, None]
        frequencies = torch.exp(torch.arange(0, WIDTH, 2, device=features.device,
                                              dtype=features.dtype) * (-math.log(10000.) / WIDTH))
        positional = torch.zeros(length, WIDTH, device=features.device, dtype=features.dtype)
        positional[:, 0::2] = torch.sin(positions * frequencies)
        positional[:, 1::2] = torch.cos(positions * frequencies)
        encoded = self.encoder(self.project(features) + positional[None, :, :],
                               src_key_padding_mask=padding_mask)
        lengths = (~padding_mask).sum(-1)
        query_state = encoded[torch.arange(batch), lengths - 1]
        logits = (self.key(encoded) * self.query(query_state)[:, None, :]).sum(-1) / math.sqrt(WIDTH)
        logits = logits + self.position_score(encoded).squeeze(-1)
        logits = logits.masked_fill(padding_mask, -torch.inf)
        return logits.log_softmax(-1), self.gate(query_state).squeeze(-1)

def batch(rows, feature_bank, cache):
    length = max(len(row["tokens"]) for row in rows)
    x = torch.zeros(len(rows), length, FEATURES)
    ids = torch.full((len(rows), length), -1, dtype=torch.long)
    padding = torch.ones(len(rows), length, dtype=torch.bool)
    targets = torch.tensor([row["target"] for row in rows], dtype=torch.long)
    native = torch.tensor([cache[row["id"]]["counts_short"]["target_probability"] for row in rows], dtype=torch.float64)
    for i, row in enumerate(rows):
        n = len(row["tokens"])
        x[i, :n] = torch.stack([feature_bank(token) for token in row["tokens"]])
        ids[i, :n] = torch.tensor(row["tokens"])
        padding[i, :n] = False
    return x, ids, padding, targets, native

def gold_log_probability(log_position, gate_logits, ids, targets, native_gold, use_counts):
    log_pointer = torch.logsumexp(log_position.masked_fill(ids != targets[:, None], -torch.inf), dim=-1)
    if not use_counts:
        return log_pointer.double()
    return torch.logaddexp(nn.functional.logsigmoid(-gate_logits).double() + log_pointer.double(),
                           nn.functional.logsigmoid(gate_logits).double() + native_gold.log())

def mixture_argmax(tokens, positions, native, weight):
    pointer = collections.defaultdict(float)
    for token, p in zip(tokens, positions):
        pointer[token] += p
    candidates = set(tokens) | {native["top_token"]}
    scores = {token: (1-weight)*pointer.get(token, 0.0)
                     + weight*native["probabilities"][str(token)] for token in candidates}
    return max(candidates, key=lambda token: (scores[token], -token)), scores

def metrics(predictions):
    groups = collections.defaultdict(list)
    for p in predictions:
        groups[p["category"]].append(p)
    by = {}
    for name, rows in sorted(groups.items()):
        losses = [r["gold_nll_bits"] for r in rows]
        by[name] = {"correct": sum(r["correct"] for r in rows), "n": len(rows),
                    "accuracy": sum(r["correct"] for r in rows)/len(rows),
                    "mean_gold_nll_bits": sum(losses)/len(losses) if all(v is not None for v in losses) else None}
    accuracy = sum(row["accuracy"] for row in by.values()) / len(by)
    losses = [row["gold_nll_bits"] for row in predictions]
    loss = sum(losses)/len(losses) if all(v is not None for v in losses) else None
    index = None if loss is None else 50*accuracy + 50*min(1., max(0., 1-loss/math.log2(NATIVE_VOCAB)))
    return {"n": len(predictions), "correct": sum(p["correct"] for p in predictions),
            "macro_exact_accuracy": accuracy, "mean_gold_nll_bits": loss,
            "combined_index_0_100": index, "strata": by}

@torch.no_grad()
def evaluate(model, rows, cache, features, use_counts, batch_size=64, mode="pointer"):
    model.eval()
    predictions = []
    started = time.perf_counter()
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start+batch_size]
        x, ids, padding, targets, native_gold = batch(chunk, features, cache)
        log_position, gate = model(x, padding)
        gold = gold_log_probability(log_position, gate, ids, targets, native_gold, use_counts)
        weights = gate.sigmoid().tolist() if use_counts else [0.]*len(chunk)
        position_probabilities = log_position.exp().tolist()
        for i, row in enumerate(chunk):
            token, _ = mixture_argmax(row["tokens"], position_probabilities[i],
                                     cache[row["id"]]["counts_short"], weights[i])
            loss = -gold[i].item()/math.log(2)
            predictions.append({"id": row["id"], "category": row["category"], "mode": mode,
                                "predicted_token": token, "target": row["target"],
                                "correct": token == row["target"],
                                "gold_nll_bits": loss if math.isfinite(loss) else None,
                                "counts_weight": weights[i]})
    result = metrics(predictions)
    result.update(evaluation_seconds=time.perf_counter()-started,
                  mean_counts_weight=sum(p["counts_weight"] for p in predictions)/len(predictions))
    return result, predictions

def evaluate_native(rows, cache, name):
    predictions = []
    for row in rows:
        native = cache[row["id"]][name]
        predictions.append({"id": row["id"], "category": row["category"], "mode": name,
                            "predicted_token": native["top_token"], "target": row["target"],
                            "correct": native["top_token"] == row["target"],
                            "gold_nll_bits": -math.log2(native["target_probability"]), "counts_weight": 1.0})
    return metrics(predictions), predictions

def write_predictions(path, predictions):
    path.write_text("".join(json.dumps(p, sort_keys=True) + "\n" for p in predictions))

def verified_data(root):
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, item in manifest["files"].items():
        if Path(name).name != name or file_hash(root/name) != item["sha256"]:
            raise ValueError("Dataset manifest mismatch")
    return manifest, file_hash(manifest_path)

def verified_cache(path, receipt_path):
    receipt = json.loads(receipt_path.read_text())
    if receipt["cache_sha256"] != file_hash(path):
        raise ValueError("Native cache hash mismatch")
    if receipt["checkpoint_revision"] != "66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9":
        raise ValueError("Unexpected native checkpoint")
    rows = read_jsonl(path)
    if len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Duplicate native cache case")
    return {r["id"]: r for r in rows}, receipt

def verify_rows(rows, cache):
    for row in rows:
        item = cache[row["id"]]
        want = hashlib.sha256(json.dumps(row["tokens"], separators=(",", ":")).encode()).hexdigest()
        if item["context_sha256"] != want or item["target"] != row["target"]:
            raise ValueError("Native cache context/target mismatch")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--cache-receipt", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", default="11,22,33")
    p.add_argument("--updates", type=int, default=4096)
    p.add_argument("--checkpoints", default="256,1024,4096")
    p.add_argument("--check-every", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=.001)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--max-seconds", type=float, default=1800.)
    p.add_argument("--train-only", action="store_true", help="Save training artifacts; never parse or score test data")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("Refuse to overwrite experiment")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest, manifest_hash = verified_data(args.dataset)
    cache, native_receipt = verified_cache(args.cache, args.cache_receipt)
    train, dev = [read_jsonl(args.dataset / (name+".jsonl")) for name in ("train", "dev")]
    verify_rows(train+dev, cache)
    train_probe = train[:256]
    features = Features()
    seeds = [int(s) for s in args.seeds.split(",")]
    checkpoints = {int(s) for s in args.checkpoints.split(",")}
    if min(seeds) < 0 or args.updates < 1 or args.max_seconds <= 0:
        raise ValueError("Invalid training budget")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    cpu_started = time.process_time()
    run = {"schema": "counts-internal-pointer-v1", "manifest_sha256": manifest_hash,
           "runner_sha256": file_hash(Path(__file__)), "native_cache_sha256": file_hash(args.cache),
           "native_cache_receipt": native_receipt, "seeds": seeds,
           "architecture": "fixed SHA512 native-token features48, learned projection64, two bidirectional encoder layers with four heads and FF128, learned position pointer and native-Counts mixture gate",
           "training": {"max_updates_per_model": args.updates, "batch_size": args.batch_size,
                        "learning_rate": args.learning_rate, "optimizer": "AdamW", "threads": args.threads,
                        "checkpoints": sorted(checkpoints), "dev_check_every": args.check_every,
                        "max_wall_seconds_total": args.max_seconds,
                        "early_stop": "at least1024updates and trainfit>=95%, dev>=98% on two consecutive checks",
                        "checkpoint_selection": "highest development combined index among checkpoints with>=95%training-probe fit; ties prefer earlier checkpoint",
                        "test_unsealing_gate": "all six selected models pass training fit and fitting/selection budget was not exhausted"},
           "scope": "One native token selected by a learned internal module; no multi-token generation or deployment claim.",
           "environment": {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(), "device": "cpu"}}
    save_json(args.output/"experiment.json", run)
    trained = []
    budget_exhausted = False
    for seed in seeds:
        torch.manual_seed(seed)
        prototype = InternalPointer()
        initial = {name: value.detach().clone() for name, value in prototype.state_dict().items()}
        del prototype
        for name, use_counts in (("pointer_alone", False), ("hybrid", True)):
            if time.perf_counter()-started >= args.max_seconds:
                budget_exhausted = True
                break
            directory = args.output/f"seed{seed}"/name
            directory.mkdir(parents=True)
            model = InternalPointer()
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.)
            rng = random.Random(seed)
            best = -math.inf
            best_metadata = None
            best_any = -math.inf
            best_any_metadata = None
            streak = 0
            curve = []
            fitting_seconds = 0.
            presentations = 0
            input_tokens = 0
            stop_reason = "max_updates"
            for update in range(1, args.updates+1):
                if time.perf_counter()-started >= args.max_seconds:
                    stop_reason = "total_wall_cap"
                    budget_exhausted = True
                    break
                model.train()
                rows = [train[rng.randrange(len(train))] for _ in range(args.batch_size)]
                tick = time.perf_counter()
                x, ids, padding, targets, native_gold = batch(rows, features, cache)
                log_position, gate = model(x, padding)
                loss = -gold_log_probability(log_position, gate, ids, targets, native_gold, use_counts).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite train loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                fitting_seconds += time.perf_counter()-tick
                presentations += len(rows)
                input_tokens += sum(len(row["tokens"]) for row in rows)
                if update % args.check_every and update not in checkpoints and update != args.updates:
                    continue
                training, _ = evaluate(model, train_probe, cache, features, use_counts)
                development, _ = evaluate(model, dev, cache, features, use_counts)
                entry = {"update": update, "training_probe": training, "development": development,
                         "fitting_seconds": fitting_seconds, "presentations": presentations,
                         "input_tokens": input_tokens}
                curve.append(entry)
                payload = {"state_dict": model.state_dict(), "seed": seed, "mode": name,
                           "update": update, "manifest_sha256": manifest_hash,
                           "native_cache_sha256": file_hash(args.cache)}
                if update in checkpoints:
                    torch.save(payload, directory/f"step{update}.pt")
                if development["combined_index_0_100"] > best_any:
                    best_any = development["combined_index_0_100"]
                    best_any_metadata = entry
                    torch.save(payload, directory/"diagnostic-best.pt")
                if training["macro_exact_accuracy"] >= .95 and development["combined_index_0_100"] > best:
                    best = development["combined_index_0_100"]
                    best_metadata = entry
                    torch.save(payload, directory/"best.pt")
                save_json(directory/"curve.json", curve)
                print(json.dumps({"seed": seed, "mode": name, "update": update,
                                  "train_accuracy": training["macro_exact_accuracy"],
                                  "dev_accuracy": development["macro_exact_accuracy"],
                                  "dev_index": development["combined_index_0_100"],
                                  "elapsed_seconds": time.perf_counter()-started}), flush=True)
                good = training["macro_exact_accuracy"] >= .95 and development["macro_exact_accuracy"] >= .98
                streak = streak+1 if good else 0
                if update >= 1024 and streak >= 2:
                    stop_reason = "predeclared_dev_early_stop"
                    break
            if best_any_metadata is not None:
                fit_qualified = best_metadata is not None
                selected_metadata = best_metadata if fit_qualified else best_any_metadata
                selected_file = "best.pt" if fit_qualified else "diagnostic-best.pt"
                summary = {"seed": seed, "mode": name, "stop_reason": stop_reason,
                           "selected_checkpoint_file": selected_file,
                           "checkpoint_sha256": file_hash(directory/selected_file),
                           "checkpoint_bytes": (directory/selected_file).stat().st_size,
                           "parameters": sum(p.numel() for p in model.parameters()),
                           "selected": selected_metadata,
                           "diagnostic_best_any": best_any_metadata,
                           "training_fit_gate_passed": fit_qualified,
                           "fitting_seconds": fitting_seconds, "presentations": presentations, "input_tokens": input_tokens}
                save_json(directory/"training.json", summary)
                trained.append((directory, summary, use_counts))
            if budget_exhausted:
                break
        if budget_exhausted:
            break
    if args.train_only:
        complete = {"training_only": True, "test_unsealed": False,
                    "budget_exhausted": budget_exhausted,
                    "trained_models": len(trained), "planned_models": 2*len(seeds),
                    "fit_qualified_models": sum(summary["training_fit_gate_passed"] for _, summary, _ in trained),
                    "wall_seconds_including_selection": time.perf_counter()-started,
                    "process_cpu_seconds_including_selection": time.process_time()-cpu_started,
                    "test_used_for_selection": False, "website_deployed": False,
                    "operational_amendment": "Seed-local training worker; identical training mathematics, initialization and sample order; independent one-thread workers share the original wall deadline"}
        save_json(args.output/"completion.json", complete)
        print(json.dumps(complete), flush=True)
        return
    # Failed fitting must not spend the frozen test; preserve diagnostic evidence.
    qualified = len(trained) == 2*len(seeds) and not budget_exhausted and all(
        summary["training_fit_gate_passed"] for _, summary, _ in trained)
    if not qualified:
        complete = {"budget_exhausted": budget_exhausted,
                    "trained_models": len(trained), "planned_models": 2*len(seeds),
                    "fit_qualified_models": sum(summary["training_fit_gate_passed"] for _, summary, _ in trained),
                    "wall_seconds_including_selection": time.perf_counter()-started,
                    "test_unsealed": False, "test_used_for_selection": False,
                    "reason": "Test remains sealed until every planned selected model fits the training probe and the training/selection budget completes",
                    "website_deployed": False}
        save_json(args.output/"completion.json", complete)
        print(json.dumps(complete), flush=True)
        return
    # All fitting, checkpoint selection and the fit gate precede test loading.
    test = read_jsonl(args.dataset/"test.jsonl")
    controls = read_jsonl(args.dataset/"controls.jsonl")
    verify_rows(test+controls, cache)
    ranked = []
    for name in ("counts_current", "counts_short"):
        result, predictions = evaluate_native(test, cache, name)
        result.update(mode=name, independent_fits=1, model_revision=native_receipt["checkpoint_revision"])
        save_json(args.output/f"{name}.json", result)
        write_predictions(args.output/f"{name}-predictions.jsonl", predictions)
        ranked.append(result)
    for directory, summary, trained_with_counts in trained:
        payload = torch.load(directory/summary["selected_checkpoint_file"], map_location="cpu", weights_only=True)
        model = InternalPointer()
        model.load_state_dict(payload["state_dict"])
        modes = [(summary["mode"], trained_with_counts)]
        if trained_with_counts:
            modes.append(("hybrid_memory_off", False))
        for name, use_counts in modes:
            result, predictions = evaluate(model, test, cache, features, use_counts, mode=name)
            result.update(seed=summary["seed"], mode=name, checkpoint_sha256=summary["checkpoint_sha256"],
                          training_fit_gate_passed=summary["training_fit_gate_passed"])
            save_json(directory/f"{name}-test.json", result)
            write_predictions(directory/f"{name}-test-predictions.jsonl", predictions)
            control_result, control_predictions = evaluate(model, controls, cache, features, use_counts, mode=name)
            by_id = {p["id"]: p for p in predictions}
            permuted = [p for p in control_predictions if p["category"] == "permuted_records"]
            control_result["permutation_consistent_predictions"] = sum(
                p["predicted_token"] == by_id[p["id"].removesuffix("-permuted_records")]["predicted_token"] for p in permuted)
            control_result["permutation_pairs"] = len(permuted)
            save_json(directory/f"{name}-controls.json", control_result)
            write_predictions(directory/f"{name}-control-predictions.jsonl", control_predictions)
            ranked.append(result)
    ranked.sort(key=lambda r: (-r["combined_index_0_100"], r["mode"], r.get("seed", 0)))
    save_json(args.output/"ranking.json", ranked)
    save_json(args.output/"completion.json", {"budget_exhausted": budget_exhausted,
              "trained_models": len(trained), "planned_models": 2*len(seeds),
              "wall_seconds_including_evaluation": time.perf_counter()-started,
              "test_unsealed": True, "test_used_for_selection": False, "website_deployed": False})
    print(json.dumps({"completed_models": len(trained), "planned_models": 2*len(seeds),
                      "budget_exhausted": budget_exhausted}), flush=True)

if __name__ == "__main__":
    main()
