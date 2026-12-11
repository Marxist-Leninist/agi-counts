# Counts generalization protocol v1

This is a reproducible diagnostic suite and model-neutral evaluation contract. It does not certify an architecture as AGI. The included UTF-8 byte Markov model is a control, **not the deployed AGI Counts implementation**. No pretrained assets or paid services are needed for this control.

## What is held out

The deterministic generator makes three disjoint random-value pools. Training examples contain no development or test values. The paraphrase stratum additionally uses different instruction templates in each split. The transformation stratum teaches each primitive in training, then holds out ordered combinations for development and test. Copying, ordered selection, binding, distractor retrieval and short relation chains expose different failure modes.

Each memory episode introduces a fresh arbitrary fact **once**, queries it immediately, queries again after 8 and 32 unrelated records, changes the fact, and checks the new value. Episodes reset their memory namespace. Earlier probe answers are never fed back as evidence.

The manifest fixes the data hashes, value pools, templates, operation combinations, strata, seed and score before a run. The generator refuses to overwrite an existing dataset. The evaluator verifies every hash. This prevents accidental edits, not deliberate misconduct: the manifest and evaluator still need a committed revision or externally recorded digest for a sealed test.

Training may read `train/training.jsonl`. Development may tune choices. Keep `test/labels.jsonl` and `test/audit.jsonl` evaluator-only. Test prompts contain the evidence required by in-context tasks, which is intentional and is not permission to fit on the test set. Pass only the prompt or messages to the model; IDs and diagnostic metadata are evaluator fields.

## Run the control

Requires Python 3.10+; the core generator/evaluator/Markov control use only its standard library.

```bash
python generate.py --output data/v1
python baselines.py --dataset data/v1 --output runs/markov-order4 --order 4
python evaluate.py score --dataset data/v1 --predictions runs/markov-order4/predictions.jsonl --run runs/markov-order4/run.json --output runs/markov-order4/result.json
python evaluate.py rank runs/markov-order4/result.json --output runs/ranking.json
python -m unittest discover -s tests -v
```

Defaults produce 1,056 training, 264 development and 528 test cases, with 96/24/48 independent memory episodes respectively. `--train-per-stratum`, `--dev-per-stratum`, and `--test-per-stratum` choose a smaller pilot **before** freezing a dataset.

## Model adapter contract

For every evaluation prompt, generate a response without reading its label. Separately compute teacher-forced negative log likelihood of the gold answer. Write one JSON object per line:

```json
{"id":"test-000000","output":"a response","gold_nll_nats":12.3}
```

`gold_nll_nats` is the sum of natural-log losses for the answer's UTF-8 bytes, excluding EOS and the prompt. A model with another tokenizer may sum the correctly conditioned gold-answer token losses and divide by the same answer byte count; its adapter must handle prompt/answer token boundaries correctly and document the tokenizer. It must never report generated-output likelihood as gold likelihood. Do not add impossible token probabilities, smoothing or retries only after observing a test failure. Fix such policies using development data.

The evaluator derives the byte count from labels. Missing likelihoods leave accuracy visible but make the combined index unavailable. Missing/duplicate predictions, negative/nonfinite loss and mismatched manifests are errors. The normalization strips leading/trailing whitespace only; explanations, punctuation, case changes and wrong item order fail exact match.

Required run metadata:

```json
{
  "model_name":"example-checkpoint",
  "model_revision":"commit-or-checkpoint-sha256",
  "track":"counts_alone",
  "split":"test",
  "manifest_sha256":"SHA256_OF_MANIFEST_FILE",
  "retention_mode":"context_only",
  "gold_loss_policy":"teacher_forced_answer_utf8_bytes_no_eos",
  "fit_time_seconds":1.0,
  "serialized_model_bytes":1000,
  "end_to_end_inference_seconds":2.0,
  "seed":1
}
```

Also record training data hash, training exposure, hardware, context limit, memory settings, measured peak RSS, tokenizer and the parent checkpoint for an ablation. Do not omit data, indexes, tokenizers or auxiliary neural weights from the full deployment footprint. `serialized_model_bytes` is a directly measured serialized file footprint; peak RSS is separate. Timing must span prompt submission to the completed answer, including routing and decoding. State explicitly if batching, teacher-forced scoring, setup or serialization are included. Quality scores and costs remain separate; one arbitrary exchange rate between seconds and accuracy would hide tradeoffs.

## One combined ranking

The primary index is frozen at:

`50 × macro exact accuracy + 50 × clip(1 − gold bits per byte / 8, 0, 1)`

Macro exact accuracy averages the ten equally weighted diagnostic strata. Gold loss is pooled per UTF-8 answer byte. The reference is the fixed uniform model over 256 byte values, at 8 bits/byte; it never changes to favour a new candidate. An improvement in either accuracy or loss cannot lower the index. Results sort best to worst with shared ranks for ties. Full stratum results, raw loss, fit time, storage, RSS and end-to-end time accompany it. The uniform-byte reference is deliberately simple and weak: **75/100 is not 75% general intelligence**.

## Required comparisons

Use the same frozen data, answer budget and evaluation rules for every track:

| Track | What it isolates |
|---|---|
| `counts_alone` | The actual Counts implementation with its revision and settings recorded |
| `neural_alone` | The learned component by itself |
| `hybrid` | That exact learned checkpoint with Counts memory added |
| `memory_ablated` | The hybrid with count memory disabled, preserving neural weights |
| `context_ablated` | The same checkpoint with task context removed under a documented policy |
| `markov` | A plain byte/token Markov control, explicitly identified |
| `count_memory_reference` | A generic Markov plus prompt-cache control; not production Counts |
| `transformer` | A small Transformer under the same data and measured budget |

Separate equal-data, equal-training-time and equal-deployment-bytes comparisons; these are different experiments. Never claim all are matched just because parameter counts agree. Publish at least three seeds for learned pilots. Select interpolation weights and stopping points on development only. Keep failed runs visible.

For context ablations, record exactly what disappeared. On episodic memory cases, retain the final query and remove earlier fact/distractor messages. On single-message tasks, remove the evidence portion while preserving the instruction; do not silently erase the instruction too. A control that removes the whole prompt must be labelled accordingly. Compare output changes and first-answer-token distributions where supported.

## Memory retention modes

`context_only` reads full visible history from `prompts.jsonl`. This tests use of an available context, **not persistence after it is removed**.

`persistent_memory` processes `episode_events.jsonl` sequentially: reset, write, distractor, probe. At each probe pass only that event's query; the system must retain its own earlier state. `episode_queries.jsonl` provides those query-only inputs. Reset state between episodes and declare `episode_reset_confirmed: true`. Fitting and probing may not access future events or labels.

`weights_updated` uses the same chronological protocol but permits declared online weight updates. Record update count, time and bytes per event, and restore the original checkpoint between episodes. The evaluator refuses to combine different retention modes in one ranking.

These are short-horizon synthetic retention tests. Broader language ability, useful tool action, longer-term stability and real-world task transfer require additional sealed evaluations. A harness smoke validates the plumbing; it does not establish a model winner.

## Bounded learned reference pilot

`neural_pilot.py` adds a real, randomly initialized next-byte GRU (16-dimensional embeddings, 32 hidden units) trained with answer-token loss. It requires PyTorch, uses one CPU thread by default, and needs no network or pretrained assets. The reference count memory is a plain order-4 byte Markov model plus a prompt-only count cache. **It is not the deployed Counts engine.**

```bash
python generate.py --output pilot-data --train-per-stratum 16 --dev-per-stratum 4 --test-per-stratum 8
nice -n 10 python neural_pilot.py --dataset pilot-data --output pilot-runs --seeds 11,22,33 --checkpoints 32,128 --threads 1
```

This freezes 176 training, 44 development and 88 test examples. Three seeds each train to two exposure checkpoints, saving the learned weights. The neural-only, hybrid, memory-disabled and full-prompt-removed comparisons use the **exact same checkpoint**. The runner verifies neural-only and memory-disabled prediction files are identical. A separate plain Markov track excludes the prompt cache.

The deterministic count reference is fitted once and shared across all neural seeds and budgets. Its repeated rows are not independent count experiments or alternative data splits. The summary records this explicitly; variation across seeds applies to the learned initializations.

Interpolation is selected from `0, .25, .5, .75, 1` using development answer loss only. If the chosen weight is zero, the hybrid reduces to the neural model. If it is one, it reduces to the count reference; neither endpoint demonstrates complementary hybrid benefit. The test is not used to choose a seed, interpolation, checkpoint or stopping point. Every budget/seed is retained.

The neural model and count cache receive the same last 512 prompt bytes by default. Longer retention episodes exceed that cap: report this limitation and do not label these results full-context retention. Static training counts see the same truncated training contexts as the neural model. Counts visit each training example once; the neural model's recorded presentations include repeats. Thus the pilot provides an **exposure curve**, not proof of equal training cost.

Run folders include free-generation predictions, separate teacher-forced losses, raw score/stratum reports, dev selection, checkpoint hashes and costs. `exposure_summary.json` reports the mean and range across seeds for each budget, ordered by the one combined index. `fit_time_seconds` records component fitting; `experiment_training_time_seconds` exposes cumulative neural/count fitting to that checkpoint plus **that checkpoint's** dev-selection expense, even if it ultimately selects only counts. It excludes evaluation of earlier checkpoints and is not total experiment wall time. Generic pilot inference computes auxiliary distributions for several controls, so its wall times are experiment timings rather than optimized deployment speeds. Use the standalone Markov runner or a production adapter for deployment timing claims.
