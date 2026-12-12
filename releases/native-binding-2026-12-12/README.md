# Native Counts with learned attention: binding study

**Completed 12 December 2026. The learned models fit the training probe, but transfer remained weak.** The hybrid averaged **33.33%** on held-out one-token binding, compared with **26.17%** for the pointer trained alone. Removing Counts from the same hybrid weights changed **none of its 1,536 seed/case predictions**. Replacing Counts by a uniform distribution also preserved every prediction and slightly improved gold-token loss.

This release preserves the failures, six selected neural checkpoints, frozen synthetic data and native scores, per-case predictions, learning curves and exact source identities. It does not promote a website default. The earlier [11 December research release](../research-2026-12-11/README.md) and its pinned Hugging Face mirror remain unchanged.

## What was tested

Each prompt contains four shuffled label/value records and a query. Four label words are familiar from training; value tokens are wholly absent from the training prompts. The model must select exactly one native token. Test wording templates and longer padding conditions are held out. There are 1,024 training prompts, 256 development prompts, 512 test prompts and 1,024 paired permutation/removal controls.

The added module is a **78,402-parameter, two-layer attention encoder and pointer head**. It attends to every prompt position, including instruction, punctuation and padding tokens. Fixed token-ID features define an input representation for previously unseen tokens. There is no programmed ID parser, answer dictionary, hand-picked value span or completed-answer substitution. Its output is mixed with actual frozen 6.2B Counts probabilities inside a normalized next-token distribution.

The primary comparison includes the original native router/history path, the pure native-table path, a pointer trained alone, a pointer trained with Counts, and that same hybrid checkpoint with Counts disabled. Neural pairs start from identical initial weights and see the same sampled training sequence for each seed. Counts remains frozen, so this is a routing and component-contribution experiment, not an equal-budget architecture ranking. See the original [protocol](PROTOCOL.md).

## One combined ranking, with components exposed

The fixed index is `50 × macro exact accuracy + 50 × clip(1 − gold bits/token ÷ log2(201000), 0, 1)`. The uniform row below is explicitly an **additional diagnostic outside the original primary matrix**. The [primary ranking](results/primary/ranking.json) remains separately preserved.

| Rank by index | Configuration | Comparison | Mean index /100 | Exact selections | Mean gold bits/token |
|---:|---|---|---:|---:|---:|
| 1 | Same hybrid weights and gate, uniform distribution replacing Counts | Additional diagnostic; no refit | 42.8051 | 512/1,536 — 33.3333% | 8.407317 |
| 2 | Learned hybrid with actual native Counts | Primary | 42.5370 | 512/1,536 — 33.3333% | 8.501773 |
| 3 | Same hybrid weights, Counts disabled | Primary ablation | 42.3723 | 512/1,536 — 33.3333% | 8.559791 |
| 4 | Pointer trained alone | Primary | 32.2365 | 402/1,536 — 26.171875% | 10.869396 |
| 5 | Original native Counts router/history | Primary frozen control | 21.9160 | 0/512 | 9.895024 |
| 6 | Pure native count-table path | Primary frozen control | 0.0000 | 0/512 | 27.948054 |

The neural denominator repeats the **same 512 prompts across three seeds**; it is not 1,536 independent test prompts. The native controls are single frozen models. The index differs from the earlier byte pilot's reference and cannot be compared directly with that pilot's numbers. Full results are in [primary](results/primary/) and [uniform-diagnostic](results/uniform-diagnostic/).

## What the ablations establish

| Seed | Pointer alone correct /512 | Hybrid correct /512 | Hybrid fixed / broke versus separately trained pointer | Changed outputs after disabling Counts |
|---:|---:|---:|---:|---:|
| 11 | 137 | 135 | 58 /60 | 0 |
| 22 | 107 | 124 | 46 /29 | 0 |
| 33 | 158 | 253 | 125 /30 | 0 |

The aggregate comparison fixes 229 answers and breaks 119. Its net improvement depends heavily on seed 33; seed 11 regresses. This does not establish a robust benefit from training with Counts.

The same-checkpoint ablation answers a narrower question: **in this test, native Counts changed no selected answer at inference**. It slightly improved gold loss relative to disabling the mixture, but the uniform replacement improved loss more. The native gate averaged only 0.000238679, about 0.02387% weight. These observations do not rule out a training-time effect on gradients or optimization. A matched uniform-distribution-during-training control is needed to isolate that possibility.

For the uniform diagnostic, every saved gate is below one. Adding the same uniform term to all tokens therefore cannot change the pointer argmax. This expected algebraic property is distinguished from an independent answer-generation improvement. The control was designed while training was finishing; evaluation was already running when its files were staged, before the primary results were read. It is **not claimed as preregistered**. The corrected [control note](UNIFORM_CONTROL.md), original [declaration](provenance/uniform-control-declaration.json) and [document-correction receipt](provenance/document-correction.json) preserve that chronology.

## Generalisation limits

| Hybrid test stratum | Mean exact accuracy | Predetermined target |
|---|---:|---:|
| New values | 30.7292% | At least 90% |
| New wording | 38.0208% | At least 80% |
| Eight padding tokens | 34.1146% | At least 80% |
| Thirty-two padding tokens | 30.46875% | At least 80% |

Every target was missed. Reordering records preserved the hybrid prediction in only **661/1,536 cases (43.03%)**, with **479/1,536 correct (31.18%)** after permutation. A consistent wrong prediction also counts as consistent, so both figures matter. Removing the only correct-value occurrence gave zero correct selections; this is not an abstention result, and a pure pointer cannot emit an absent token. The original native router activated on **0/512** test prompts.

This is limited transfer on a focused one-token task. It does not test multi-token generation, stopping, unfamiliar label vocabulary, persistent memory, broad chat or general intelligence. The [independent audit](INDEPENDENT_AUDIT.md) retains per-seed scores and additional interpretation limits.

## Fitting, selection and cost

All six models completed **4,096 updates**, or **131,072 sampled example presentations each**. Reported checkpoints were selected on development combined index among checkpoints passing at least 95% accuracy on the fixed **256-case training probe**. Their selected probe accuracy ranged from 95.703125% to 99.609375%; this is not a score on every training example. Test results did not choose a checkpoint.

![Training-probe and development accuracy for all six models](figures/training-development-curves.svg)

The figure uses saved learning curves only. Diamonds mark selected checkpoints; selection uses the combined index, so a selected point need not maximize development accuracy. The [plot source and curve data](figures/README.md) are included.

Scheduling changed to up to three concurrent one-thread workers under the original wall deadline. Training mathematics and source identities were checked; the [scheduling amendment](OPERATIONAL_AMENDMENT.md) records the change. Increased concurrency is not an unchanged total CPU budget.

| Recorded timing | Value and scope |
|---|---|
| Elapsed wall time from original launch through primary evaluation | 1,454.20 seconds, approximately 24 minutes 14 seconds |
| Primary evaluation | 17.44 wall seconds; 17.44 process CPU seconds |
| Sum of six component fitting wall durations | 2,586.01 seconds; these overlap and are not elapsed wall time |
| Measured parallel-worker CPU time, seeds 22 and 33 | 1,783.81 seconds, including fitting and development selection |
| Original seed-11 worker CPU measurement | Unavailable; total experiment CPU is not invented |
| Native cache construction | 6.83 seconds, recorded separately before fitting |

These are cached experiment timings, not native deployment throughput. The [completion receipt](results/primary/completion.json), [gate](results/primary/gate.json) and [training records](training/) expose their scope. The original-host completion timestamps passed the deadline check; Git checkouts do not preserve those filesystem timestamps.

## Inspect and reproduce

The six selected checkpoints are public **NPZ tensor arrays**, with JSON metadata and original PyTorch checkpoint hashes in [CHECKPOINTS.json](CHECKPOINTS.json). Conversion verifies each tensor bit-for-bit. Loading uses `numpy.load(..., allow_pickle=False)` and checks tensor names, shapes, dtypes and hashes. Original PyTorch checkpoints, all training checkpoints and complete operational receipts remain preserved in the private working archive.

The frozen [data and native-cache archive](data-and-native-cache.tar.gz) contains the synthetic datasets, exact native probabilities and cache receipt. Its [manifest](DATA_ARCHIVE_MANIFEST.json) identifies every member. The native cache came from checkpoint revision `66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9`; the 42 GB table was not rehashed in full for this experiment. Its existing pinned artifacts and scorer source are described in [the prior checkpoint release](../research-2026-12-11/CHECKPOINTS.md).

From this release directory, with Python, PyTorch and NumPy installed:

```bash
mkdir work
tar -xzf data-and-native-cache.tar.gz -C work
python evaluate_released.py --data-root work --output replication-results
python uniform_control.py --aggregate replication-results --output replication-uniform
```

This loads fixed released weights and cached native probabilities; it needs no 42 GB model download and performs no fitting. The supplied scripts retain output-directory safeguards. For a fresh training replication, use `learned_pointer_parallel.py` and `evaluate_existing.py` with a newly declared start/deadline and separate output directories; preserve the historical run unchanged.

The [source inventory](SOURCE_INVENTORY.json) records release bytes. The independent audit recomputed saved scores, paired changes and likelihood algebra and verified data, cache, source and six selected checkpoint identities. New checks during packaging cover NPZ tensor parity and archive/publication integrity; they are not new model experiments.

## Next work

[NEXT_STUDY.md](NEXT_STUDY.md) sets out the next discriminating tests: a matched Counts-versus-uniform training control, value substitutions and record reordering, unfamiliar labels, and a separate learned local/relative-position hypothesis. **No further training was launched for this release.** The immediate result is an inspectable learned-routing experiment whose transfer and Counts contribution remain below the stated targets.
