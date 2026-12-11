# Research status

Updated 11 December 2026. Historical results below are pinned to public source commit [`9d17f3a52d4a458b051582289467056d4abd6abc`](https://github.com/Marxist-Leninist/agi-counts/tree/9d17f3a52d4a458b051582289467056d4abd6abc).

AGI Counts studies count-based language modelling, immediate updates, context retrieval and learned components. The evidence supports efficient fitting, useful language prediction and exact reuse of some demonstrated information. Transfer to unfamiliar wording, new rules and open-ended tasks remains the main research problem. The name of the project is not a benchmark result; these studies do not evaluate human-level general intelligence.

## What “one pass” and “one observation” mean

The released byte-model fitter traverses the training stream once and increments each applicable context–continuation count. A single byte therefore contributes to several suffix depths. It uses no gradient descent. This establishes **one-pass fitting of a count table**. It does not establish that one example teaches an arbitrary rule. The token-table scaling release likewise distinguishes input tokens, logical suffix observations and retained entries. [Fitter][F] · [Training CLI][T] · [Scaling protocol][S]

An isolated update can change the model immediately, as the one-demonstration experiment below shows. Learned chat components have their own training procedures and exposure counts; the count fitter's one-pass property must not be transferred to them.

## 1. Language prediction against simple Markov controls

The 3 December study used 524,288 training bytes, 32,768 development bytes and 32,768 test bytes **per corpus**, on WikiText-2 raw and Tiny Shakespeare. All methods used the same training counts and held-out bytes; causal history reset every 2,048 test bytes. Baseline choices were selected on development data. [Results][M]

| Rank | Method | Mean test bits per byte ↓ | Published index /100 ↑ |
|---:|---|---:|---:|
| 1 | Counts with causal retrieval | 2.559723 | 100.00 |
| 2 | Native smoothed Counts | 2.620112 | 97.70 |
| 3 | Development-selected fixed-order control | 3.052151 | 83.87 |
| 4 | Hard suffix-backoff control | 4.151227 | 61.66 |
| 5 | Fixed-order-8 control | 6.242614 | 41.00 |

The index is `100 × best mean BPB / method mean BPB`, with equal weight for the two corpora. It describes this table only. Native Counts is itself a variable-order smoothed Markov predictor. This result supports its smoothing and retrieval choices against the tested controls; stronger count-based models and trained neural systems were outside this comparison. [Method and limitations][MR]

**Reproduction boundary:** the public `benchmark_markov.py` CLI uses fixed-order add-one controls. It is a compact independent reproduction, not the development-tuned harness that produced the two-corpus table. Its released Tiny Shakespeare checkpoint is also distinct from the historical research snapshot. Identical format does not establish identical weights or data. [Reference CLI][B] · [Release boundary][MR]

## 2. Learning from one demonstration

The published fixture contains 384 cases in each of three tiers. “Ephemeral tally” applies a demonstration to isolated native counts. The following table retains the historical combined index, while exposing unrestricted answer success. [Results][O]

| Historical rank | Method | Published combined index /100 | Exact example: unrestricted correct | Paraphrase: unrestricted correct | New rule case: unrestricted correct |
|---:|---|---:|---:|---:|---:|
| 1 | Task-aware parser reference | 100.00 | 384/384 | 384/384 | 384/384 |
| 2 | Stock retrieval | 66.32 | 0/384 | 0/384 | 0/384 |
| 3 | Ephemeral native tally | 63.89 | 384/384 | 0/384 | 57/384 |
| 4 | Soft short retrieval | 63.89 | 384/384 | 0/384 | 0/384 |
| 5 | Always-A control | 50.00 | 192/384 | 192/384 | 192/384 |
| 6 | Native, no demonstration | 50.00 | 0/384 | 0/384 | 0/384 |

The historical index averages **forced-choice** success over the tiers; it does not rank unrestricted generation. Ties retain the file's historical ordering. The parser is a task-specific reference implementation. Its score is not evidence that the native counts learned those operations.

The native update demonstrates exact reuse: 384/384 unrestricted exact-instance answers after a demonstration, versus 0/384 without it. Rule transfer remained weak: its new-rule forced-choice result was 160/384, below the 192/384 always-A control. The unrestricted and forced-choice measures answer different questions and must both remain visible. [One-demonstration interpretation][MR]

## 3. Short CPU comparison with a tiny Transformer

The 4 December study allowed up to 60 CPU seconds for fitting and calibration, excluding common preprocessing. The models could access the same 3,576,772-token training stream, but processed different amounts within that allowance. [CSV][C60] · [Protocol][S]

| Rank | Model | Published combined index | Top-1 % | Bits/token ↓ | Fit CPU seconds | Tallied tokens or gradient targets |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Calibrated Counts | 18.0494 | 20.8547 | 9.40862 | 40.97 | 3,576,772 |
| 2 | Tiny Transformer | 11.4447 | 15.1038 | 10.23656 | 59.99 | 809,472 |

This is a useful measurement of what these implementations achieved on that machine, corpus and deadline. It does not equalise target exposures or establish a general architecture ranking. Earlier approximately 4- and 20-CPU-second comparisons also show why raw metrics matter: Counts had higher top-1 accuracy and combined index, while the tiny Transformer had lower bits/token. [Earlier CSV][C]

## 4. Calibration and negative evidence

On another held-out split, retrieval plus gated anti-count adjustment improved BPB from 2.226773 to 2.223263. Those absolute values use different material from the Markov comparison. A separate fresh-split check found a simple temperature adjustment stronger than the tested naive anti mechanism. New mechanisms therefore need tuned controls and fresh evaluation, not merely an improvement over an untuned base. [Anti-count results][A] · [Paired interpretation][MR]

The original project README also reports open-ended agent-task failure and explicitly attributes its successful copy, extraction and chaining tasks to the complete system. Those historical system scores should not be reassigned to the counting core. [Original status][R]

## Current large-model and learned work

The December 2026 6.2B/12.4B token-table work is a newer development line. A table entry is a retained context–token association, not a neural weight. The December 3–4 byte-model and short CPU results above do not score the larger checkpoints.

A separate learned chat pilot is under evaluation at this snapshot. It must be reported with its own checkpoint, source, data exposure, held-out results and ablations. Existing recall/arithmetic helpers and a learned chat module are distinct components; generated answers should identify which path produced them. No completed winning score from the active pilot is asserted on this page.

The next public claim should be supported by a coherent release manifest and completed evaluation. The [two-year research plan](TWO_YEAR_PLAN.md) describes the experiment sequence and evidence required.

[F]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/counts.py
[T]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/train.py
[M]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/results/markov.json
[MR]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/README.md
[B]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/benchmark_markov.py
[O]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/results/one-shot.json
[S]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/counts-scaling-2026-12-04/README.md
[C60]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/counts-scaling-2026-12-04/results/counts-transformer-cpu60.csv
[C]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/counts-scaling-2026-12-04/results/counts-transformer-cpu.csv
[A]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/attention-2026-12-03/results/anti.json
[R]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/README.md
