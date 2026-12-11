# Reference generalization pilot — 11 December 2026

**Every configuration scored 0/88 exact generated answers.** The development selector chose a memory weight of **zero** at both checkpoints for all three neural seeds. The resulting hybrid was identical to the neural-only model. Removing the entire prompt produced the highest mean combined index at 128 updates. This pilot did not demonstrate instruction following, reusable task learning or a benefit from combining its neural and count components. [Completed results][summary]

## Scope and protocol

The experiment used a **17,360-parameter byte GRU** and a generic byte Markov reference with an optional prompt cache. It did not evaluate production AGI Counts 6.2B/12.4B or a Transformer. It was a short diagnostic run, with seeds 11, 22 and 33, checkpoints at 32 and 128 updates, batches of eight training examples, a 512-byte prompt limit and a 64-byte generation limit. Training, development and test contained 176, 44 and 88 examples respectively. [Configuration][experiment] · [Frozen data manifest][manifest]

The fixed combined index is:

`50 × macro exact accuracy + 50 × clip(1 − gold bits per byte / 8, 0, 1)`

Exact accuracy gives equal weight to ten task strata. Gold loss is computed separately by teacher forcing and pooled over answer bytes. Because every answer failed exact match, **all positive index values below come from the loss term**. They are not percentages of tasks solved or measures of general intelligence.

## Combined ranking at 128 updates

The range is over three neural initializations on the same frozen split. The deterministic count references were fitted once and reused; their repeated rows are not independent count-training trials. [Seed summary][summary]

| Rank | Configuration | Mean index /100 ↑ | Index range | Mean gold bits/byte ↓ | Exact generated answers |
|---:|---|---:|---:|---:|---:|
| 1 | GRU with entire prompt removed | 19.7033 | 19.5609–19.7787 | 4.847472 | 0/88 in every run |
| 2 | GRU alone | 19.6746 | 19.5256–19.7574 | 4.852062 | 0/88 in every run |
| 2 | Selected hybrid, memory weight 0 | 19.6746 | 19.5256–19.7574 | 4.852062 | 0/88 in every run |
| 2 | Same GRU checkpoint, memory disabled | 19.6746 | 19.5256–19.7574 | 4.852062 | 0/88 in every run |
| 5 | Generic count reference with prompt cache | 16.0442 | 16.0442–16.0442 | 5.432936 | 0/88 in every run |
| 6 | Static byte Markov reference | 4.5652 | 4.5652–4.5652 | 7.269571 | 0/88 in every run |

At 32 updates, the neural-only mean index was 18.7921 and mean gold loss was 4.993272 bits/byte, also with 0/88 exact answers. The later loss reduction therefore did not translate into task success within this run. The slight lead for the prompt-removed control further prevents interpreting the ranking as evidence of useful instruction conditioning. [Both exposure checkpoints][summary]

## Completed-result audit

An independent review checked all **36 completed result files**, each covering the same 88 test IDs. It recomputed exact accuracy, macro averaging, byte-normalized gold loss and the combined index from the saved predictions and labels, then verified the per-seed means against the summary.

For all six seed/checkpoint pairs, neural-only, selected-hybrid and memory-disabled prediction files were byte-identical, and their recorded neural-checkpoint hashes agreed. The development selections were independently checked against the recorded candidate losses. All six selected weight 0. The dataset files matched the frozen manifest hashes. These are integrity checks, not additional training or test cases.

## Measured costs and exposure

The runner used one CPU thread. Timers record wall time for their named operations. The following totals avoid counting the 32-update prefix again when summing training to 128 updates. [Seed 11 run][run11] · [Seed 22 run][run22] · [Seed 33 run][run33]

| Measured operation | Seconds |
|---|---:|
| Train all three GRUs through 128 updates | 130.9611 total; 43.6537 mean per seed |
| Fit the shared static count table once | 0.2042 |
| All six development-selection passes | 3.3172 |
| All 36 evaluation passes | 65.4449 |

Evaluation timing includes free generation, separate gold scoring and prediction serialization. The generic runner also computes some unused distributions for control arms. These measurements describe this experiment and are not optimized serving-speed comparisons. The component timers are not a complete process-wall-time measurement.

The count reference processed **45,807 input/answer bytes once**. By 128 updates, neural training had processed **250,280–263,118 byte exposures**, including repeated examples. The stored neural checkpoint was **73,043 bytes**; the static count JSON was **159,313 bytes**. These are serialized artifact sizes, excluding the interpreter, temporary prompt cache and other runtime memory. [Run metadata][run11] · [Additional seed metadata][run22] · [Additional seed metadata][run33]

## Reproduction and interpretation limits

The exact executed code is preserved in [source.tar.gz][source]. Its runner SHA-256 is `ad8d98ea8bec715ac6810aa4975e94e5cb2e78d56a318c88e415e8e9846ff0ff`; the dataset-manifest SHA-256 is `c9ed503600efd54046ce7aa095be6dbdbed642cdeda3d637a86d971b56ab31e4`. Later reporting clarifications should not be substituted for this source when reproducing the archived run. [Experiment identity][experiment]

The short training budget, tiny reference model, single synthetic split and 512-byte truncation limit the conclusions. Some retention probes lose the original fact outside that context limit. No test result was used to change this run's settings. Further research needs a new predeclared experiment; this completed pilot remains evidence of the tested configurations' failure on these tasks.

[summary]: ../results/reference-pilot-20261211/exposure_summary.json
[experiment]: ../results/reference-pilot-20261211/experiment.json
[manifest]: ../results/reference-pilot-20261211/data-manifest.json
[source]: ../results/reference-pilot-20261211/source.tar.gz
[run11]: ../results/reference-pilot-20261211/seed11/step128/neural_alone/run.json
[run22]: ../results/reference-pilot-20261211/seed22/step128/neural_alone/run.json
[run33]: ../results/reference-pilot-20261211/seed33/step128/neural_alone/run.json
