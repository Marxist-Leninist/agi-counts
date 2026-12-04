# AGI Counts: capacity, data, compute, and a translation pilot
**Research release · 4 December 2026**

## Abstract

Native Counts is a non-neural next-token model. We varied retained table capacity, training data, and measured CPU time. On one 49-million-token instruction mixture, loss was lowest near one retained entry per training token, across three nested sizes. A monotone power law missed the high-capacity reversal, and a second corpus did not reproduce this budget rule reliably. Counts won one short, matched-CPU comparison against a tiny Transformer. Neither system did useful translation in the separate WMT14 pilot. These are findings about specific learners and budgets, not evidence of Transformer parity or an architecture-independent scaling law.

[Interactive charts and narrated video](https://zqx.lat/agi-scratchpad/sft/capacity/#walkthrough) · [Counts chat demo](https://zqx.lat/agi-scratchpad/sft/#assistant-turn) · [Translation report](https://zqx.lat/agi-scratchpad/translation/)

## Model and protocol

The primary model tallies the next token after suffixes of orders 1–8. A budget P limits **distinct retained context–token pairs**, not neural parameters. Entries rank by descending frequency, then ascending suffix order, reversed-token IDs, and target ID. The greedy predictor uses the longest retained suffix and backs off to the unigram if none matches. For log loss only, we mix its distribution with an add-0.1 unigram and choose the mix on separate validation data. This preserves a positive probability for held-out tokens without reinterpreting the greedy top-1 measure. The exact split, ranking, tokenizer and checksums are documented in [the reproduction protocol](repro/PROTOCOL.md).

One pass produces 8D−36 logical suffix observations at length D, but neither a logical count nor a CPU operation is a Transformer FLOP. Model table size should be compared to neural storage in bytes and memory usage, and compute compared as elapsed or CPU time on the same hardware with the same data and evaluation. The 60-second study times fitting and calibration, excluding common preprocessing. Combined indices are within-study summaries, not interchangeable across tasks.

## Findings

| Experiment | Observed outcome | Interpretation |
|---|---|---|
| Initial 3.61M-token capacity sweep | 5M entries: 24.12% greedy, 11.448 bits/token at fixed 1% mix. Uncapped: 25.19%, 11.623. | More entries helped top-1 but hurt calibration. Only 5M and uncapped recalled 12/12 exact novel facts; no configuration recalled any of the 12 rewordings. |
| Six-point fixed 400K-entry data sweep | 220,517→3,610,122 training tokens; loss 13.436→11.609 bits/token. Greedy peaked at 21.16% and ended at 20.91%. | Data had a clearer effect on average loss than on greedy success. |
| 60 CPU-second allowance | Calibrated Counts: 40.97 CPU s, 9.40862 bits/token and 20.85%; 5.06M-parameter tiny Transformer: 59.99 s, 10.23656 and 15.10%. | Counts won on this machine, corpus and deadline. Counts tallied the full 3.58M stream; Transformer processed 809,472 gradient targets. Not equal update count or a family-level result. |
| 49M exact native sweep | At 7,999,429 / 19,999,982 / 48,988,598 training tokens, parity P≈D had the best loss of eight tested budgets at each size: 8.51212 / 8.15918 / 7.89423 bits/token. | With 49M tokens, half-size cost 0.03599 bits/token (paired 512-token block interval 0.01194 to 0.06106), 1.5× cost 0.08683, and uncapped cost 0.17793. This is a local budget heuristic. |
| Independent WikiText-2 check | Nearest fixed parity reached within 0.03 bits/token of the best tried value at 4/6 lengths; exact 1:1 at 3/6; validation-selected capacity at 5/6. | A fixed ratio did not transfer, and post-hoc best grid points are optimistic. |
| WMT14 English→German, entire official test | English copy 2.755 BLEU / 23.228 chrF; aligned Counts 0.302 / 18.354; suffix Counts 0.211 / 15.893; corrected one-pass tiny Transformer 0.194 / 10.754. | English copy won. The positive model comparison is not evidence of useful translation. |

## Does the scaling law hold?

A diagnostic joint fit used loss = E + A(D/10M)^(-a) + B(P/10M)^(-b) on the two smaller training prefixes and predicted 7.93390 at held-out largest parity (observed 7.89423). The held-largest budget-curve RMSE was 0.0480 bits/token. The capacity exponent reached its upper bound; this monotone form cannot represent the observed U-shaped loss at fixed data. These points do not establish an S-curve either. [Chinchilla](https://arxiv.org/abs/2203.15556) optimised dense-network size and training tokens under a compute budget; equating its neural parameter count to a count-table entry would be unsupported.

## Translation details

This pilot used 24,000 unique pairs, a train-only 2,000-symbol SentencePiece BPE and a 64-token cap. The official WMT14/full test has 3,003 pairs. Metrics are case-sensitive SacreBLEU corpus BLEU and chrF. The education-only combined index averages raw BLEU and chrF within this table. The best tiny Transformer used corrected embedding initialisation and warmup. Fit wall time was about 230 s on two threads for that run versus 28 s on one thread for aligned Counts. It is not a compute-matched replica of [Attention Is All You Need](https://arxiv.org/html/1706.03762). See the [original WMT shared task](https://www.statmt.org/wmt14/translation-task.html), [dataset](https://huggingface.co/datasets/wmt/wmt14/tree/4e149659ddaabd0c9867c031e63a60b74b92e7c0), and [SacreBLEU](https://github.com/mjpost/sacrebleu).

## Reproduce the exact-count kernel

From the release directory:

```sh
cd repro
g++ -O3 -std=c++17 scaling.cc -o scaling.exec
python3 parity.py
# If you have independently assembled the matching little-endian token stream:
./scaling.exec ids.bin blocks.local.csv > results.local.csv
```

The independent brute-force parity test covered 24 synthetic profiles (maximum observed error 1.6×10⁻⁸). Raw stream fingerprint (SHA-256): `7e2a0c0eff7837db1ea9ba3637051d709561d6371d82c6d2ebb7d980bc35d54f`. Little-endian uint32 token stream hash: `590355352d3f66c4811375ca01b817ceda109e6116c485f1bcdf0d92afc51272`. See [corpus provenance, upstream files and the redistribution inventory](repro/DATA.md). [WMT14 source hashes and reproduction scripts](repro/wmt14/README.md) are separate from the aggregate CSVs. No working model checkpoint is implied by these tables.

## Limitations and next test

Only one nested SFT order and one small Transformer seed support the principal cost comparison. Source records, not guaranteed semantic deduplication, enforce the held-out split. Mix weights were selected by validation on this distribution. Multiple independently ordered corpora, successive held-out scales and genuinely compute-matched multi-seed trials are needed. Compare saturating, monotone and U-shaped models prospectively; hold out entire data scales rather than cherry-picking a fit.
