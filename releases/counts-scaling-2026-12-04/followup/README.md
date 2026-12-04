# AGI Counts follow-up: GPU comparisons and two Lean checks

These are follow-ups to the [initial paper](../README.md). Start with the live [SFT compute comparison](https://zqx.lat/agi-scratchpad/sft/capacity/#gpu-sft), [closed-form derivations](https://zqx.lat/agi-scratchpad/sft/capacity/#closed-form), and [WMT14 GPU report](https://zqx.lat/agi-scratchpad/translation/#gpu).

- **SFT, same implementation across devices.** At 2,108 steps and 809,472 training targets, the tiny Transformer was about 6.74× faster on the GPU than CPU (8.90 vs 60.00 fit wall seconds); loss was almost identical (10.23654 vs 10.23656 bits/token). At nearly the same full-stream target count, blended Counts on CPU had lower held-out loss than this tiny GPU Transformer (9.28517 vs 9.67580 bits/token), with different fit wall times (44.34 vs 38.22 seconds). A one-run, small-model comparison; no energy, same-dollar, or architecture-wide claim. The blended readout has no reported exact top-1 result.
- **Closed form.** Lean checks the rational Bayes probability/odds identities and the exact gap for the quadratic surrogate. The latter proof is not an exact symbolic optimum of logarithmic loss. On this SFT split, starting from a 25% hierarchical mix, the single quadratic step reached 9.281816 bits/token versus 9.281810 for a numerical validation fit, while Bayesian weighting essentially tied calibrated flat Counts (9.40862). The numerical result is statistical evidence, not a Lean theorem about generalisation.
- **WMT14 English→German.** On the same 24,000 training pairs and full 3,003-row test, the 14-pass GPU Transformer improved on the earlier CPU pilot (0.7739 BLEU / 18.1277 chrF). It edged aligned Counts on the within-table composite only (9.4508 vs 9.3281); Counts had higher chrF (18.3538). English copy remained first (2.7545 BLEU / 23.2282 chrF). This is not a matched-compute contest or usable translation.

CSV and JSON files contain aggregates only. Lean source is runnable with the Lean version reported on the linked live page. Raw WMT sentence text is not redistributed.

## Later results

- [Same-data WMT14 80K: bilingual phrase Counts wins the tested pilot](wmt14-80k/README.md). Native suffix Counts lost to both small Transformer seeds.
- [Exact greedy Counts on CPU, GPU and hybrid](counts-backends/README.md). CPU had the shortest single-request latency; GPU was fastest to build and hybrid narrowly won large-batch decode.
- [Factorial ablations: native suffix backoff and WMT14 bilingual alignment × phrases](factorial/README.md).
