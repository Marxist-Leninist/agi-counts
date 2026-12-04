# Factorial ablations: what interacts in AGI Counts and WMT14 phrase Counts?

[Native suffix interactive chart](https://zqx.lat/agi-scratchpad/sft/capacity/#suffix-ablation) · [WMT14 phrase factorial](https://zqx.lat/agi-scratchpad/translation/#phrase-factorial) · [Earlier WMT 80K study](../wmt14-80k/README.md)

## Native SFT Counts: hard suffix backoff

Start with the same cap-8 winner-independent context/next-token counts, 400,000 retained entries and 3,576,772 training tokens. Freeze the context table and the 50:50 unigram calibration. At scoring, enable neither suffix group, short orders 1–2 only, long orders 3–8 only, or both with longest available match. Across 65,520 held-out targets, these scored **11.101**, **9.351**, **10.558**, and **9.409 bits/token**, respectively (lower is better).

Using loss improvements, the interaction is L(short)+L(long)−L(neither)−L(both) = **−0.601 bits/token**, paired 512-token block interval **[−0.674, −0.540]** across 20,000 resamples. In this fixed table, hard preference for a longer match lost about **0.058 bits/token** to short-only. This is a readout ablation, not four separately retrained equal-capacity models. The result does not say longer contexts are inherently harmful.

[Exact native aggregates](native-suffix-factorial.json) · [Portable replay source](native-suffix.mjs). Run `node native-suffix.mjs 1 ids.bin` in a fresh directory given the exact independently prepared o200k uint32 stream; the script enforces the original stream and training-prefix hashes. Input ID stream is not supplied here.

## WMT14: bilingual alignment × multiword phrases

On the same frozen 80,000 paired examples and full 3,003-segment WMT14/full test, cross fixed positional vs learned EM alignment with word-only vs multiword decoding. Learned alignment was the dominant factor in the combined metric: **+7.06 points** averaged over phrase settings, versus **+0.83** for enabling phrases averaged over alignment settings. With learned alignment, adding phrases gained **+0.12** combined points, interval **[−0.14, +0.35]**.

The difference-in-differences was **−1.418 combined points** with a paired whole-news-document interval **[−1.671, −1.158]**. This average masks disagreement: **+1.224 BLEU** **[+0.932, +1.521]** and **−4.061 chrF** **[−4.408, −3.711]**. Those metrics count different kinds of overlap, so do not turn their average into a universal synergy claim. The fully enabled cell exactly replayed its earlier prediction hashes. Both studies measure interactions in specific frozen experiments, not a general theorem about architecture.

[Frozen protocol](protocol.md) · [Ranked cells](wmt-factorial-ranked.csv) · [Intervals and exact prediction hashes](wmt-factorial-aggregate.json) · [C++ implementation](factor.cpp). Prepare local word-ID inputs with `phraseprep.py` and independently sourced WMT data, compile `g++ -O3 -std=c++17 factor.cpp -o factor`, then execute `./factor 0` and `./factor 1`. The two runs each decode word-only and phrase configurations. The shared data sources and licensing cautions are in the [previous report](../wmt14-80k/README.md). No sentences, predictions, or derived lexicons are redistributed here.
