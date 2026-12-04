# Same-data WMT14: bilingual phrase Counts wins the 80,000-pair pilot

[Interactive SG report](https://zqx.lat/agi-scratchpad/translation/#larger-replication) · [Previous GPU pilot and Lean follow-ups](../README.md) · [Base AGI Counts paper](../../README.md)

The bilingual positional-EM/phrase count model scored **6.01 BLEU / 39.05 chrF** on the entire 3,003-segment WMT14/full English→German test. Its combined index was **22.53**, compared with **12.99** for unchanged English and **11.50 / 11.30** for the two tiny GPU Transformer seeds. The phrase count model cleared the prespecified +0.5-point lower-bound rule against all three: the lower paired whole-document bootstrap bounds were **+9.07**, **+10.64**, and **+10.83**, respectively. Native suffix/position AGI Counts scored **9.07** and lost to both tiny Transformer seeds. The phrase architecture is distinct, not a renamed native Counts model.

All learned systems got the same 80,000 training pairs. The representation, fit compute, and model architectures were not matched. Two small Transformer seeds and one WMT test are not a result about the Transformer family as a whole, and 6.01 BLEU is not strong translation by modern standards. The scores here supersede the 24K pilot for this comparison without erasing it.

- [Frozen protocol](protocol.md)
- [Ranked aggregate scores](ranked.csv)
- [All paired intervals, timings, and exact prediction hashes](aggregate.json)
- [WMT shared task](https://www.statmt.org/wmt14/translation-task.html) and [pinned Hugging Face source](https://huggingface.co/datasets/wmt/wmt14/tree/4e149659ddaabd0c9867c031e63a60b74b92e7c0)

Public release: aggregate scores, protocol and hashes only. Upstream WMT text is not redistributed here.
