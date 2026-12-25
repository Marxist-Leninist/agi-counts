# Counts-style natural multi-hop evidence ranking: negative qualification

Actual public MuSiQue Full data ([Trivedi et al., TACL 2022](https://aclanthology.org/2022.tacl-1.31/), [original source](https://github.com/StonyBrookNLP/musique), CC BY 4.0), read through public Hugging Face mirror bdsaglam/musique at exact revision 22873a405dd809893b22ada0b499299fb612d2df. 580 fetched rows; 300 train, 89 local DEV, 116 local TEST after exact source component-disjoint split. The source manifest pins exact bytes and observed revision. The original QA texts and labels are not redistributed here. No pre-trained AGI Counts checkpoint was modified or executed; this is a small standalone count-based candidate/rule-evidence pilot, not whole language model performance.

All answers are source span candidates from the provided question passages (up to 600 candidates). No external database/search, test decomposition or gold support is given to inference. The separate question-only ngram recall baseline reads only training question/answer pairs. Training-only target observations fit smoothed count likelihood-ratio tables; feature groups contain answer type, lexical overlap and source context. The equal-budget graph arm substitutes linked paragraph-path features for four direct features, keeping 12 groups; the full graph has 16. A graph link is textual evidence, not logical entailment. Same candidate set and labels for all candidate models. The shuffled-edge control preserves the candidate list and uses the trained equal-budget graph model unchanged.

## Untouched TEST

52 answerable and 64 unanswerable questions (116 total); candidate answer present on 29/52, a 55.77% ceiling for this candidate extractor.

| Arm | Exact answerable | Token F1 | Wrong unanswerable answers, unconditional |
|---|---:|---:|---:|
| Question-only ngram | 0/52 | .0173 | 64/64 |
| Direct lexical | 0/52 | .0395 | 64/64 |
| Count-direct | 2/52 | .0462 | 64/64 |
| Count-graph, equal budget | 2/52 | .0763 | 64/64 |
| Count-graph, full | 3/52 | .0731 | 64/64 |
| Graph edges shuffled | 0/52 | .0125 | 64/64 |

DEV utility calibration preferred abstaining everywhere on every arm. This is not an improvement in practical answering. The predeclared >=15% DEV coverage alternative transferred poorly: equal-budget graph answered20/116, with only1 correct and19 wrong (including11 unanswerable). Unconditional linked graph paths found two true supporting passages on 22/52 vs9/52 direct-count, but this is not a proof of answer correctness.

Matched support-removal control on40 answerable examples reduced exact2→0; matched removal of one random distractor preserved2. A fixed mechanical wording substitution on20 examples preserved2 correct. These small counts are not strong evidence of paraphrase robustness. Total one CPU wall113.15s; peak RSS34,560KiB (including all Python/data overhead). Count rank alone on116 cases ~1.03s equal graph vs1.07s direct; common candidate+graph construction13.30s. Not a production throughput comparison or memory estimate for AGI Counts13B.

## Reproduction

One CPU, Python 3 stdlib, no paid compute. New workspace only. Run fetch.py; if interrupted, fetch-resume.py validates existing pages and fetches missing ones. Verify data-manifest.json assets and exact revision before analysis; if upstream bytes differ from the published manifest, stop instead of silently substituting data. Then run freeze.py and experiment.py (run.sh convenience wrapper). The published receipt contains aggregate results, exact frozen/selection hashes, threshold provenance and diagnostic controls. The raw source files and model-internal outputs remain unshipped.

## Conclusion

Graph connectivity improved evidence provenance and partial overlap, not useful generalization. Neither model qualifies for deployment. The next scientifically distinct step is train-only single-hop relation/span supervision from real decomposed training questions, then compositional evaluation on a new component-disjoint untouched corpus, against the same candidate and direct baselines. A larger learned semantic ranker is also permissible only with explicit architecture and equal-data comparison. No Rattle theorem or whole-model formal proof is claimed for this Python experiment; existing scoped Rattle evidence-arithmetic protections remain separate.
