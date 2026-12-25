# Actual supervised single-hop relation extraction, negative qualification

This is a distinct follow-up to the earlier natural multi-hop Counts pilot, not an AGI Counts13B checkpoint result. Actual public [MuSiQue Full](https://github.com/StonyBrookNLP/musique), [Trivedi et al., TACL 2022](https://aclanthology.org/2022.tacl-1.31/), CC BY 4.0, mirror bdsaglam/musique pinned revision 22873a405dd809893b22ada0b499299fb612d2df. New 350 rows at nonoverlapping validation offsets; reject any common component ID or exact question from the entire prior 580-row experiment, then separate fresh DEV and TEST component groups. Previously supplied natural single-hop questions with a previous answer reference have that answer substituted as an explicitly labeled oracle input to this **single-hop diagnostic**, never the target answer. Structured relation questions are deterministically phrased as questions and reported separately. Unanswerable tasks require missing annotated source plus literal target absent from all supplied passages; ambiguous cases excluded.

Train 440, DEV125, TEST125; test89 known and36 clean absent-source unknown. 61 natural questions (43 known), 55 first-hop no-oracle (47 known), 70 later with answer supplied as oracle (42 known). No test labels or support indices enter inference or model selection. Scope is extractive question answering on passages supplied as context, not external retrieval, a free-form neural LM or actual 13B inference.

All models share up to1200 exact source character spans. Candidate extraction verifies literal source substring offsets and supplies a stable lexical score. Structural counts use only type, length, source overlap and proximity; cross-relation counts add question-word × surrounding-context lexical features without candidate answer identity, trained only on actual labeled single-hop examples. The compact learned comparator is a discriminative sparse linear logit (not a neural language model), trained on the same feature/sample budget for six epochs. It has 262,144 float32 slots (1,048,576 bytes, 123,588 nonzero). Cross count tables have130,254 entries; structural119. Model training used394 groups and12,872 labeled candidates. No weights distributed.

## Untouched test

| Model | Exact/89 answerable | Token F1 | Wrong outputs when forced to answer36 unknown |
|---|---:|---:|---:|
| Lexical | 0 | .0570 | 36 |
| Structural counts | 3 | .1426 | 36 |
| Relation cross-counts | 2 | .1068 | 36 |
| Learned linear relation ranker | 8 | .1999 | 36 |
| Learned ranker, query relation cues shuffled | 8 | .1929 | 36 |

The source candidate ceiling improved to82/89 (92.13%). Despite modest learned-ranker exact-answer gains, the **shuffled relation control retains all eight correct answers**. Thus the learned gain is not evidence of meaningful relation understanding. The learned model scores 5/43 natural,6/47 first/no-oracle and2/42 later oracle questions. The datasets and tasks differ from the earlier 2–4-hop test, so do not compare those exact percentages as a matched architecture win.

DEV calibrated utility prefers all abstention for lexical/count models. Learned model calibrated TEST yields1 correct/11 emitted,10 wrong, including2/36 unknown false-known. ≥15% DEV coverage alternative TEST3 correct/22 emitted,19 wrong, including7 unknown. Not a deployable assistant. Oracle giving only the known correct source paragraph leaves exact3/35 unchanged, indicating semantic span ranking remains a bottleneck. Matched support removal in21 clean absent-source cases removes one original correct answer and calibrated model still falsely answers1/21. Random distractor removal35 reduces3→2 exact; mechanical wording substitution31 reduces3→2. Tiny counts, not robust paraphrase evidence.

Actual one-CPU wall205.76s; peak83,716KiB (including Python and source data). Test candidate extraction15.35s plus shared features/ranking27.68s for125. Not production runtime/whole-model memory figures.

## Reproduction

The prior source-only experiment branch contains exact prior data manifest and fetch scripts. In a new isolated CPU workspace:

1. Reproduce the prior public source pages using the prior branch, or download each URL in prior-data-manifest.json and verify its SHA-256; place the pages and matching data-manifest.json in the parent directory. **No prior model rerun required.** Use exact observed public revision and byte hashes; stop if sources change.
2. Put this folder in the same parent directory as singlehop-v2 and run fetch.py to download the new pages. Verify fresh-manifest.json bytes against the published asset hashes; no silent source substitution.
3. Run freeze.py then experiment.py, or run.sh (one CPU, no paid resources). Separate input/label files are generated locally and not distributed. The DEV selection is sealed before TEST evaluation.
4. For finite source-offset arithmetic evidence only, run rattle/oracle.py. Rattle compiler/theorem/native integration was **not available or run** in this cloud workspace; staged code/proof plus false mutants are not claimed verified. See rattle/README.md.

Exact aggregate metrics, split hashes, source manifest and controls are provided; raw source text, labels, candidate arrays, model weights, private data and unrelated releases are excluded.

## Next meaningful experiment

Do not deploy or continue the same weak lexical ranker based on lower loss or modest exact counts. Candidate recall is no longer the main bottleneck in this scoped test. A stronger supervised semantic relation encoder (possibly a compact neural/hybrid arm) should learn contextual pair/role meaning and must beat a true relation shuffle and support-only controls on entirely fresh groups. Keep direct source span QA distinct from general generation; no hard-coded answer or external retrieval substitution. No AGI claim follows from this result.
