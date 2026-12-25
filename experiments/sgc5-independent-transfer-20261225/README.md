# Independent SGC4 / SGC5 semantic sidecar transfer gate

This is a narrow, **negative synthetic relation-binding/abstention diagnostic**, not a general measure of intelligence. It uses the exact published peer offline Web models and JavaScript engine on independent self-authored novel questions. No training, neural hybrid, algebra router, debugger, browser/liveness or 13B model was tested or changed.

Public peer source [f588c8661112be4ebb1c6052a147dfd409cf6458](https://github.com/Marxist-Leninist/agi-counts-chat/tree/f588c8661112be4ebb1c6052a147dfd409cf6458) and [HF ca09d467fadfc9077cccb76c1c029bb134c42552](https://huggingface.co/ScAGI/agi-counts-chat/tree/ca09d467fadfc9077cccb76c1c029bb134c42552), MIT declared. All four exact model/tokenizer hashes independently matched the public receipts. Public fixture replay 5/5 integer query vectors, independent selected dot calculations and step-zero argmax matched, max probability error 5.72e-8. This establishes local engine/fixture reproduction, not semantic correctness.

## Method

72 self-authored prompts frozen before inference (4 DEV and14 TEST groups; each direct, natural paraphrase, changed value and absent-source version). 56 TEST prompts: 42 answerable,14 unknown. Invented entities/values, explicit source facts, two-hop relations, roles and prior-user context are included. New combinations are independent authored probes, but the complete training corpus was not available to establish global source disjointness. The fixtures do not form a representative language benchmark.

All generation uses the published app's 72-step greedy semantic-only configuration and anti-repetition/EOS adjustments. SGC4 v1 Web is a separate earlier checkpoint; SGC5 Web beta_sem=0 vs 8 holds weights/tokenizer/generation exactly fixed and isolates the actual SVD32 sidecar. Strict scoring allows only the target or a short simple answer prefix; loose scoring accepts a target mention without uncertainty. Clean unknown requires an explicit concise abstention, distinct from a generic or hedged irrelevant response. No test labels supplied to inference.

| Model | Exact /42 | Loose /42 | Clean unknown /14 | Both original+paraphrase /14 | Both original+changed /14 |
|---|---:|---:|---:|---:|---:|
| SGC4 v1 Web | 0 | 0 | 0 | 0 | 0 |
| SGC5 same Web, beta=0 | 0 | 0 | 0 | 0 | 0 |
| SGC5 same Web, beta=8 | 0 | 0 | 0 | 0 | 0 |

For beta8, mean top-three retrieved ID Jaccard is .0643 on paraphrases, .7786 on changed values, and .6214 on unknown queries. Ten of fourteen changed-value variants preserve the same wrong generated reply. Beta0 preserves eleven. The sidecar's reported top cosine reaches .9826 despite zero useful exact/loose answers. High retrieval similarity is not evidence of source binding.

Separate external confidence threshold calibrated on DEV (not existing native model policy) abstains on all SGC4 test prompts; beta0/beta8 both emit3/56, all wrong including one unknown. The >=15% DEV coverage alternative beta8 emits13 wrong/56; no model qualifies. On unknown probes four SGC4 outputs contain an uncertainty phrase, zero clean abstentions; neither SGC5 arm contains an uncertainty phrase. The strict result should not be confused with absence of any uncertainty wording.

The published peer teacher-forced benchmark reports SGC4 Web 1.7081 bpb, SGC5 semantic Web 1.7036, adaptive TS7.4M hybrid 1.2455 on 119 Everyday Conversations. Those are not this independent free-generation binding test. In the peer [evaluation code](https://github.com/Marxist-Leninist/agi-counts-chat/blob/f588c8661112be4ebb1c6052a147dfd409cf6458/src/eval_sgc5_full.py), beta=8 is an explicit override when the raw OASST NLL sweep prefers zero (5.11314 vs5.11936). This is a heuristic, not the validation NLL minimizer. It is not evidence of leakage by itself.

## Reproduce

On a new isolated CPU workspace with Node 24 and Python 3:

    python fetch_source.py
    python fetch_assets.py
    python freeze_cases.py
    node gate.js
    node fix_sgc4_gate.js
    python verify.py

The first aggregate receipt preserves a diagnostic-only implementation mistake: SGC4 top-turn score property is sc, not score, so its margin was null. The correction script recomputes only preparation margin for the identical 72 immutable SGC4 outputs; original sMax/top-three identities match exactly, all native generated outputs unchanged, same DEV threshold grid/objective. It does not rerun generation or tune TEST. Final corrected receipt SHA c4e960e7237528c394d0de77c7cbb0a8d1b3f0ee5513d2d662ec4ccbd6770e29. Independent Python rescoring verified all 216 generated outputs, parity, native and pair counts plus corrected confidence aggregates. Original receipt is preserved as provenance rather than silently replaced. Timing (4.37s actual CPU run, peak136,816KiB) is this local narrow test, not a production throughput comparison.

The publication contains test source, manifests and aggregate evidence only. Raw generated responses, retrieved source snippets, model weights and raw training/validation corpora are not included. The self-authored fixture generator recreates the exact 72-prompt frozen input hash; the independent scoring script verifies generated outputs locally. No external user queries, paid resources or model deployment.
