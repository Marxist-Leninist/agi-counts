# SGC5 prompt alias regression + separately scoped raw-span selector

Independent follow-up to the unchanged [0/42 Counts-only transfer panel](https://github.com/Marxist-Leninist/agi-counts/tree/513d34c2af12aab601aa65d1cc2c427f457e7883/experiments/sgc5-independent-transfer-20261225). Exact peer Web source and model weights are the same pinned public artifacts. No native model change, SGC6/CLI/13B/neural-hybrid claim, live edit, or new expenditure.

## Actual paired SGC5 representation and decoding

Five independently preserved probe pairs: case-sensitive display label; changed label beyond current-turn cap; changed label beyond prior-turn cap; below-cap last-label reorder; short changed-value positive control. Three literal strings reproduce the earlier reported ordered record counts52/67/39. The private diagnostic note did not specify exact current-question wording for prior turn and short-control full sentence, so those two reconstructed variants transparently produce67/46 records instead of reported85/35. No exact reconstruction claim for those two.

The actual pinned SGC5 extractor produces **identical ordered feature records** for four alias pairs, despite different correct answers. Fresh-session beta0 and beta8 decode at exact same model/options/no prior retrieval avoidance. Across509 paired full-distribution step comparisons (4,096 probabilities each), all byte-identical and greedy sequences identical; all16 paired answers incorrect. The short reconstructed control yields different feature records and all85 compared next-token distributions differ, yet greedy sequences remain equal and all4 answers wrong. Information aliasing is a specific impossibility condition for the deterministic Counts-only path, not an explanation of every failure.

Separate raw UTF8 **gold-offset** oracle recovers all10 target values exactly and tokenizer-roundtrips10/10. Gold offsets are evaluator-supplied and never passed to native model decoding. This is recoverability, not reasoning or a learned capability.

Exact paired receipt SHA025a4b54e727afafb40038677ee8c3346397a94d054653bf92b648dfb5ed2be2. Fixture SHA badfa1ce0fee39fe292668f6d90b751561cfc4c3235f822a1d234f4bf4b06f5b. Local generated replies excluded; only hashes/evidence aggregates.

## Distinct raw-span extraction path (synthetic template diagnostic)

This is a **separate explicit question/current-source/prior-source interface**, not a native SGC5 modification. New synthetic source and query templates are disjoint across train/dev/test; nonce entities/values, exact UTF8 source offsets and target labels are generated locally. No original alias fixture used by the learned models. Candidates are generic contiguous lexical token spans; target labels/offsets hidden during inference. These templates deliberately express explicit record structure and lexical entity/attribute matches, not representative unrestricted natural language.

Train528 (384 known,144 unknown), DEV132 (96/36), untouched TEST264 (192/72). Actual original run wrote all1320 arm×row test span selections before cloud transport interrupted its later controls. Independent recovery verified every actual source byte slice, exact answer/offset and threshold decision against frozen inputs/labels; did not retrain or replay test generation. DEV selection sealed before test. The incomplete original run did not save learned weights; additional recovered controls use deterministic guarded lexical only and explicitly do not claim learned extra controls.

| Arm (DEV-calibrated) | Exact evidence/192 known | Correct unknown/72 | Wrong emitted |
|---|---:|---:|---:|
| Direct lexical | 180 | 56 | 16 |
| Learned count scorer | 90 | 72 | 0 |
| Learned sparse linear scorer | 115 | 61 | 17 |
| Generic guard + lexical | **192** | **72** | **0** |
| Generic guard + learned linear | **192** | **72** | **0** |

Direct lexical before calibration also scores192/192 known, but wrongly emits all72 unknowns. The explicit generic guard requires full query-core lexical match in evidence, chooses requested current/prior source or latest matching record, and rejects equal-authority conflicting different evidence. It also handles repeated consistent values. **The learned scorer gives no gain over deterministic guarded lexical; the explicit structure guard is required for this scoped outcome.** Both guarded selectors agree255/264 literal selected spans; all nine differences are valid alternative duplicate-consistent offsets, not failed values. Each of11 predeclared heldout families24/24: single, case, latest, stale-current, prior-requested, conflict unknown, absent unknown, stale-only unknown, near-cap, over-cap, duplicate-consistent. Near-cap target word positions58–65 (2 beyond64), beyond-cap80–93 (all24 beyond64). No claim of general language, ambiguity resolution beyond this structure, or actual native Counts training gain.

Recovered deterministic guard control: original60/60 exact and same actual stored output; evaluator changed only target source value (gold offsets used only to construct altered input), altered60/60 exact, paired60/60; query entity changed to absent nonce60/60 unknown. Learned changed-value/absent controls unavailable due transport stop, no model replay. Source byte offsets checked independently on all1320 original selections. Corrected recovery receipt SHA2285bb33cbfb7d2bed40a66aa71a26b64b1c1345f858c3ba57a903bbd8e0032c. Frozen SHA003f413a6d233e986688787b0f8b3c9fdc6f3446a23d50a02382785d392edeb4, DEV sealed21b691d052f2db1f4f12fcf3d996b84e5f06af0de64f51e6e853af8501499ff3, local stored audit SHA00576410a926d349476718493fd46a24d59b5c468199bdad4b9f902579f6ce3e. Audit not published as raw data; source generator and independent scoring available.

## Reproduction

Use the earlier source-only transfer branch fetch_source.py and fetch_assets.py to obtain exact public peer JS and weights in a new workspace. Place this folder as alias-v1 below that workspace.

    node alias-v1/freeze_alias.js
    node alias-v1/paired.js
    cd alias-v1/span-selector
    python generate.py
    python selector.py

The full original selector script will create a complete test span audit and extra controls on a stable host. recover_receipt.py is the independent recovery checker for the exact observed original frozen/test audit hash; it does not retrain. It verifies source spans and executes only matched lexical controls. Generated synthetic inputs/labels and outputs remain local; no raw training corpus, retrieved replies, or peer model weights included in this source-only release.

No Rattle theorem is claimed for this new extraction code. Previous exact arithmetic proof and staged span contracts are separate; source-offset validity here was checked by actual byte-slice assertions and independent recovery, not a compiler/OS or semantic proof.
