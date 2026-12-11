# The lookup boundary and the full-history memory experiment

## What is established

The archived 6.2B experiment reports a sharp exact-replay boundary: **64/64 correct with seven shared tokens after the identifying token, and 1/64 with eight**. This condition used an answer-only count overlay with weight 64. An ordinary one-count overlay got 0/64 in both conditions. The original long-context router produced no matching features in this sweep. These are recorded model results; this review did not rerun the large checkpoint. See [distance.json](../recorded/distance.json) and its [runner](../recorded/distance.py).

The source of the distinction is inspectable. Each record begins with a different invented identifier and ends in a shared instruction. The count lookup uses at most the last eight tokens. Seven shared tokens leave the identifying token in the key; eight remove it. Retokenizing the original fixtures reproduces 64 distinct suffix keys versus one. A deterministic predictor using only that common key cannot assign different answers to the 64 records. Repeating every observation equally cannot recover information absent from the key. Other Counts routes can carry additional information; this is not a claim that every complete Counts system has an eight-token context limit.

One archived association is `File ZX388, code:` → `751`. The distance runner changes the ending to `, give me the exact code:` (seven tokens) or `, give me the exact stored code:` (eight). It constructs token IDs directly and predicts the first answer token. All 64 answers occupy one token. The zero-gap case preserves a token boundary before the answer; it is not a test of ordinary concatenated digit text. The experiment does not verify that free generation stops after the answer.

## Four different mechanisms

| Mechanism | Evidence and interpretation |
| --- | --- |
| Original 6.2B Plus decoder with temporary answer counts | Archived checkpoint measurements. The overlay contributes only the answer transition to unigram and suffix counts, with either weight 1 or 64. |
| Eight-token suffix counter | The separately labelled `window_cliff.py` uses synthetic integer tokens and no checkpoint. It demonstrates collision geometry, not full-model performance. |
| Added `HistoryCounts` memory | The supplied source counts complete contexts. It optionally compresses contexts sharing all but one token, and adds one vote through the Plus scoring interface for a unique exact match. This is a programmed exact-memory mechanism, not a learned semantic operation. |
| Semantic or identifier-aware selector | Not implemented or validated by this boundary bundle. A parser that explicitly chooses an identifier, or a learned selector, needs its own controls for requested versus excluded IDs, unknown records and changed wording. |

## Archived 6.2B replay results

The 14 conditions use 64 associations each, with gaps of 0, 1, 3, 6, 7, 8, 9, 10, 16, 32, 128, 512, 2,048 and 4,093 tokens. These are **896 replays of the same 64 associations across conditions**, not 896 independent facts or held-out reasoning problems. The source is [test_on_counts.py](../recorded/test_on_counts.py); measurements are in [patch.json](../recorded/patch.json).

| Rank | Replay method | Correct / 896 | Bits per target | Combined index |
| --- | --- | ---: | ---: | ---: |
| 1 | Full-history addition, weight 64 overlay | 896 | 0.720864 | 98.2486 |
| 2 | Full-history addition, one-count overlay | 896 | 1.052315 | 97.4433 |
| 3 | Original decoder, weight 64 overlay | 329 | 3.969436 | 58.7153 |
| 4 | Original decoder, one-count overlay | 0 | 6.571279 | 34.0345 |

The combined index is `50 × accuracy + 50 × clip(1 − loss/reference, 0, 1)`, with accuracy as a fraction and reference 20.5796518655 bits per target. It ranks these replay conditions only. Do not pool it with the synthetic-counter index or use it as an intelligence scale. A one-unit history vote is substantial compared with an individual discounted count; its success does not show that one ordinary native-count update is sufficient.

A stronger collision intervention holds the gap at eight and varies the number of distinct endings. For 1, 2, 4, 8, 16, 32 and 64 distinct keys, the original weighted route reports exactly 1, 2, 4, 8, 16, 32 and 64 correct. The full-history route reports 64 throughout, with no original router activations. See [partial.json](../recorded/partial.json) and [partial.py](../recorded/partial.py).

## Conflicts, unfamiliar records and wording changes

The archived extra-memory decisions are independently reproducible without loading the checkpoint. This review reran the unchanged `HistoryCounts` source on the original synthetic identifiers and targets, using `o200k_base` to regenerate tokenized templates. The derived fixture is labelled as regenerated, not as a raw model trace.

| Control | Strict full-history memory | Exploratory gap mode |
| --- | --- | --- |
| 512 valid paraphrase cases, from 8 templates | 0 votes; 0 retrieved answers | 256 votes; all 256 correct |
| 256 ambiguous cases, from 4 templates | 0 votes | 0 votes |
| 512 requests for something other than the code, from 8 templates | 0 votes | 384 unwanted votes |
| 256 unknown-record requests, from 4 templates | 0 votes | 64 unwanted votes |
| Add a conflicting answer to each of 64 identical contexts | All 64 abstain | Not a separate gap-mode intervention |
| Rebuild the memory with all 64 answers changed | All 64 new bindings returned | Not a separate gap-mode intervention |
| Shuffle record order and serialize/restore | Exact recall preserved | Not a semantic-transfer test |

An abstention means the **added memory casts no vote**; the underlying decoder can still generate a response. Therefore 0/512 strict retrieval is not a measured 0/512 whole-system accuracy. Unknown templates include a genuinely absent ID (`ZX557`), sometimes alongside a stored ID. Gap mode permits intervening words and can return a stored ID's answer when the instruction excludes it or asks about an unknown ID. Its 448 unwanted votes across the 1,024 non-positive cases make it unsuitable as a demonstrated semantic fix.

The conflict test inserts two different labels under the same full context and requires abstention. The changed-answer test clears and rebuilds the store; it does not demonstrate an incremental correction policy. The template set was authored for this diagnostic and repeats each wording with 64 substitutions. These results establish behavior on that set, not broad natural-language generalisation. Exact templates are in [edgecases.json](../recorded/edgecases.json); local checks are in [test_history_controls.py](../test_history_controls.py).

## Provenance and reproduction limits

[SOURCE_MANIFEST.json](../SOURCE_MANIFEST.json) records the original `Counts_Recall_Research.zip` digest, the byte-identical source/data subset, recovered exact decoder dependencies, and the derived tokenizer fixture. All 24 checksums in the original ZIP matched. `native.json` contains 320 raw first-token evaluation rows for its original five-template study, including prompts, token IDs, targets, predictions and true-token probabilities. The distance, full-history and partial-key sweeps retain aggregate receipts and deterministic runner code; their per-row model predictions were not saved in this bundle.

The checkpoint run recorded 6.2B entries, a 42,452,251,279-byte native table, the router SHA-256 and decoder/vendor hashes. The publication references the existing public pinned checkpoint. This audit did not hash or score the 42 GB table again. `runtime6200.py`, `exact_short.py`, `discount_plus.py` and `profile.json` match the recorded source hashes. The existing causal binary also matched its recorded hash; rebuilding with another compiler can produce a different binary hash.

See the [bundle README](../README.md) for fast checks and an optional model rerun. Completed local checks validate source integrity, key collisions and memory behavior. They do not independently validate archived large-model timing, loss or accuracy, and do not use unfinished neural-pilot results.
