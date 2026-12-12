# AGI Counts

**Completed model study — 12 December 2026:** [Native Counts with learned attention: source, frozen data, all results and ablations](releases/native-binding-2026-12-12/README.md). The trained hybrid averaged 33.33% on the held-out one-token binding test; removing Counts from the same trained weights changed none of its 1,536 predictions. The study missed its predefined transfer targets and is published with the failed cases and additional uniform-distribution diagnostic.

**Latest research release — 11 December 2026:** [Runnable 6.2B source and checkpoint, generalisation protocol, completed ablations and storage evidence](releases/research-2026-12-11/README.md).

[Public 6.2B checkpoint and source mirror](https://huggingface.co/ScAGI/agi-counts-6200m) · [Download and verify](releases/research-2026-12-11/CHECKPOINTS.md) · [Research status](releases/research-2026-12-11/docs/RESEARCH_STATUS.md)

The current release separates exact recall from transfer to new wording and operations. It includes the indexed compressed-table runtime, a three-seed reference pilot with all failed results retained, and a two-year research plan. The checkpoint is stored once on Hugging Face; the source and reproducible evidence are here.

## Earlier release archive

The historical release below describes earlier byte-level checkpoints and capability layers. Its model sizes, tokenizer, scores and architecture claims should not be applied to the later 6.2B hybrid.

### AGI Counts — upgraded release v1

**December 2026 research archive:** [Paper, Lean proofs, code, reasoning tests and reproducible CNT1 checkpoint](releases/attention-2026-12-03/README.md). The best measured text preset is retrieval with rare-context temperature softening. The previous release below remains intact.

A byte-level **counting** language model family: exact n-gram tallies with
backoff-style mixing. No gradient training, no neural weights — the model is
its count tables, which makes it fully inspectable and instant to "train"
(one tallying pass). This release packages the original model, the scaled
model, the capability layers built around them across 16 research rounds,
the training corpus, and the full research log with honest scores —
including the zeros.

**MODEL vs SYSTEM.** Following the project owner's criterion, scores are
reported in two kinds. *Model* scores are what the learned count tables do
on their own (the BPB table, the suffix-recall tests). *System* scores come
from the tables plus inference-time structure built around them (retrieval,
slot-copy, extraction, chaining). Both are reported; they are never blended.

## Checkpoints (non-pickle formats only)

| File | What | Size | SHA-256 |
|---|---|---|---|
| `checkpoints/counts-original.cnt1` | Original model, orders 0–8, 56,250 contexts, 456,631 stored count pairs (CNT1 format) | 3,126,913 B | `7ee55881119b970609b5cfc921a602ef5f56e3f74f9d9c5832bc87649b54dcca` |
| `checkpoints/counts-scaled.npz` | Scaled model, orders 0–10, 4,241,779 contexts, trained on the 36.85 MB Gutenberg corpus below (NPZ arrays; layout documented in `tools/export_scaled_npz.py`) | 45,153,052 B | `3902861c66fe73ab38da7405449a723f08ce167a9c8ca2eb89f49ef30da784fc` |

**Verification (run before publication, `tools/verify_*.py`):** both
checkpoints were loaded from the shipped files and re-scored on the frozen
held-out set (108,892 bytes, 15 passages; the set itself is *not* in this
release — see Exclusions).

- Scaled NPZ: **BPB 1.962101 vs recorded 1.962101 — max per-passage
  deviation 0.00e+00** (bit-exact reproduction from the NPZ).
- Original CNT1 with the shipped v4 code: **BPB 2.0064** — per-passage
  values match the recorded Round 5 reference (see
  `checkpoints/verification.json` for the full table).

## Scoreboard — frozen held-out set (BPB, lower is better) — MODEL scores

| System | BPB | Authored split | Public-domain split |
|---|---|---|---|
| 905B step 9428 (separate transformer, for scale) | 2.6756 | — | — |
| AGI Counts base | 2.1625 | — | — |
| + retrieval (Round 1) | 2.0851 | — | — |
| v2 / v3 / v4 (retrieval + slot-copy + aliases) | 2.0064 | 2.1791 | 1.9443 |
| Scaled base (Round 4, 75× contexts) | 1.9621 | 2.3977 | 1.8053 |
| Scaled + v2 retrieval | **1.8477** | 2.2767 | 1.6933 |

Reference point only (different text): GPT-3.5 ≈ 0.99 nats/token
log-perplexity as reported by OpenAI/METR. Counts is not close to that,
and this README does not pretend otherwise.

## Capability results — SYSTEM scores (structure around the tables)

- **Medication log formatting** (synthetic benchmark in the real SG MCP log
  format): base model 0/20 → v3 slot-copy **20/20**, fresh held-out
  **32/32** (unseen items, units, dates, phrasings); v4 alias learning
  **24/24** held-out with **16/16 aliases resolved** (e.g. a shorthand
  taught in-context is written under its canonical name — no pair is
  hardcoded). General BPB cost of the copy layers: zero (2.0064 unchanged).
- **One-shot CLI command generation** (Round 6): **14/14 exact**, 84/84
  slots; generated training scripts executed and produced the requested
  checkpoints (3/3). Base model: 0/14.
- **Failure recovery** (Round 7): demonstrated bug families repaired
  **14/14** on unseen code surfaces; novel failure families 0/4 — it
  cannot improvise repairs it was never shown.
- **Open-ended agent tasks** (Round 8): **0/8** for every configuration.
  The model re-enacts the nearest worked example instead of aiming at the
  prompt. This is the family's clearest measured failure.
- **Generalisation layer** (Round 16): two-fact combination **30/30**
  (3-hop stretch 4/4), taught paraphrases 22/22, untaught inflections 9/9,
  controls 18/18, **zero wrong answers in 88 items** — and untaught
  *vocabulary* **0/9**: a relation expressed with a never-demonstrated verb
  is invisible to it. That lexical wall is the current research frontier
  (corpus-grounded synonym induction is Round 20, in progress, not in
  this release).
- **Prose reader** (Round 14): extractive QA over ordinary prose, held-out
  **43/64** with 3.1% hallucination and perfect abstention on
  false-presupposition traps; on a SQuAD 2.0 slice it scores 3/128 exact —
  *below* the peer implementation's reported 9/128. Short prose works;
  Wikipedia-grade prose does not, yet.
- **Graduation battery baseline** (frozen acceptance suite, bars set in
  advance): stock Counts scores abstraction **0/40**, substitution
  **0/16**, combination **0/30**; integrity controls it genuinely owns
  pass (meds **76/76**, BPB 2.0064). The battery items themselves are
  excluded from this release to preserve their held-out status.

## Limitations, in plain words

- The counting core memorises and copies surface text. It learns no
  abstractions: unrelated-in-form words are unrelated to it, values are
  not variables to it, and scale buys fluency, not recall or reasoning
  (Round 4: 75× the contexts improved BPB but not long-range recall).
- Every capability above the BPB table comes from structure added around
  the core — retrieval, slot-copy, template copy, extraction, chaining.
  The core contributed fluency and selection, never the clever part.
- Training is a single tallying pass: no error signal, no credit
  assignment. What counting tables cannot yet hold is the research output
  that sets the next targets.

## Corpus

`corpus/corpus.bin` (36,852,763 B, SHA-256
`2968363a3ded15fe7b298d2054d3dfa31f85b1c2d359a6ac3a2093bd26f3cff0`) —
54 Project Gutenberg books, headers stripped, public domain.
`corpus/corpus_inventory.json` lists every book. Leakage control: the five
evaluation works were excluded by title before download, and a 48-byte
shingle audit against the frozen evaluation passages found 0 hits.

## Privacy audit (run before publication; `tools/privacy_audit.py`)

Every file in this release was scanned for email addresses, credential /
API-key shapes, password assignments, UK mobile numbers, card-like digit
runs, and personal / health terms. The NPZ was scanned via its
decompressed payload; row-respecting rescans separated genuine text from
archive artefacts.

- **Corpus: clean.** No emails, no credential shapes, no personal or
  health terms. (Digit runs flagged by the generic card pattern are
  numerals inside public-domain book text.)
- **Checkpoints: clean.** The original CNT1 produced no hits. For the
  scaled NPZ, a row-respecting rescan of the decompressed payload found
  zero personal terms in any context row, and exactly one
  credential-shaped byte pattern: a 105-byte alphanumeric run inside the
  order-6 *entry-byte stream* (the scrambled sequence of continuation
  bytes), surrounded by gibberish byte soup — a coincidence of byte
  concatenation, not a credential (a real token of that family is ~38
  characters; the pattern does not occur anywhere in the corpus the
  model was tallied from). The "suso"/"scagi" flags were artefacts of
  scanning archive bytes across row junctions; neither word occurs in
  the corpus or in any stored context.
- **Code and research log:** the medication names Wakix and Sunosi and
  the shorthand "suso" appear as *synthetic teaching/test examples* in
  the alias-learning code comments and round reports (the meds-log format
  was a benchmark task; the shorthand example was the project owner's own
  test input to the isolated demo). There is **no dose history, no real
  log entry, and no personal health record** in this release.
- **Hard exclusions, applied regardless of scan results:** the demo's
  cached meds snapshot and all real meds entries; the owner's real SG MCP
  workflow logs; the GPT-OSS fine-tune dataset; **all frozen evaluation
  items** (graduation battery, every held-out set); all credentials and
  tokens; anything from outside the AGI Counts project directories.

## Layout

- `code/` — v4 predictor (`counts_retrieval.py`, loader pointed at the
  shipped CNT1), the Round 16 generalisation layer, the NPZ scaled-model
  loader, and the scaleup / recovery / reader / graduation / agent /
  harness code as run. Research code, not a packaged library: some files
  reference their original round directories.
- `checkpoints/` — the two models above + `verification.json`.
- `corpus/` — training corpus + inventory.
- `research-log/` — the rounds' RESULTS.md reports, unedited.
- `tools/` — the checkpoint exporter, the two verification scorers, and
  the privacy audit script used for this release.

## Quick start

```python
import sys; sys.path.insert(0, 'code')
import counts_retrieval as cr            # original model + v4 layers
bits, n = cr.score_bytes_v4(b'some text', params)   # see research log for params

import scaled_model_npz                  # scaled model from the NPZ
p = scaled_model_npz.predict(b'preceding bytes')    # 256 next-byte probabilities
```
