# AGI Counts — Round 4: the scale test

Scott's direction: keep improving AGI Counts, make it more AGI, and
"smaller is not better, bigger is" — scale wins. This round tests that
thesis on the counting-model approach itself: train a *much* bigger
Counts model and measure it on the same frozen held-out set, with the
same scoring methodology, against the standing scoreboard.

All work is in this directory. The Round 1–3 folder
(`~/workspace/agi-counts-retrieval/`) was only read; its retrieval code
was copied here (`code/counts_retrieval_copy.py`), never modified.

## What was built

**Corpus** — 54 public-domain books from Project Gutenberg
(gutenberg.pglaf.org mirror), headers/footers stripped,
**36,852,763 bytes** of body text: Dickens, Twain, Melville, Brontë,
Eliot, Hardy, Conrad, Kipling, Wells, Stoker, Collins, Thackeray,
Dumas, Tolstoy, Dostoevsky, Poe, James, Wharton, Crane, Verne, Baum,
Montgomery, Alcott-era fiction, plus Plato, Machiavelli, Marcus
Aurelius, Mill, Paine, Franklin, Douglass, Thoreau, Sun Tzu, Milton,
Whitman, Dickinson and others. Full inventory with titles and sizes:
`corpus_inventory.json`.

**Leakage control (critical rule, enforced two ways)**
1. The five public-domain sources of the frozen eval set were excluded
   *by work*, before download: Austen's *Pride and Prejudice* (#1342),
   Darwin's *Origin of Species* (#1228), Doyle's *Adventures of
   Sherlock Holmes* (#1661), Carroll's *Alice's Adventures in
   Wonderland* (#11), Shelley's *Frankenstein* (#84). The prep script
   hard-refuses any book whose title matches one of these works.
2. After assembly, a shingle audit: 2,932 shingles of 48 bytes sampled
   at stride 37 across all 15 eval passages were searched in the
   corpus — **0 hits** (`leakage_check.json`).

Failed downloads (mirror timeouts on every route tried, noted for
honesty): *Oliver Twist*, *Les Misérables*, *War and Peace*, *The
Brothers Karamazov*, Emerson's essays, the complete Shakespeare,
*The Federalist Papers*, *The Wealth of Nations*. Total data fetched
including retries: ~45 MB (cap was 300 MB).

**Model** — byte-level counting model, orders **0–10** (original:
0–8), trained by exact counting over the whole corpus (numpy
sort/unique; every lower order is an exact aggregation of the order-10
table). Prediction semantics are byte-for-byte the original page's
`predict()`: start uniform; for d ascending, scale by a/(tot+a) and
add count/(tot+a) with a = alpha[d] + beta·(distinct followers),
beta = 4, alpha = [256, 256, 0.125×7] extended with 0.125 for orders
9–10 (the only deviation, forced by the two extra orders).

Distinct contexts found: **36.2M**. Pruning (minimum context total,
chosen for RAM): orders 0–4 unpruned, 5: ≥2, 6: ≥3, 7: ≥5, 8: ≥5,
9: ≥10, 10: ≥10 → **4,241,779 contexts kept**, serialised as a
168,176,713-byte pickle.

| | original Counts | scaled (this round) |
|---|---|---|
| training text | (unknown, small) | 36.85 MB, 54 books |
| orders | 0–8 | 0–10 |
| contexts | 56,250 | **4,241,779 (75×)** |
| model size | ~3.1 MB | **168 MB (54×)** |

## Frozen held-out BPB (lower is better; 108,892 bytes, 15 passages)

| model | overall | authored (modern) | public-domain |
|---|---|---|---|
| 905B step 9428 (reference) | 2.6756 | 2.7222 | 2.6589 |
| Counts base (original) | 2.1625 | 2.2989 | 2.1134 |
| Counts + retrieval (Round 1) | 2.0851 | — | — |
| Counts + v2 retrieval (Round 2) | 2.0064 | 2.1791 | 1.9443 |
| **Counts scaled base (Round 4)** | **1.9621** | 2.3977 | **1.8053** |
| **Counts scaled + v2 retrieval (Round 4)** | **1.8477** | **2.2767** | **1.6933** |

Per-passage numbers: `score_base.json`, `score_v2.json`. The retrieval
layer is Round 2's v2 exactly (copied code, round2_params values),
with its base distribution supplied by the scaled model.

## Probes ("more AGI" behaviours) — `probes.json`

Identical-suffix test (60 decision points; the last 8 bytes are
identical, the answer depends on a fact ~25+ bytes back) and fact
recall with the query pushed ~200 / ~500 / ~1000 bytes after the
facts were stated (60 points each). Argmax accuracy:

| predictor | suffix | ~200 B | ~500 B | ~1000 B | controls (20) |
|---|---|---|---|---|---|
| old base | 2/60 | 2/60 | 2/60 | 2/60 | 8/20 |
| scaled base | 1/60 | 1/60 | 1/60 | 1/60 | **12/20** |
| old base + v2 | 60/60 | 60/60 | 60/60 | 59/60 | 8/20 |
| scaled base + v2 | 60/60 | 60/60 | 60/60 | 60/60 | **12/20** |

## Verdict — did scale help?

**Yes on prediction, with one honest asterisk; no on long-range
recall, where retrieval remains the mechanism that works.**

- The scaled base model *alone* (1.9621) beats the old base (2.1625)
  and even beats Round 2's retrieval-augmented model (2.0064).
  Adding the same retrieval layer on top gives the best score yet,
  1.8477. Scale and retrieval stack; neither replaces the other.
- The asterisk: the improvement is concentrated in the
  public-domain split (2.1134 → 1.8053 base). On the modern authored
  split the scaled base is slightly *worse* than the old base
  (2.3977 vs 2.2989) — because this corpus is entirely pre-1923 text
  while the original Counts model was evidently trained on something
  more modern. That is a corpus-era effect riding along with the
  scale effect, and the byte-weighted total flatters it because the
  PD split is 74% of the eval bytes. A scale test with a modern
  corpus mixed in would separate the two effects; this round does not
  claim to.
- Scale did nothing for long-distance fact recall in the base model
  (1–2/60 at every distance): growing the window from 8 to 10 bytes
  cannot reach a fact 200–1000 bytes back, and no amount of extra
  counting changes that. The retrieval layer scores ~60/60 at *every*
  distance for both base models — it is indifferent to distance
  because it searches the whole prefix. If Counts is to feel "more
  AGI", the path visible from here is scale for fluency (plus a
  modern-text corpus) *and* retrieval for memory — not scale alone.
- Everyday completion quality did improve with scale: controls rose
  8/20 → 12/20 for the base model, and greedy continuations are
  noticeably more grammatical (period-flavoured) text.

## Files

- `corpus/` — the 54 downloaded books; `corpus.bin` — stripped,
  concatenated training text; `corpus_inventory.json`
- `leakage_check.json` — shingle audit (0 hits)
- `stageA_stats.json` — distinct contexts/pairs per order, pre-pruning
- `model_scaled.pkl` + `model_info.json` — the model (4,241,779 contexts)
- `score_base.json`, `score_v2.json` — frozen-set results
- `probes.json` — suffix / fact-distance / control results
- `code/` — download, prep, leakage check, counting (stage A),
  model build (stage B), model loader, frozen scorer, probes
