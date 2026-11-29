# AGI Counts + Retrieval — Results

An independent duplication of Dot's "Counts retrieval" build: the AGI Counts
byte-level counting model (orders 0–8) plus a causal retrieval cache that
searches the preceding text for earlier occurrences of long suffixes of the
current context — instead of only counting the last 8 bytes.

## Design

- **Base model**: the original AGI Counts predictor, reimplemented exactly
  (CNT1 blob from Scott's copy of the page; alpha = [256, 256, 0.125×7],
  beta = 4). Sanity check: re-scoring the frozen set with the base model
  reproduced the reference numbers **exactly**, per passage and overall
  (2.1625 BPB).
- **Retrieval layer** (`counts_retrieval.py`): to predict byte *i* of a
  passage, search the already-seen prefix of the *same* passage (strictly
  causal — an occurrence only counts if the byte that followed it is also
  already seen) for occurrences of suffixes of the context with length
  L from `max_len` down to `min_len` (9–32 bytes, i.e. beyond the base
  model's 8). Take the longest L that occurs, count the bytes that followed
  those occurrences (optionally adding L−1 counts at a discount), and mix:

      λ_eff = λ · N / (N + κ)        (N = number of retrieved occurrences)
      p = (1 − λ_eff) · p_base + λ_eff · p_retrieval

- **Context resets per passage**, identical protocol to the original
  scoring (`~/workspace/agi-counts-eval/score.py`).

## Development tuning (no test leakage)

- Dev split = **first halves only** of the five public-domain passages
  (40,030 byte positions). The authored passages were never used for tuning;
  no parameter was fit on any full held-out passage.
- Grid: max_len ∈ {16, 24, 32}, min_len ∈ {9, 12}, second-order discount
  ∈ {0, 0.5}, λ ∈ {0.2, 0.35, 0.5, 0.65, 0.8}, κ ∈ {1, 3, 10}
  (180 combinations).
- Base model on dev: **2.1335 BPB**. Best retrieval: **2.0718 BPB**.
- Selected parameters (first config reaching the best dev score):
  `max_len=16, min_len=9, second_weight=0.5, λ=0.8, κ=1.0`.
  Retrieval fired on 10.4% of dev positions.
- Note: max_len 16, 24 and 32 **tied** on dev (all reached 2.0718) — prose
  rarely contains exact repeats longer than ~16 bytes, so dev could not
  distinguish them. This matters below.

## Frozen held-out set (identical protocol, all 108,892 bytes)

| Split | Base Counts | + Retrieval | Δ |
|---|---|---|---|
| **Overall** | 2.1625 | **2.0851** | −0.0774 |
| Authored (10 passages) | 2.2989 | **2.2619** | −0.0370 |
| Public-domain (5 passages) | 2.1134 | **2.0214** | −0.0920 |

The retrieval variant improved **every one of the 15 passages**. Largest
gains: Darwin 2.0514 → 1.8954, Carroll 2.2536 → 2.1172, maths explanation
2.3810 → 2.2889. Smallest: libraries essay 2.1169 → 2.1121.
(For reference, the 905B at step 9,428 scored 2.6756 on this set — both
Counts variants remain ahead of it on pure next-byte prediction.)

## Identical-suffix test (Dot's test, duplicated)

60 decision points in 30 pairs across 6 categories (favourite fruit/colour,
pet, city, car, instrument). Each pair establishes two different
name→value pairings, adds filler sentences, then asks again for one name.
The last 8 bytes of context are **identical** within a pair; the correct
next byte depends on the name, ~25+ bytes back. By construction the base
model produces identical distributions for both members of a pair.

| Model | Accuracy |
|---|---|
| Base Counts | 2/60 = 3.3% |
| + Retrieval (dev-selected params) | **50/60 = 83.3%** |

The base model's only two hits ('apple', 'azure') are where its single
argmax happened to coincide with one member's answer.

**Controls** (20 prompts where the last 8 bytes alone determine the next
byte, e.g. "fish and ch…", "the United St…"): base 8/20, retrieval 8/20 —
**identical**. The retrieval layer did not wreck a single easy case (it
rarely fires on short prompts). Absolute control accuracy is low for both
models; the comparison that matters is the parity.

### Diagnostic: why 10 suffix cases failed (post-hoc, labelled as such)

All 10 retrieval misses were in the fruit and colour categories — the two
whose templates ("… 's favourite fruit is ") are 27–28 bytes long, so the
name sits **more than max_len=16 bytes** before the decision point and the
16-byte suffix matches both pairings. Re-running the dev-tied max_len=32
sibling (same λ, κ, discount) as a diagnostic:

| max_len=32 diagnostic | Score |
|---|---|
| Frozen overall / authored / PD BPB | 2.0858 / 2.2619 / 2.0224 |
| Identical-suffix accuracy | **60/60 = 100%** |
| Controls | 8/20 (unchanged) |

Its frozen-set BPB is indistinguishable from the headline model
(2.0858 vs 2.0851), while it fixes all long-template cases. The browser
page therefore ships the max_len=32 sibling; the headline Python numbers
above remain those of the dev-selected parameters, un-retuned.

## Demo (`demo.py`)

Prompt: "Anna's favourite fruit is mango. Henry's favourite fruit is kiwi.
[filler] … Henry's favourite fruit is "

- Base greedy continuation: `"a strong and"`
- Retrieval greedy continuation: `"kiwi. The ma"` ✓

## Deliverables

- `counts_retrieval.py` — base model + retrieval predictor.
- `tune_and_score.py` — dev tuning + frozen-set scoring → `results.json`.
- `suffix_test.py` — identical-suffix test + controls →
  `suffix_test_results.json`.
- `diag_maxlen32.py` — the max_len=32 diagnostic → `diagnostic_maxlen32.json`.
- `demo.py` — the demo above.
- `agi-counts-retrieval.html` — single self-contained page (same blob as
  the original) with the retrieval predictor in JavaScript
  (max_len=32 sibling). Verified in Node: it loads the model and produces
  the identical greedy continuation ("kiwi. The ma") as the Python version.
  Built by `build_html.py`.

## Verdict

The retrieval variant **beats the base model on every measure that was
pre-registered**: lower BPB overall and on both splits of the frozen set
(with gains on all 15 passages), and a decisive win on the
identical-suffix test (83% vs 3%; 100% for the max_len=32 sibling) with
zero damage on controls. The prose gain is real but modest (−0.077 BPB),
because exact long repeats are uncommon in ordinary text (retrieval fired
on ~10% of positions); the dramatic gain is exactly where Dot's test aimed
— information established far beyond the 8-byte window.

---

# Round 2 (2026-11-29)

Scott asked for the retrieval model to be improved further, and Dot raised
a fair criticism of Round 1: the max_len=32 sibling's 60/60 on the
identical-suffix test was chosen *after* seeing that test's misses, so the
perfect score was not clean evidence. Round 2 answers that criticism with
a pre-registered fresh test, then improves the model tuning **only** on
the Round 1 dev split, then scores once.

## 1. Fresh identical-suffix test (pre-registered, frozen before any run)

A brand-new test was generated and frozen **before any model was run on
it**: new names (Priya, Tomas, Ingrid, …), new categories (collecting,
cheese, birthplace, village league, soup, workshop repairs, dream
language, parish newsletter), new templates, new fillers, and
name-to-decision distances of **14–53 bytes** — deliberately including
distances beyond 32 bytes for the two longest templates.

- Frozen at **2026-11-29T09:46:10Z**; 80 decision points (40 pairs,
  8 categories) + 20 new controls.
- SHA-256 of the canonical case list:
  `3241c10330e748a66469ac9fb1c7d18bc9b81c5daf807acd4a9798ca2f3161e4`
  (see `FRESH_SUFFIX_FROZEN.md`; the runner verifies the hash before
  scoring). Generator: `fresh_suffix_test.py`; runner:
  `run_fresh_suffix_test.py`; results: `fresh_suffix_results.json`.

| Model | Fresh suffix accuracy | Controls |
|---|---|---|
| Base Counts | 3/80 = 3.7% | 6/20 |
| Round 1 retrieval (max_len=16, dev-selected) | 60/80 = 75.0% | 6/20 |
| Round 1 max_len=32 sibling (post-hoc in Round 1) | 68/80 = 85.0% | 6/20 |
| **Round 2 v2 (below)** | **75/80 = 93.8%** | 6/20 |

By name distance, the 32-byte sibling: ≤20 bytes 40/40, 21–40 bytes
18/20, >40 bytes 10/20. Its misses concentrate exactly where its window
runs out — the workshop (52–53 bytes) and newsletter (49–50 bytes)
categories, where it falls back to the partner's value (5/10 per such
category, i.e. chance within the pair).

**Dot's criticism was correct.** The 60/60 did *not* replicate on fresh
material: the honest fresh-test score for the 32-byte sibling is 85%,
not 100%. It is still a decisive win over the base model (3.7%) — but
the Round 1 headline should have been the dev-selected model's score,
and on fresh material that model scores 75%.

## 2. Model improvements (tuned on the dev split ONLY)

Staged ablation on the Round 1 dev split (first halves of the five
public-domain passages, 40,030 positions; base dev BPB 2.1335, Round 1
model 2.0718 — recomputed here as a sanity check and matched exactly).
A change was kept only if dev BPB improved. Full history:
`dev_ablation.json`; script: `tune_round2.py`.

| Stage | Change | Dev BPB | Kept? |
|---|---|---|---|
| 0 | Round 1 model (longest-match only, max_len=16) | 2.0718 | — |
| A | Aggregate all match lengths, max_len 16→32/48/64 | 2.0700 | yes (48; 32/48/64 tied to 3 decimal places) |
| A | Length discount γ=0.9 on shorter levels | 2.0701 | no (no help) |
| A | Position discount ρ=0.5 per 500 bytes | 2.0852 | **no — hurt** |
| A | min_len 9→12 | 2.1019 | **no — hurt** |
| B | **+ Word-level retrieval** (current word prefix + previous word), weight 1.0 | **2.0087** | **yes — the big win** (fires on 46.1% of dev positions) |
| C | + Fact retrieval ("X's … is " stem matching) | 2.0087 | **no — it fired on 0.0000 of dev positions**; the ~1e-5 differences were summation noise, so its weight is set to 0 (mechanism remains in the code, disabled) |
| D | λ scaled by match length (boost 0.5) | **2.0061** | yes |

Final v2 parameters (dev BPB **2.0061**, verified end-to-end through the
shipped `predict_v2` path): `max_len=48, min_len=9, len_gamma=1.0,
pos_rho=1.0, λ=0.9, κ=1.0, w_word=1.0, w_fact=0.0, lam_len_boost=0.5`
(`round2_params.json`). The v2 predictor is in `counts_retrieval.py`
(`agg_retrieval_counts`, `word_retrieval_counts`,
`fact_retrieval_counts`, `predict_v2`).

The lesson of the ablation: aggregating longer byte matches bought
almost nothing on prose (2.0718 → 2.0700). **Word-level retrieval bought
nearly everything** (→ 2.0087) — prose repeats words far more often than
it repeats long byte strings.

## 3. Final scoring (improved model, run once)

Script: `final_score_round2.py`; results: `round2_results.json`.

**Frozen held-out set (108,892 bytes):**

| Split | Base | Round 1 retrieval | **Round 2 v2** |
|---|---|---|---|
| Overall | 2.1625 | 2.0851 | **2.0064** |
| Authored | 2.2989 | 2.2619 | **2.1791** |
| Public-domain | 2.1134 | 2.0214 | **1.9443** |

All 15 passages improved over Round 1 as well (largest: Darwin
1.8954 → 1.7817; smallest: Doyle 2.1568 → 2.0892 against base — every
passage is below its base score by ≥0.09 BPB).

**Suffix tests:**

| Test | Base | R1 (16) | R1 (32) | **Round 2 v2** |
|---|---|---|---|---|
| Original identical-suffix (60) | 2 | 50 | 60 | **60** |
| Original controls (20) | 8 | 8 | 8 | 8 |
| Fresh identical-suffix (80) | 3 | 60 | 68 | **75** |
| Fresh controls (20) | 6 | 6 | 6 | 6 |

Fresh test by distance for v2: ≤20 bytes 40/40, 21–40 bytes 20/20,
>40 bytes 15/20. Controls are unchanged for every model — no damage to
the easy cases at any stage.

## 4. Can AGI Counts log Scott's meds? (format test)

Scott asked (in the screenshot): "if I ask AGI Counts to log my meds,
100 mg caffeine, could it do it?" Tested as a **format test only**
(`meds_format_test.py`, `meds_format_results.json`): prompts contained
synthetic example log lines in a fixed format
(`2026-11-27 | 08:03 | Wakix | 36 mg | taken`), a request line
("Request: log caffeine 100 mg at 09:41 on 2026-11-29"), and a partially
written entry; each model greedily continued the entry. 20 synthetic
requests (caffeine 100 mg among them). No real meds data was used.

| Model | Exact line | Right item | Right amount | Valid format |
|---|---|---|---|---|
| Base Counts | 0/20 | 0/20 | 0/20 | 0/20 |
| Round 2 v2 | 0/20 | 0/20 | 0/20 | 0/20 |

Both models ignored the in-context format entirely; greedy continuations
were dominated by the base model's training-corpus priors (typically
"1990 the station of the station of t…"). So the honest answer is **no**,
twice over: (1) Counts has no tool access — it is a text predictor in a
web page and cannot write to SG MCP or anywhere else; (2) even as pure
text imitation, it did not produce a single correctly formatted log line
in this test. Logging meds needs a system with actual tool calls; Counts
is not one, and Round 2 does not change that.

## 5. Deliverables (Round 2 additions)

- `fresh_suffix_test.py` + `fresh_suffix_test.json` +
  `FRESH_SUFFIX_FROZEN.md` — the pre-registered fresh test and its freeze
  record (timestamp + SHA-256).
- `run_fresh_suffix_test.py` + `fresh_suffix_results.json` — base /
  16-byte / 32-byte results on the fresh test.
- `counts_retrieval.py` — extended with the v2 predictor (Round 1 API
  unchanged).
- `tune_round2.py` + `dev_ablation.json` + `round2_params.json` — staged
  dev ablation and the final parameters.
- `final_score_round2.py` + `round2_results.json` — one-time final
  scoring on the frozen set and both suffix tests.
- `meds_format_test.py` + `meds_format_results.json` — the meds-log
  format test.
- `demo.py` — updated to the v2 parameters; greedy demo continuation is
  unchanged: base `"a strong and"`, v2 `"kiwi. The ma"`.
- `agi-counts-retrieval.html` — rebuilt with the v2 predictor in
  JavaScript; verified in Node (`verify_html.js`): the page loads the
  model and reproduces the Python v2 greedy demo continuation exactly.

## Round 2 verdict

The fresh test disciplined the Round 1 claim (32-byte sibling: 85%, not
100%), and the dev-only improvements then beat it honestly: v2 scores
**2.0064 BPB** on the frozen set (vs 2.0851 Round 1, 2.1625 base),
**60/60** on the original suffix test and **75/80** on the fresh one,
with controls untouched throughout. The gains came from word-level
retrieval, not from longer byte matches — and two plausible ideas
(position discounting, min_len=12) measurably hurt and were rejected,
while fact retrieval had no dev evidence at all and ships disabled.
And on Scott's meds question: no — Counts cannot log anything; it has
no tools, and it failed the format-imitation test 0/20 besides.

---

# Round 3 (2026-11-29): making Counts produce a meds log line

Scott's instruction: "you need majorily improve agi counts so it can do
that then" — i.e. when a prompt asks to log a med (e.g. "log caffeine
100 mg"), the model should produce the correctly formatted log line.
Round 2 had scored 0/20 on exactly this. This round adds the mechanism
that was missing, measures it on a fresh held-out set generated *after*
the approach was frozen, prices its cost to general prediction, and
builds the (mock) bridge that a real logging system would still need.

## Why Rounds 1–2 could not do it

The value to write (item, amount) sits in the **request line**, ~40
bytes before the entry being written, and the entry's already-written
fields (a new date and time) match **no** example record — so suffix
retrieval has nothing to match, word retrieval's previous "word" is
"|", and the base model's 8-byte window cannot see the request at all.
The failure is structural, not a matter of tuning λ.

## The winning mechanism: field-aligned copy ("slot copy")

A new component in the predictor (`copy_component_counts` in
`counts_retrieval.py`; the model is now **v3** = v2 + this component,
mixed exactly like the retrieval components, generation still
byte-by-byte through the model):

1. **Schema from the prompt.** Complete records in the context (lines
   containing " | ", modal field count) define the fields and each
   field's *shape*: amount-shaped (values start with a digit),
   alphabetic, or **constant** (identical in every record).
2. **Source line.** The non-record line that mentions all the
   already-written field values (the new date and time) is the request.
3. **Copy the unconsumed tokens.** For the field being written: an
   amount-shaped field copies the request's digit token + unit token;
   an alphabetic field copies the request's remaining content tokens
   (excluding tokens already consumed by earlier fields and a small
   generic English stopword/imperative list, fixed a priori), with the
   examples' capitalisation (first letter upper). A constant field
   (e.g. "taken") is copied from the records themselves.

Nothing about any specific item, amount or unit is built in: values
are copied from the prompt at run time. The component's only
priors are the field separator, field-shape classification, and the
stopword list.

## Candidates tested (dev ablation)

Dev split (`meds_synth.gen_dev_cases`, 24 requests): items, amounts,
times and phrasings disjoint from the original 20 and from the
held-out pool; dev phrasings std / please / add_of / comma. All
selection happened here; the configuration was then frozen
(`round3_params.json`, 2026-11-29T10:12:05Z: lam_copy=0.95 — both
0.85 and 0.95 scored 24/24 on dev, tie broken toward the larger value
for margin against base-model noise; meds merge weight 1).

| Variant | Exact | Item | Amount | Format |
|---|---|---|---|---|
| base Counts | 0/24 | 0 | 0 | 0 |
| v2 (Round 2) | 0/24 | 0 | 0 | 0 |
| (a) example-copy only (no request) | 0/24 | 0 | 0 | **24** |
| (c) request copy only (no constant-field copy) | 0/24 | **24** | **24** | 0 |
| (b) meds-mode counting model (w=1/4/16) | 0/24 | 0 | 0 | 13 |
| **(a)+(c) full v3** | **24/24** | **24** | **24** | **24** |
| parser+template (upper-bound reference, not a model) | 24/24 | 24 | 24 | 24 |

The ablation decomposes the task cleanly: structural alignment alone
gives the *format* but no content; request copying alone gives the
*content* but the status field fails; plain counting on in-domain text
(below) gives partial format and no content. Only the combination
passes.

**Mechanism (b), fairly tried:** a meds-mode counting model = the base
CNT1 tables plus counts trained on a synthetic corpus (650 documents,
246,080 bytes: 500 generated request→entry documents from a TRAIN pool
disjoint from all test splits, plus 150 template-generated general
prose documents), used with the plain base predict() arithmetic at
merge weights 1/4/16 (identical dev scores at all weights). It learned
the local format partially (13/24 dev, 17/20 original, 22/32
held-out format-valid) but produced **zero** correct items or amounts
anywhere: its generations are well-formed lines naming *training-pool*
items and amounts unrelated to the request (e.g. "Amlodipine |
2000 IU | taken"). An 8-byte counting window cannot, in principle,
copy a value stated ~40 bytes earlier; no amount of in-domain counting
changes that.

## Test scores with frozen parameters

**Original 20** (identical prompts and scoring to Round 2):

| Model | Exact | Item | Amount | Format |
|---|---|---|---|---|
| base / v2 | 0/20 | 0 | 0 | 0 |
| example-copy only | 0/20 | 2 | 3 | 20 |
| request copy only | 7/20 | 20 | 20 | 7 |
| meds-mode (b) | 0/20 | 0 | 0 | 17 |
| **v3 full** | **20/20** | **20** | **20** | **20** |
| parser+template reference | 20/20 | 20 | 20 | 20 |

(Example-copy's 2 item / 3 amount hits on this set are coincidences:
the original example block happens to contain some requested items —
it always emits the same example line. Request-copy-only's 7 exact
here vs 0 on dev/held-out is the base+v2 layers sometimes completing
"taken" when the requested item also appears in the examples.)

**NEW held-out set — the headline.** 32 requests generated and frozen
*after* the approach freeze (2026-11-29T10:12:43Z, SHA-256
`3de6960c…`, `HELDOUT_ROUND3_FROZEN.md`): unseen items (ashwagandha,
turmeric, glucosamine, spirulina, chlorella, milk thistle, valerian,
ginseng), unseen amounts including **units that appear in no training
or dev data (mcg, ml, g)**, unseen December dates/times, fresh example
blocks (requested items never among the examples), and four unseen
request phrasings (amount-first, taken-at, parenthesised amount, comma
before date) plus the standard one. Format validity here uses an
extended-units regex (mg|IU|mcg|ml|g), disclosed because the original
regex only knew mg|IU.

| Model | Exact | Item | Amount | Format |
|---|---|---|---|---|
| base / v2 | 0/32 | 0 | 0 | 0 |
| example-copy only | 0/32 | 0 | 0 | 32 |
| request copy only | 0/32 | 32 | 32 | 0 |
| meds-mode (b) | 0/32 | 0 | 0 | 22 |
| **v3 full** | **32/32** | **32** | **32** | **32** |
| parser+template reference | 32/32 | 32 | 32 | 32 |

v3 by phrasing: amount-first 7/7, taken-at 7/7, paren 6/6,
comma-date 6/6, standard 6/6. The model matches the deterministic
parser upper bound on both test sets — while remaining a generative
predictor: the parser is a separate labelled reference, not part of
the model, and the model still predicts every byte through its
distribution (the copy component proposes one byte; the base and
retrieval distributions remain in the mix).

## Cost to general prediction (frozen held-out set, same protocol)

| Model | Overall BPB | Authored | Public-domain |
|---|---|---|---|
| base Counts (plain) | 2.1625 | 2.2989 | 2.1134 |
| v2 (Round 2) | 2.0064 | 2.1791 | 1.9443 |
| **v3 (Round 3, main predictor)** | **2.0064** | **2.1791** | **1.9443** |
| meds-mode (b) (plain, separate mode) | 2.2614 | 2.4146 | 2.2062 |

v3's per-passage scores are identical to v2's to 4 decimal places on
all 15 passages. Verified directly: the only passage containing
" | " (05_maths_bayes) was re-scored with instrumentation — the copy
component fired **0 times** in 2,878 positions and the bit totals are
bit-identical. The copy layer costs general prediction nothing,
because it only engages inside record-shaped contexts. The meds-mode
model, by contrast, is a separate mode that *costs* +0.0989 BPB
against the plain base model and still cannot do the task — rejected
on both axes.

## The bridge (mock only)

Counts itself has no tool access and never will — it is a text
predictor in a web page. `mock_bridge.py` builds the missing piece as
a separate, clearly labelled component: it takes a line the model
produced, validates it against the log format (shape, real date,
valid time), and prints the SG MCP meds log call it *would* make.
Demo (synthetic caffeine example, end-to-end): the frozen v3 model
produces "Caffeine | 100 mg | taken"; the full line
"2026-11-29 | 09:41 | Caffeine | 100 mg | taken" validates; the mock
call is `meds_log{item: Caffeine, dose: 100, unit: mg, date:
2026-11-29, time: 09:41, status: taken}` — flagged `"mock": true`,
never executed. Negative control: the base model's continuation for
the same prompt ("1990 the station of the station of t…") is rejected
by the validator. No live SG MCP writes were made and no real meds
data was used anywhere in this round.

## Deliverables (Round 3 additions)

- `counts_retrieval.py` — extended with the copy component +
  `predict_v3` / `score_bytes_v3` (Rounds 1–2 APIs unchanged).
- `meds_synth.py` — disjoint train/dev pools, prompt builder, dev
  cases, and the meds-mode corpus generator.
- `meds_mode.py` — mechanism (b): corpus counting, table merging,
  merged prediction (with a weight-0 == base self-check).
- `tune_round3.py` + `round3_dev_results.json` + `round3_params.json`
  — dev ablation and the frozen configuration.
- `eval_round3.py` — original-20 scoring; `score_bpb_round3.py` —
  frozen-set BPB for v3 and meds-mode; both merged into
  `round3_results.json`.
- `gen_heldout_round3.py` + `heldout_round3.json` +
  `HELDOUT_ROUND3_FROZEN.md` + `eval_heldout_round3.py` — the
  post-freeze held-out set (hash-verified before scoring) and its
  one-time scoring.
- `mock_bridge.py` — the mock validator/executor and end-to-end demo.
- `agi-counts-retrieval.html` — rebuilt with the v3 predictor (v2
  retrieval + copy component) in JavaScript; verified in Node
  (`verify_html.js`): the Round 2 kiwi demo, the caffeine meds prompt,
  and an amount-first unseen-item prompt all reproduce the Python v3
  greedy continuations exactly.

## Round 3 verdict — what the system can and cannot do

**Can:** given a prompt containing example log records and a request
line, AGI Counts v3 now *produces* the correctly formatted log line
for the requested med — 20/20 on the original requests and 32/32 on a
fresh held-out set with unseen items, amounts, units, times, dates
and phrasings — by copying the values from the request, at zero
measured cost to general text prediction (2.0064 BPB, unchanged).

**Cannot:** log anything. Producing the line is not logging it:
Counts has no tools, no credentials and no write path to SG MCP.
The mock bridge shows the shape of the missing piece — a validator
plus an executor holding real access — but connecting that piece to
the live meds tracker is a separate step that this round deliberately
did not take (mock only, synthetic data only). Also bounded: the copy
component keys on this record format (" | "-separated fields, a
request line mentioning the already-written values, amounts written
as "<number> <unit>", item names without digits); a differently
shaped log format would need the same treatment again, and free-form
requests with no example records in the prompt give it nothing to
align on.

---

# Round 5 (2026-11-29): medication aliases — "suso is Sunosi"

Scott tried the demo page, typed "log suso 150 mg at 10:41", and v3
dutifully wrote "Suso | 150 mg | taken" — valid format, wrong name:
"suso" is his shorthand for Sunosi, and the entry should say Sunosi.
His feedback: "pretty cool however need learn suso is Sunosi". This
round teaches Counts alias→canonical mappings **without hardcoding
any pair into the predictor**: the mapping is learned from the prompt
context, the same way slot copy learns the record schema.

## The mechanism: alias learning inside the copy component

A new sub-layer of the copy component (`_learn_aliases` in
`counts_retrieval.py`; the model is now **v4** = v3 + this layer).
Whenever the copy component is about to write an alphabetic (item)
field, it first rebuilds an alias map from the context lines, from
two kinds of evidence:

- **(B) Explicit alias lists** — a line of the form
  "Aliases: suso = Sunosi, para = Paracetamol" contributes each
  comma/semicolon-separated pair.
- **(A) Paired examples** — a request line followed (within two
  lines) by a complete record whose two leading fields (date, time
  in this format) both appear in the request **and** whose amount
  field equals the amount extracted from the request contributes
  extracted-request-item → that record's item field, where the item
  field is identified structurally as the schema's unique
  non-constant alphabetic field. E.g. "Request: log suso 150 mg at
  08:33 on 2026-11-28" + "Entry: 2026-11-28 | 08:33 | Sunosi |
  150 mg | taken" teaches suso → Sunosi.

Keys are normalised (lower-cased, whitespace-collapsed) item phrases
extracted from requests; values are the canonical names exactly as
written in the evidence. The extracted item of the current request is
looked up; on a hit the field copies the canonical name instead of
the literal tokens. On a miss — or with no alias evidence anywhere in
the context — the map is empty and behaviour is v3's, byte for byte.

**One interaction is load-bearing, and the first dev run exposed
it.** Once the item field is written under its canonical name, the
*amount* field's source-line search fails: it looks for a line
mentioning all already-written values, but the request line names
the item by its alias ("wak"), not the written "Wakix" — so the
amount was filled in by the base/retrieval layers from a teaching
record instead ("Wakix | 120 mg | taken" for a 5 mg request). The
fix is part of the mechanism, not a patch on the symptom: the source
search now accepts, for each already-written value, any surface form
the learned map equates with it (the value itself plus every alias
that resolves to it). Dev went from failing exactly this way to
26/26 (below).

## Dev ablation (selection on dev only)

Dev split (`alias_synth.gen_dev_cases`, 26 cases): 6 invented dev
aliases (wak→Wakix, mel→Melatonin, mag→Magnesium, ibu→Ibuprofen,
thea→Theanine, vitd→Vitamin D) × three teaching forms, plus
3 canonical controls, 3 no-teaching controls and 2 untaught-alias
controls. The Round 3 copy parameters were **not** re-tuned; the
only selection was which evidence forms the alias layer reads.
Frozen in `round5_params.json` at 2026-11-29T10:26:41Z.

| Variant | Exact | Item | Amount | Format | Alias cases | Controls |
|---|---|---|---|---|---|---|
| v3 (no alias learning) | 8/26 | 8 | 26 | 26 | 0/18 | 8/8 |
| v4, pairs only | 20/26 | 20 | 26 | 26 | 12/18 | 8/8 |
| v4, list only | 20/26 | 20 | 26 | 26 | 12/18 | 8/8 |
| **v4, both (selected)** | **26/26** | **26** | **26** | **26** | **18/18** | **8/8** |

Each single-form variant resolves exactly the cases taught in a form
it can read (pairs-only misses the list-taught third and vice
versa); controls are undamaged in every variant.

## Held-out set (headline)

24 cases generated and frozen **after** the freeze above
(2026-11-29T10:27:07Z, SHA-256 `efb17de4…`,
`HELDOUT_ROUND5_FROZEN.md`): 8 aliases never used in dev — suso →
Sunosi (Scott's real shorthand, supplied by him, used only as
synthetic prompt text), para → Paracetamol, omep → Omeprazole, cet →
Cetirizine, nap → Naproxen, thyrox → Levothyroxine, cod oil → Cod
Liver Oil, amox → Amoxicillin — each taught in two of the three
evidence forms, with fresh amounts (including mcg/ml/g units) and
fresh December slots; plus 8 controls (3 canonical-name requests
with teaching present, 3 no-teaching requests, 2 requests using
shorthand taught nowhere in the prompt).

| Model | Exact | Item | Amount | Format | Alias | Canonical | No-teach | Untaught |
|---|---|---|---|---|---|---|---|---|
| v3 | 8/24 | 8 | 24 | 24 | 0/16 | 3/3 | 3/3 | 2/2 |
| **v4** | **24/24** | **24** | **24** | **24** | **16/16** | **3/3** | **3/3** | **2/2** |

v4 alias cases by teaching form: pairs 5/5, list 6/6, both 5/5.
Untaught shorthand ("rhodi", "maca") is copied literally — no
evidence, no resolution, exactly as v3 behaves.

## Regression (alias layer on, no alias evidence in these prompts)

| Test | v3 (Round 3) | v4 (Round 5) |
|---|---|---|
| Original 20 meds requests | 20/20 | **20/20** |
| Round 3 held-out 32 | 32/32 | **32/32** |
| Frozen general BPB (overall / authored / PD) | 2.0064 / 2.1791 / 1.9443 | **2.0064 / 2.1791 / 1.9443** |

The frozen-set BPB is not just equal to 4 decimal places: the
per-passage scores are identical to v3's on all 15 passages (the
alias layer only runs inside the copy component's record-shaped
contexts, and only changes a target when the context itself teaches
a mapping for the extracted item).

## Demo page

`agi-counts-retrieval.html` was rebuilt with the v4 predictor;
Node verification (`verify_html.js`) passes all five parity checks
against the Python model — the kiwi demo, both Round 3 meds checks,
the taught suso prompt ("Sunosi | 150 mg | taken") and the untaught
suso control ("Suso | 150 mg | taken").

Scott's demo page (`~/workspace/agi-counts-demo/`) was rebuilt via
its `build_demo.py`: the meds context now seeds the alias teaching
(an "Aliases: suso = Sunosi" line plus the worked suso→Sunosi
example — his shorthand and his choice; the entries themselves stay
synthetic examples). The page's validator was updated to match: when
an alias was resolved it accepts the canonical name as the expected
item, the verdict displays the mapping ("Alias resolved: "suso" →
"Sunosi""), the cache row is appended under Sunosi with a "requested
as suso" note, and the mock SG MCP call names Sunosi with the same
note. `verify_demo.js` passes in full: the default caffeine attempt
is still VALID, and a "log suso 150 mg at 10:41" attempt produces
"Sunosi | 150 mg | taken", appends the Sunosi row to the isolated
cache, and resets cleanly. The page still makes no network calls of
any kind (verified by source scan) and nothing was written to the
real SG MCP store.

## Deliverables (Round 5 additions)

- `counts_retrieval.py` — extended with `_learn_aliases`, the
  alias-aware source search, and `predict_v4` / `score_bytes_v4`
  (Rounds 1–3 APIs unchanged; v3 behaviour is v4 with
  `use_alias=False`).
- `alias_synth.py` — teaching-block builders + the dev case
  generator (dev aliases disjoint from the held-out pool).
- `round5_lib.py` — v4 predictor factories on the frozen Round 3
  copy configuration.
- `tune_round5.py` + `round5_dev_results.json` +
  `round5_params.json` — dev ablation and the frozen configuration.
- `gen_heldout_round5.py` + `heldout_round5.json` +
  `HELDOUT_ROUND5_FROZEN.md` + `eval_heldout_round5.py` — the
  post-freeze held-out set (hash-verified before scoring) and its
  one-time scoring.
- `eval_regression_round5.py` + `score_bpb_round5.py` —
  regression on both Round 3 sets and the frozen-set BPB re-score;
  all merged into `round5_results.json`.
- `build_html.py` / `agi-counts-retrieval.html` / `verify_html.js`
  — v4 in JavaScript with the suso parity checks.
- `~/workspace/agi-counts-demo/` — `build_demo.py`, `index.html`,
  `verify_demo.js` updated for v4 + alias-aware validation.

## Round 5 verdict

**Can:** given example records plus alias evidence in the prompt —
an explicit "Aliases:" list, request→entry worked examples, or
both — Counts v4 writes the entry under the canonical name:
16/16 on a fresh held-out set of unseen shorthand (including a
non-prefix alias, thyrox, and a two-word alias, cod oil), with
canonical pass-through, untaught-shorthand literalness, both Round 3
test sets and general text prediction all measurably untouched.

**Cannot / bounded:** the mapping is only ever as good as the
context's evidence — a wrong worked example would teach a wrong
mapping, and nothing checks the canonical name against the outside
world. Pair identification assumes the two leading fields (date,
time) identify an entry and requires the amounts to agree; if a
format had two non-constant alphabetic fields, pair learning
disables itself rather than guess (list learning still works). And
the Round 3 limit stands unchanged: Counts produces the line as
text — it still has no tool access and logs nothing by itself.
