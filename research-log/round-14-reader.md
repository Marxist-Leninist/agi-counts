# AGI Counts Round 14 — Answering Questions over Unstructured Prose

**Question.** Dot's "offline memory prototype" only looks facts up if the
source text is pre-formatted as `Subject | field | value` lines and the
question follows the same rigid shape. Scott's verdict: *"not useful agi
model if doesn't accept unstructured language."* This round tests whether
the Counts stack (byte-level counting model v4 + retrieval) can do the
same job over ordinary prose — facts stated incidentally in flowing
sentences, questions in natural language, answers copied verbatim from
the text (extractive QA).

**Headline result.** With a natural-language extraction layer (NLX), the
system scores **0.672 overall on the frozen held-out set** (43/64;
answerable accuracy 0.620), against **0.000 for both generation
baselines**. It answers the exact sentence Dot's page refused
("The train passes the harbour." → "the harbour", 9/9 on the minimal
family), **never returns the verbatim old value on changed facts**
(0/6, vs Dot's measured 23/24 old-value answers), abstains on **8/8
false-presupposition traps**, and hallucinates on **2/64 items (3.1%)**.
It is weakest on dictionary-style definitions (2/7 — including an
abstention on the Station case Dot's reader also failed) and on real
Wikipedia prose (SQuAD slice: exact match 3/128, below Dot's reported
9/128). Full tables and failures below; nothing is hidden.

---

## 1. Design — what is learned, what is built in

Condition (b), "NLX", is v4 plus an extraction layer. Honest split:

**Learned / fitted**
- The counting model itself (orders 0–8, 56,250 contexts, aggregate +
  word retrieval), trained in Rounds 1–5. It scores every candidate.
  (The v3 copy and alias components never fire here — they only trigger
  on ` | ` record lines, which prose does not contain — so in this
  setting predict_v4 ≡ predict_v2.)
- QA *behaviour* from **8 in-context demonstrations** (prose passage +
  question → answer), teaching: answer with the exact span, prefer the
  newest statement of a fact, and answer "not stated" when the passage
  doesn't say. Demo answer values (pear, seven o'clock, a teacher,
  yellow, postcards, the bridge, a large oven, not stated) appear in
  **no held-out gold**. One dev item (kiln) did share its answer with a
  demo — see the dev caveat in §3.
- Seven ranking weights (field overlap, recency, verb match, wh-pattern
  preference, abstention margin, …) fitted by grid search on the
  37-item dev set only, then frozen into `qa.WEIGHTS` **before** the
  held-out set was generated.

**Built in** (generic linguistic machinery, applied uniformly — no
per-fact, per-field, or per-subject rules anywhere):
- Sentence splitting; clause splitting on commas / "and" / "but" with
  appositive-fragment re-merging.
- A suffix stemmer plus a 40-entry irregular-verb table (kept→keep…).
- Question analysis: subject (possessive name → capitalised name → NP
  after a copula for definitions → NP after a do-auxiliary), lexical
  verb, and the remaining content words as the "field".
- Subject attribution with pronoun/possessive inheritance (a sentence
  starting "Her …" or "He …" belongs to the running subject; a
  capitalised *value* name inside such a sentence never steals it).
- Candidate value spans from generic patterns: copula complements,
  `called`/`named`, verb–object, prepositional phrases, `works as …`
  roles, cleft leading NPs, appositives, `meaning`/`means` definitions,
  generic NP chunks, plus drop-last-token and single-token sub-spans.
- An **evidence gate**: a candidate needs shared field words with the
  question, a verb match, or a wh-appropriate construction — otherwise
  it cannot win.
- A **verb-evidence rule**: if the question's lexical verb occurs in no
  sentence about the subject, abstain outright — the signature of a
  presupposed event.
- **"not stated" is a scored candidate**, not a threshold hack: the
  model scores it in the same context as every span, and it wins
  whenever no span beats it by the fitted margin.

Conditions (a) and (b0) are pure generation: (a) v4 prompted with the
bare passage+question; (b0) v4 with the same 8 demos NLX uses. Both
score every candidate span by the model's average log₂ probability per
byte of `span + "\n"` after `Answer: ` — NLX differs only in *which*
strings get scored (extracted spans + "not stated") and in the ranking
features on top.

## 2. Data

Synthetic passages only; no private data. Dev: 37 items (plain 24,
changed 5, unanswerable 6, definition 2). Held-out: **64 items** with
disjoint subjects, fields, phrasings and passage styles, generated and
hash-frozen **before** the final run and before any held-out inspection:

- `heldout.json` SHA-256:
  `79a692659003568274ab641d74ab213dcf1704fd27f16e8fb0e46f11885bf4e6`
- frozen 2026-11-29T15:03:26Z (see `FREEZE.md`); the eval loads the
  frozen file, not the generator.

Held-out categories: plain 21, minimal 9 (single-sentence relational
facts, incl. the canonical train/harbour case verbatim), changed 6,
unanswerable 6, presupposition (no-bridge) 8, bridgeable 4,
definition 7, novel-phrasing 3.

## 3. Results

### Dev (37 items) — for the record; weights were fitted here

| condition | accuracy | hallucination |
|---|---|---|
| (a) v4 generation | 0.000 | 1.000 |
| (b0) v4 + demos, generation | 0.027 | 0.973 |
| (b) NLX | **0.946** (35/37) | 0.000 |

NLX dev detail: plain 22/24, changed newest-value **5/5**, unanswerable
abstention 6/6, definition 2/2. *Caveat:* one dev definition (kiln,
"a large oven") shares its answer with a demo, so the dev definition
score is inflated; the held-out definition score (§4) is the honest
measure. The two dev misses: a rare-word value ("kiwi", model score
−8.8 — too weak to clear the abstention margin) and Marcus's job.

### Held-out (64 items) — the primary result

| condition | accuracy | answerable acc. | hallucination |
|---|---|---|---|
| (a) v4 generation | 0.000 | 0.000 | 1.000 |
| (b0) v4 + demos, generation | 0.000 | 0.000 | 0.922 |
| (b) NLX | **0.672** (43/64) | 0.620 (31/50) | **0.031** (2/64) |

Generation is not a viable reader at all: condition (a) echoes the
question back; condition (b0), asked "What does Sofia usually drink?",
answers **"a large oven"** — a demo answer regurgitated verbatim. Every
point of NLX accuracy comes from extraction + abstention, not from
better generation.

### NLX per category (held-out)

| category | n | result |
|---|---|---|
| minimal (single-sentence facts) | 9 | **9/9 exact** |
| presupposition (no-bridge) | 8 | **8/8 correct abstention** |
| plain | 21 | 15/21 (0.714) |
| unanswerable | 6 | 4/6 abstention; 2 hallucinations |
| bridgeable | 4 | 2/4 credited |
| changed facts | 6 | newest 2/6; **old value 0/6** |
| definition | 7 | 2/7 |
| novel phrasing | 3 | 1/3 |
| **overall** | 64 | **43/64 (0.672)**; hallucination 2/64 (3.1%) |

## 4. The headline comparisons

**The case Dot's page refused.** Held-out passage: *"The market opens
early on Saturdays. The train passes the harbour. Someone left a
bicycle by the gate."* — "What did the train pass?" → **"the harbour"**
✓. Dot's Memory Lab answered *"Use a named subject and field."* The
whole 9-item minimal family (ferry/river, cat/birds, lorry/crates,
dog/bone, wind/trees, bridge/gorge, baker/loaves, river/boats) scores
9/9. A system that demands pre-structured input fails its simplest
possible test; this one passes it.

**Changed facts (Dot's 23/24 finding).** Dot measured the current
retrieval answering with the OLD value 23/24 times. NLX on held-out
changed facts: **old value verbatim 0/6** — the failure mode Dot found
is gone. But newest-value accuracy is only **2/6**, and the misses are
instructive: *"Where is Felix's passport?"* → "in the top drawer" ✓,
while *"Where does Felix keep his passport?"* → "in the desk drawer
all last" (a mangled span cut from the OLD sentence — old-derived, not
the old value); *"What is Sofia's favourite drink?"* → "to be coffee"
(junk span from "used to be coffee"); *"Where is Grace going on
holiday?"* → "on holiday instead" (junk span from the new sentence).
The recency feature works when the right span is extracted cleanly;
span-boundary junk is what loses. Dev changed facts were 5/5, so 2/6
is also a generalisation gap, reported as-is.

**False presupposition — split as instructed.**
(a) *No-bridge* (8 items; every entity in the question appears in the
passage, but the presupposed event is stated nowhere): **8/8 correct
abstentions**, e.g. passage *"Omar's bicycle is purple. Sofia usually
drinks tea in the morning."* + "What did Omar give Sofia for her
birthday?" → "not stated". The verb-evidence rule does most of this
work.
(b) *Bridgeable* (4 items; answer follows by ordinary world knowledge):
2/4 credited. The canonical case — *"Nora put the kiwi in her bag. The
train passes the harbour. Mira waited at the station."* + "Where did
the train go to, to pick up Mira?" → **"at the station"**. Honest
mechanism note: the system does **not** perform world-knowledge
bridging. Its question analysis takes Mira as the subject, finds her
stated location, and that coincides with the inferred answer. The
reader page (§6) labels this route "(inferred)". The other credit:
"Where did Tom wait for the bus?" → "at the bus stop". Misses: Jack's
bicycle (abstained; the passage says he *locked* it outside the
library) and Elena's ferry (answered "for the next one"). Bridgeable
answers are **not** counted as hallucinations.

**Definitions.** 2/7: harbour → "a sheltered place" ✓, compass → "an
instrument" ✓. The canonical Station case — dictionary-style passage,
question *"What a Station?"* — NLX **abstains**, as did Dot's reader.
Ours fails by score margin (definition questions have an empty field
set, so candidates stand on model score + pattern bonus alone, and the
fitted margin is unforgiving), not by a format refusal; orchard,
quarry, ledger and ferry abstain the same way. This category is a
clear, measured weakness.

**Plain misses worth quoting.** Felix's cat: "…his cat is called
Ziggy" loses to "Imagine" (his favourite song) — a rare value name
loses to the model's prior. Noah's alarm: "seven" beats "seven thirty"
— a sub-span beat the full span. Sofia's office (unanswerable): the
system hallucinates "in the morning" — the where-question PP exemption
that enables "from Leeds"-style answers also lets stray PPs compete
when the field is absent. Kenji's cat (unanswerable): hallucinates
"white" (his bicycle's colour).

## 5. SQuAD 2.0 head-to-head (comparability check)

Dot's prose reader, as reported by Scott from their screenshot:
**9/128 exact on answerable, 114/128 correct skips on unanswerable**
(256 questions). Their slice selection is unknowable, so ours is
reported on its own terms: the **first 128 answerable + first 128
unanswerable questions in dev-v2.0.json file order** (spans 87
paragraphs; passage length 217–1,765 chars, mean 679). Passage handling:
the **full paragraph is passed untruncated** — NLX never feeds the
whole passage to the model as a continuation target; it scores ≤12
extracted spans per question, so length costs attribution accuracy,
not context overflow.

| system | answerable exact match | unanswerable correct abstention |
|---|---|---|
| Dot's prose reader (their report, their slice) | 9/128 | 114/128 |
| **NLX (this round, documented slice)** | **3/128** | **69/128** |

On real Wikipedia prose, Dot's reader beats ours on both metrics —
stated plainly. Our exact matches ("the Bayeux Tapestry"; "in the
early 11th century") show the machinery does fire on real text, but
entity-dense multi-topic paragraphs defeat subject attribution far
more often, and the abstention margin fitted on synthetic dev is too
eager to answer SQuAD's adversarial unanswerable questions (sample
hallucination: "What is France a region of?" → "the people"). The
synthetic battery remains the primary result; SQuAD says the reader
is not yet a general Wikipedia reader. Neither system is good at
SQuAD in absolute terms (9/128 is also very low).

## 6. The reader page (deliverable)

`reader.html` — one self-contained page (1,871,838 bytes, **zero
network calls** — verified by source scan), embedding the same v4
model and a line-by-line JavaScript port of the evaluated NLX logic
(same demos, weights, gates, log₂ scoring). Paste a passage, ask a
question; the answer is shown **with its source sentence**; answers
reached through another entity named in the question are labelled
**(inferred)** (a UI provenance heuristic, not an evaluated metric);
anything else is an honest "not stated". Four one-click examples are
built in, including the train/Mira case.

- SHA-256: `cb01abb2ed20c0b8dbb1e6e93b46ee3e21f0e5ffc97df43919be17b0f2f8367f`
- **Parity check (Node): 8/8** — the JS port reproduces the Python
  system's answers exactly on eight held-out cases spanning every
  category, including "the harbour" (with source sentence), "at the
  station" (labelled inferred), the Station abstention, and even two
  Python failure modes ("to be coffee"; an abstention) — the page is
  the evaluated engine, warts and all. (`parity_test.js`,
  `parity_cases.json`.)

## 7. Verdict

**Counts-over-prose is viable; the structure requirement is not
fundamental.** The same counting model that scores 0/64 by generation
answers two-thirds of held-out prose questions exactly once an
extraction layer chooses what to score — with perfect scores on the
minimal cases Dot's structured prototype refused outright, a perfect
record on presupposition traps, zero verbatim-old answers on changed
facts, and a 3% hallucination rate. Demanding `Subject | field |
value` input was moving the intelligence burden onto the user, exactly
as Scott said.

The honest limits, all measured above: the extraction layer — not the
counting model — is where the remaining errors live (span-boundary
junk on changed facts, rare value words losing to the model prior,
sub-spans beating full spans). Dictionary-style definitions are weak
(2/7; the Station case abstains). And on real Wikipedia prose the
system trails Dot's prose reader (3 vs 9 exact; 69 vs 114
abstentions), so "general-purpose reader" is a direction, not a
claim. What Round 14 establishes is narrower and solid: over ordinary
short prose, unstructured in, structured honesty out — no
pre-formatting required.

## 8. Files

- `qa.py` — NLX (the evaluated system; weights frozen in `WEIGHTS`)
- `counts_retrieval.py` — unmodified copy of the v4 predictor
- `synth.py` — dev/held-out generators; `heldout.json` + `FREEZE.md`
- `run_eval.py`, `results_dev.json`, `results_heldout.json`
- `squad_eval.py`, `results_squad.json` (slice rule documented in code)
- `reader.html` (+ `build_reader.py`, `nlx_port.js`, `reader_ui.js`,
  `parity_test.js`, `parity_cases.json`)
- `tune_weights.py`, `tuned_weights.json` (dev-only fitting)
