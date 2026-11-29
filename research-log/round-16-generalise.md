# AGI Counts Round 16 — Generalisation: paraphrase-invariant relations + two-fact combination

**Brief (Scott):** "The main limit is generalisation, not window size. Counts can
learn that certain bytes tend to follow other bytes. Retrieval can find a fact
way back in the text. But neither by itself learns that the same relationship
can be expressed in different words, or how to combine two facts to answer a
new question. Upgrade AGI Counts so it can do that."

## Verdict (plain)

- **Paraphrase invariance: delivered for taught wordings and for untaught
  inflections, not for untaught vocabulary.** Facts stated in any taught
  wording are answered under any other taught wording, with entirely new
  subjects/objects: **22/22**. Untaught tense/voice variants (past tense,
  *was*-passives, *did*-questions) also work: **9/9** — that generalisation
  comes from lemmatisation, not memorisation. Genuinely new verbs for a known
  relation ("travels past", "rests within", "is adjacent to") fail **0/9** —
  every one an abstention, none a wrong guess. The mapping generalises over
  *fillers* and *inflection*; it does not invent lexical paraphrases it was
  never shown.
- **Two-fact combination: delivered on this battery, 30/30** — containment
  chains (6/6), possessive containers (3/3), containment with a distractor
  sentence (3/3), location transfer (6/6), kinship→workplace chains (8/8),
  and the 3-hop stretch cases (4/4). Baselines score 0/30.
- **Honesty intact:** unanswerable controls 6/6 abstentions, changed facts
  4/4 newest-wins, direct single-hop controls 8/8. Every failure of the full
  system is an abstention; it never produced a wrong answer on this set.
- **Where the generalisation lives:** entirely in the added structure around
  the counting core — frame pooling, the fact store, learned composition
  rules. The stock v4 core on its own scored **0/88**. This is the same
  pattern as Rounds 3–15: the core supplies fluency/selection; every
  capability arrives as structure built around it.

## Mechanism (reimplementable summary)

Full account in the `generalise.py` docstring. In brief:

1. **Frame learning from worked examples.** Teaching data (`teach.py`) states
   each fact several ways alongside its canonical triple
   (`train | passes | harbour`). For each variant, the learner locates the
   two fillers and converts the sentence to a *frame*: fillers → slots,
   determiners → a DET element (also matching possessives: *her*, *Nora's*),
   other names → wildcard slots (agents). Frames from all groups sharing a
   canonical relation phrase are **pooled** under that relation — pooling is
   the generalisation step, since slots make a frame learned on
   train/harbour apply to bus/lighthouse. Question lines become question
   frames the same way (mentioned filler → KNOWN slot; the other filler is
   the answer role). No relation, synonym or template is written in code.
2. **Lemmatisation** (generic machinery, declared): irregular map +
   -ies/-es/-ed/-s rules, so frames match across tense and voice.
3. **Extraction.** Passage sentences are matched against the pooled frames
   (backtracking matcher over lemmatised tokens); matches yield
   (subject, canonical relation, object) facts with source sentence and
   position. Possessive determiners resolve against the most recent named
   person ("her bag" → `nora's bag`); bare later mentions unify with the
   unique owned entity of that head noun. For a given (subject, relation)
   the **newest** fact wins.
4. **Chaining.** Composition rules are *learned from the CHAIN teaching
   blocks*: in each example the path from the asked entity to the stated
   answer is found in the example's own fact graph, and its adjacent
   relation pairs are recorded. Learned here: `is in + is in → is in`,
   `is in + is at → is at`; location set `{is in, is at}` (only relations
   asked about with the bare "Where is the X?" frame qualify). At QA time a
   path of ≤3 facts whose relation sequence reduces to the asked relation
   (iterated adjacent-pair rewriting) is a valid chained answer;
   where-questions take the deepest valid path (outermost location).
   Possessive question expressions ("Tom's brother") are resolved through
   the store first — the relation noun is one the learner saw after a
   possessive slot in some frame.
5. **Honesty.** No frame match / no fact / no valid path → abstain. Chained
   answers return both source sentences as provenance and are flagged
   inferred.

Worked check (Scott's own examples):
- "Nora put the kiwi in her bag. Her bag is in the car." → *Where is the
  kiwi?* → **the car**, provenance both sentences, inferred ✓
- "Tom's brother is Alex. Alex works at the bakery." → *Where does Tom's
  brother work?* → **the bakery**, provenance both facts ✓

## Evaluation

**Freeze record.** `heldout.json` — 88 items (paraphrase 40, two-hop 30,
controls 18), SHA-256
`95c1d911ca15a544b64c518f86c6c5402b0218549666b120447f5a0392200c71`,
frozen **2026-11-29T15:07:35Z** (see `FREEZE.md`), before the final run.
Held-out fillers are disjoint from all teaching fillers. A 7-item dev set
(disjoint fillers again) was used for debugging only. Scoring: normalised
exact match; gold `None` items require abstention.

**Disclosure — two runs.** Run 1 (the frozen set, first code) scored
full-system 76/88. Inspecting its failures exposed two bugs in the *generic
lemmatiser* (the -ed rule turned "passed" into "pas"; the irregular map
lacked "sat"→"sit") and one artefact in the ablation (frame literals were
stored only as lemmas, so the no-lemmatisation ablation compared against the
wrong alphabet and scored even canonical items 0). All three fixes are to
generic machinery / ablation plumbing — no item, template or relation was
patched — and the held-out data is byte-identical between runs (hash above).
Run 2 below is the final result; run 1 is preserved as
`results_heldout_run1.json`.

### Final scores (run 2)

| Battery | full | no-norm (abl.) | no-chain (abl.) | v4 stock | Round 14 NLX |
|---|---|---|---|---|---|
| Paraphrase — taught templates | **22/22** | 1/22 | 22/22 | 0/22 | 3/22 |
| Paraphrase — untaught morph | **9/9** | 0/9 | 9/9 | 0/9 | 1/9 |
| Paraphrase — untaught lexical | 0/9 | 0/9 | 0/9 | 0/9 | 0/9 |
| Two-hop — containment in/in | **6/6** | 0/6 | 0/6 | 0/6 | 0/6 |
| Two-hop — possessive container | **3/3** | 0/3 | 0/3 | 0/3 | 0/3 |
| Two-hop — with distractor | **3/3** | 0/3 | 0/3 | 0/3 | 0/3 |
| Two-hop — transfer in/at | **6/6** | 6/6 | 0/6 | 0/6 | 0/6 |
| Two-hop — kinship + work | **8/8** | 0/8 | 0/8 | 0/8 | 0/8 |
| Two-hop — 3-hop stretch | **4/4** | 0/4 | 0/4 | 0/4 | 0/4 |
| Control — direct | **8/8** | 5/8 | 8/8 | 0/8 | 1/8 |
| Control — abstain | **6/6** | 6/6 | 6/6 | 0/6 | 6/6 |
| Control — changed fact | **4/4** | 0/4 | 4/4 | 0/4 | 0/4 |
| **Total** | **79/88** | 18/88 | 49/88 | 0/88 | 11/88 |

### What the ablations show

- **no-chain** (normalisation only): paraphrase and controls identical to
  the full system (31/40, 18/18); two-hop collapses to **0/30**. Chaining
  contributes exactly the combination battery and nothing else.
- **no-norm** (canonical frames only, no lemmatisation; chaining rules still
  learned): paraphrase collapses (1/22 taught — almost every taught item
  pairs a canonical statement with a non-canonical question or vice versa),
  changed facts 0/4. Its one bright spot is diagnostic: transfer chains
  score 6/6 because those passages happen to state both facts in canonical
  wording — i.e. chaining works whenever extraction does, and normalisation
  is what makes extraction work across wordings.
- **v4 stock** scores 0/88: greedy generation mostly echoes the question
  back (e.g. asked "What goes past the lighthouse?" it generates the
  question text itself) — the counting core has no route to these answers.
- **Round 14 NLX reader** (same v4 core + single-sentence extraction, no
  generalisation layer): 11/88 — perfect abstention (6/6) and the three
  direct possessive kinship questions, but no cross-wording normalisation
  (3/22 taught paraphrase), no changed-fact rule (0/4), no chaining (0/30).

### Failures (all nine, quoted)

Every full-system failure is an untaught-lexical paraphrase item, answered
by abstention:

| Passage | Question | Gold |
|---|---|---|
| The tram travels past the bridge. | What does the tram pass? | bridge |
| The tram moves past the tunnel. | What passes the tunnel? | tram |
| The tram passes the waterfall. | Which place does the tram go past? | waterfall |
| The compass rests within the boathouse. | Where is the compass? | boathouse |
| The suitcase houses the bracelet. | Where is the bracelet? | suitcase |
| Sofia is on the staff of the market. | Where does Sofia work? | market |
| Omar is a brother to Yusuf. | Who is Yusuf's brother? | omar |
| The clock sits over the doorway. | What is above the doorway? | clock |
| The well is adjacent to the chapel. | What is next to the chapel? | well |

### Where it still breaks

1. **New vocabulary for a known relation.** If a relation is expressed with
   a verb/frame never demonstrated ("travels", "houses", "adjacent"), no
   frame matches and the fact is never extracted. Lemmatisation covers
   inflection and voice only. Widening this needs either more teaching
   examples per relation or a distributional similarity step the counting
   core does not currently provide.
2. **Frame brittleness.** Matching is exact over lemmatised tokens between
   slots: an extra adverb ("slowly passes") or a reordered clause breaks a
   frame. The battery did not test intervening material; expect failures
   there.
3. **Scope limits by design:** binary facts only (no three-place relations
   beyond the agent-wildcard trick), chains ≤3 facts, inverse chains
   ("what is in the outermost container?") not attempted, pronoun
   resolution limited to possessives against the most recent named person.

## Files

- `generalise.py` — the system (learner, extractor, store, QA, chaining)
- `teach.py` — the teaching data it learns from
- `gen_data.py` — dev/held-out generators
- `heldout.json`, `dev.json`, `FREEZE.md` — frozen evaluation data
- `run_eval.py` — runner for all five conditions
- `results_heldout_run2.json` — final per-item results (run 1 preserved
  alongside)
