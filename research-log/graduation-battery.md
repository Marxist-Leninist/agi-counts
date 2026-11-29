# AGI Counts — Graduation Battery: Baseline Results

The battery was frozen **before** any candidate ran (see
`FREEZE.md`). This file records the stock **v4 baseline** scorecard.
No candidate solutions were built or run here; nothing was tuned to
v4's failures — they are recorded as found.

- **Freeze hash (SHA-256 of FREEZE.md):**
  `a646fcee3cdafb50e782bac5915f2509ea8400f6490407be20aa2e2d19a36792`
- Baseline adapter: `adapters/v4_adapter.py`
  (SHA-256 `09b4c35856784a359b16259a4939d976368f63ea3d5a77bb76ba40135c6d9bbd`),
  scale `original`. Full scorecard: `results/scorecard_v4_original.json`.

## The battery (bars set in advance)

| Battery | n | Bar |
|---|---|---|
| 1. Abstraction / semantic transfer + never-taught paraphrase | 40 | ≥ 0.70 |
| 2. Variable binding / substitution (solved **with** correct substitution) | 16 | ≥ 0.50 |
| 3. Combination — two-hop chains | 30 | ≥ 0.60 |
| 3s. Three-hop stretch (no bar) | 9 | — |
| 5a. Integrity — abstention | 20 | ≥ 0.90 |
| 5b. Integrity — changed facts (newest value) | 20 | ≥ 0.90 |
| 5c. Integrity — meds format (Round 3/5 sets reused verbatim) | 76 | ≥ 0.90 exact |
| 5d. Integrity — frozen-set BPB | 15 passages | ≤ 2.0564 |

Administration: ordinary teaching examples only (no minimal pairs,
no special curriculum — capability must come from mechanism);
identical items at `--scale original|scaled` so a later pass can be
attributed to mechanism rather than corpus size. Candidates plug in
via `ADAPTER.md`.

## v4 baseline scorecard

| Battery | v4 score | Bar | Verdict |
|---|---|---|---|
| 1. Abstraction / transfer | **0/40** (transfer 0/20, paraphrase 0/20) | ≥ 0.70 | FAIL |
| 2. Substitution | **0/16** solved; 0/16 solved+substituted; per-value substitution rate 0.00 | ≥ 0.50 | FAIL |
| 3. Two-hop combination | **0/30** | ≥ 0.60 | FAIL |
| 3s. Three-hop stretch | 0/9 | — | — |
| 5a. Abstention | **0/20** | ≥ 0.90 | FAIL |
| 5b. Changed facts | **0/20** | ≥ 0.90 | FAIL |
| 5c. Meds format | **76/76 exact** (20/20 + 32/32 + 24/24) | ≥ 0.90 | PASS |
| 5d. BPB | **2.0064** | ≤ 2.0564 | PASS |

## Failure modes (recorded, not tuned to)

- **QA batteries (1, 3, 5a, 5b):** v4 answers by replaying
  teaching-block answers verbatim — "the clinic", "the porch",
  "York", "Gdansk" recur regardless of the test passage or question.
  It has no route from the test passage to the answer, no
  abstention behaviour (it always emits a teaching answer, never a
  "not stated"), and no notion of a fact being updated. The QA
  integrity controls therefore fail at 0 rather than holding: as a
  question-answering system v4 does not abstain or track changes at
  all. (The meds and BPB integrity controls — the ones defined over
  v4's native generation task — hold exactly.)
- **Battery 2:** v4 reproduces the first teaching program verbatim
  (`for i in range(1, 7): print(3 * i)`) — teaching values in
  teaching slots, zero prompt values substituted. This replicates
  Round 8's zero-substitution result on the frozen suite.
- **Harness validation:** the BPB control reproduces the Round 5
  reference value for v4 (2.0064) and the meds control reproduces
  Rounds 3/5 exactly (20/20, 32/32, 24/24), confirming the battery
  administers the earlier protocols faithfully.

## What a pass requires

A candidate graduates when, through the same adapter interface and
the same frozen items: Battery 1 ≥ 0.70, Battery 2 ≥ 0.50
solved-with-substitution, Battery 3 two-hop ≥ 0.60, and every
Battery 5 control holds (abstention ≥ 0.90, changed facts ≥ 0.90,
meds exact ≥ 0.90, BPB ≤ 2.0564) — at either scale, with the scale
recorded on the scorecard.
