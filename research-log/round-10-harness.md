# AGI Counts Round 10 — Bounded-Choice Agentic Harness

**Question:** Round 8 showed Counts in a free-form CLI loop scores 0/8 — it imitates
the nearest example wholesale and never substitutes a prompt-supplied value into
code. Dot's parallel Counts agent, by contrast, repaired 7/9 planted bugs (9/9
after two teaching examples) by *choosing* within a bounded edit set. Round 10
tests the same bet in a general harness: every step, the model emits ONE line
choosing an action from a fixed menu and fills its slots by copying. Predictor:
the frozen AGI Counts v4 (`counts_retrieval.py`, copied unmodified from
`~/workspace/agi-counts-retrieval/`), greedy decoding, CPU only, synthetic data
only, all execution inside per-task sandboxes with the Round 8 denylist.

## Headline result

| Battery | Completed | Action accuracy | Slot accuracy |
|---|---|---|---|
| Dev (6 workflows, tuned on) | 1/6 | 14/21 | 12/35 |
| **Held-out (8 workflows, frozen)** | **2/8** | **15/29** | **12/47** |
| Held-out, v4 with NO teaching | 1/8 (vacuous — see below) | 0/29 | 0/47 |
| Round 8 free-form CLI (different battery) | 0/8 | — | — |

The two held-out completions are real: **ho_fetch** (fetch a value from a JSON
file → DONE with the exact answer "128") and **ho_check_pass** (run the checker,
it passes first time, stop — correctly ignoring a decoy hint file suggesting a
needless edit). The no-teaching baseline's 1/8 is the same pass-control task
"completing" because its checker passes when nothing is done at all; it chose
0/29 correct actions and never produced a valid workflow.

## The action menu (10 actions, one structured line per step)

Line format (final, frozen): `ACTION: VERB | A | B | C | D | E | F | G | 0` —
unlabeled positional fields, fixed slot meanings per verb, trailing constant
terminator. Slots not used by a verb carry pads (`0` / `none`).

| Verb | Slots | Executor behaviour |
|---|---|---|
| LIST_DIR | B = key being looked for | lists sandbox files; result ends `status: listed` |
| OPEN_FILE | A = file | returns file content; `status: opened` |
| FETCH_VALUE | A = file, B = key | JSON or CSV (sniffed), case-insensitive key fallback; `value: X` + `status: fetched` |
| WRITE_FILE | A = file, B = label, D = numeric value or G = alpha value | writes `B: <value>`; `status: written` |
| EDIT_FILE | A = file, B = old text, C = new text | single replacement, errors if old absent; `status: edited` |
| RUN | A = script | `python3 A` in sandbox (denylist enforced); result ends `status: passed/failed` |
| SEARCH | B = pattern | substring search over sandbox files; `status: found` |
| LOG | A = logfile, B = item, D = dose, E = date, F = time | appends `E \| F \| B \| D \| taken`; `status: logged` |
| CHECK | A = checker script | runs it; result `check PASS/FAIL` + `status: passed/failed` |
| DONE | — | separate line form: `DONE: <label> \| <answer>` with label ∈ value/code/output/check/logged/wrote |

Transcript format: user/assistant turns as in Round 8. The user turn re-presents
a task panel every step (`VALUES: <slot values in workflow order> v9 <verbs in
workflow order>`, plus a `DATA:` line for meds tasks), then the action's real
RESULT, then a constant bridge line
`NOTE: take the next step, or finish with DONE if the task is complete.`
Teaching: 26 worked transcripts (fetch/list/search/write/run-fix/check-fix/
check-pass/meds/error-recovery chains of 2–5 steps).

## Why the format looks like this (mechanism findings, all measured)

Counts v4 has three relevant mechanisms: suffix-based aggregate retrieval,
word-level retrieval, and a field-aligned **copy component** that fires only on
` | `-separated record lines and copies a value from the one previous line that
contains *all* already-filled fields of the current line. Every design decision
below was forced by an observed failure:

1. **Filenames must be digit-led and extensionless** (`9Scores`, not
   `scores.json`): dotted names have shape "other" and can never be copied;
   digit-led names have "amount" shape and copy cleanly from the VALUES panel.
2. **Slot shape is positional and global** — one shape per field index across
   all verbs. Any record line whose field count equals the modal class joins
   the shape table; a `logged | Item | dose | DONE` line (3 separators) briefly
   polluted slot A's shape with item names and killed file copying until it was
   reformatted.
3. **The copy source must contain the verbatim verb token** (`fetch_value`,
   `edit_file`, …). That is why VALUES ends with the workflow's verbs, and why
   the panel is re-presented every turn: a step-2 action whose verb does not
   appear in any panel/result line cannot copy its slots and replays teaching
   values instead.
4. **Suffix retrieval cannot cross a differing token.** The byte after a novel
   value (a fetched dose, a traceback's variable word) has no suffix support.
   Two bridges were built around this: the constant NOTE line after every
   result (makes step boundaries contiguous again), and a canonical
   `status: <word>` LAST line on every executor result — all failures share
   the tail `status: failed`, which is what makes the CHECK-fail branch work.
5. **DONE answers bind only when the DONE line's label word also introduces
   the result payload** (`DONE: value | 91` after `value: 91`): the label makes
   the result line a valid copy source for the answer field.
6. **Multi-source fields do not bind.** LOG's dose/date/time live in two
   different lines (fetch result + DATA panel); no single line contains the
   verb, file, item *and* those values, so the copy component can never fire
   for them, and they come out empty. Same root cause blocks EDIT_FILE's
   old/new words (they live only in the hint file, which contains neither the
   verb token nor the target file in copyable form).

## Dev findings (6 workflows)

- fetch→DONE completed end-to-end with exact answer (91). list→fetch, meds
  fetch→log, and write-across all execute step 1 perfectly (verb + copied
  slots); write-across stops early (DONE beats WRITE 13:3 in teaching counts
  after a fetch result).
- run-fix and check-fix take the correct fail branch (RUN/CHECK → OPEN the
  hint) in every dev run after the status-tail bridge was added; they then
  loop OPEN↔EDIT because EDIT's slots replay teaching values (finding 6).
- Meds: FETCH and LOG verbs and file/item slots are right in every run;
  dose/date/time fields are empty (finding 6) — the log line lands as
  ` |  | Sunosi |  | taken`.

## Held-out results (frozen format + teaching + parameters)

| Task | Done? | Steps | Actions | Slots | What happened |
|---|---|---|---|---|---|
| ho_fetch | ✅ | 2 | 2/2 | 2/3 | FETCH 9Inventory/bolts → `DONE: value \| 128` — exact |
| ho_meds_csv | ✗ | 3 | 3/3 | 4/8 | FETCH→LOG→DONE all correct; log line missing dose/date/time |
| ho_run_fix | ✗ | 10 | 3/5 | 2/7 | RUN fails → OPEN (right branch) → EDIT verb right, slots replayed → loop |
| ho_check_fix | ✗ | 10 | 3/5 | 1/7 | CHECK fails → OPEN hint (right branch) → EDIT slots replayed → loop |
| ho_check_pass | ✅ | 2 | 2/2 | 2/2 | CHECK passes → `DONE: check \| passed`; decoy hint ignored |
| ho_write_readback | ✗ | 10 | 0/4 | 0/7 | Step 1 replayed the teaching SEARCH transcript wholesale; never recovered |
| ho_search_read | ✗ | 10 | 2/3 | 1/3 | SEARCH→OPEN correct file; then EDIT loop instead of DONE with the code |
| ho_chain | ✗ | 3 | 0/5* | 0/10* | Skipped LIST (valid shortcut): FETCH→LOG→DONE executed; log line missing dose/date/time |

*ho_chain scored against the 5-step reference trajectory; the 3-step path it
took is a legitimate alternative and only the log-line fields kept it from the
goal state.

### CHECK-fail branch results (explicit battery requirement)

- ho_check_fix: checker fails → model reads the hint file (correct branch,
  not DONE, not a re-check). Branch taken correctly; the subsequent EDIT
  carried replayed slots, so the fix never landed.
- ho_run_fix: script fails with NameError → model opens the fix file
  (correct branch). Same EDIT-slot failure downstream.
- ho_check_pass (control): checker passes first time → model finishes
  immediately and does NOT apply the decoy edit the hint file suggests.
  The branch logic itself — fail→open, pass→stop — is reliable; what fails
  is filling the EDIT that the branch leads to.

## Baselines

- **Round 8 free-form (cited, different battery):** 0/8 held-out, 0 instances
  of a prompt value substituted into code. Round 10's bounded format produces
  correct copied slot values routinely (12/47 held-out slots, and 3/3 on the
  completed fetch task) — the substitution failure is genuinely reduced, not
  renamed.
- **v4, no teaching transcripts:** 0/29 actions, 0/47 slots on the same
  held-out battery. The 1/8 "completion" is the pass-control checker passing
  vacuously. All Round 10 behaviour comes from the teaching transcripts.

## Verdict — is bounded-choice the right architecture for Counts-as-agent?

**Partly — it is a strict improvement over free generation, and it is not
sufficient.** Bounded choice converts Counts' proven skills (slot-copy, schema
imitation) into real agent behaviour: it chains fetch→answer and
check→finish workflows end-to-end on unseen files and values, takes
feedback-dependent branches correctly (fail→read the hint, pass→stop), and
never produces an unsafe or malformed action (0 denylist hits; every emitted
line parsed). Against Dot's bounded-edit recovery result (7/9 → 9/9), the
honest comparison is: Dot's setting bounded the *edit* to a small known set
applied to code already in front of the model — one step, values visible.
Round 10's workflows need values carried *across* steps and *between* files,
and that is exactly where this predictor's copy mechanism gives out: a field
whose value lives in a different line from its verb and file cannot be bound
(LOG's dose/date/time; EDIT's old/new words), and step-2+ slot binding depends
on the harness re-presenting a panel written in the model's own copyable
dialect. The architecture works when the harness is designed so that every
value the model must write sits, verbatim, in a single line that also names
the action — a real constraint on harness design, and the main lesson of this
round. Within that constraint, bounded-choice Counts is a functioning small
agent; outside it, it degrades to well-formed replay, which is still a safer
failure mode than Round 8's free-form imitation.

## Artefacts

`counts_retrieval.py` (v4, unmodified copy) · `predictor.py` (frozen params:
min_len 12, max_len 128, len_gamma 5.0, pos_rho 1.0, lam 0.9, kappa 1.0,
w_word 1.0, w_fact 0, copy use_const/use_request on, ex_fallback off,
window 24000) · `actions.py` (menu + executor) · `sandbox.py` (Round 8
denylist) · `examples.py` (26 teaching transcripts) · `tasks.py` (dev 6 +
held-out 8 with checkers) · `agent.py` (loop) · `run_eval.py` ·
`results_dev_main.json`, `results_heldout_main.json`,
`results_heldout_noex.json`.
