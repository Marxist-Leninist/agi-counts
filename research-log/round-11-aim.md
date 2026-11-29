# AGI Counts Round 11 — Learning to Aim: Value Substitution and Composition in the CLI Loop

**Verdict up front: the Round 8 ceiling is broken, conditionally.
The full Round 11 stack (minimal-pairs curriculum + plan scaffold +
interpreter-style code) solved 6 of 8 held-out tasks — 6 of 7
excluding the deliberate stretch task — with real execution and
artefact checkers. Value substitution, the metric Round 8 scored
0 on across 14 tasks, is 22/25 (88%) in the produced code. Every
ablation scored 0/8: minimal pairs alone changed literally nothing
(0/33 substitution), and the plan scaffold with ordinary direct
code produced near-perfect plans (22/25 values) that the code then
completely ignored (0/25 in code, 0/8 solved). The capability did
not come from either proposed mechanism alone; it came from
restructuring the code so that the model's two proven skills —
selecting a demonstrated pattern and copying values into a rigid
format — are the only skills the task requires. Both held-out
failures are plan-stage failures (a wrong schema choice; a value
outside the taught vocabulary), not code-stage failures: when the
plan is right, the code follows.**

Everything was run for real: model-generated commands executed in
per-task sandboxes, checkers verified produced artefacts, no result
was edited. Configuration frozen before the held-out runs
(`FREEZE.md`, 2026-11-29T11:26:37Z, with file hashes).

---

## 1. What was tested

Round 8's diagnosis: Counts re-enacted the single nearest example
verbatim — filename, constants, format — with zero prompt-value
substitutions across 14 dev+held-out tasks. Two mechanisms were
proposed and tested, plus one extension the dev evidence forced:

1. **Minimal-pairs curriculum.** For each of six task families
   (Fibonacci-style sequences, primes, word count of a planted
   file, CSV column total, reversal of a planted file, statistics
   of a planted number file), 2–4 worked transcripts identical in
   structure and differing *only* in slot values — demonstrating
   that the values are variables. (Round 8's examples each appeared
   once with fixed constants, making verbatim imitation optimal.)
2. **Plan scaffold.** The assistant's first turn is one rigid plan
   line, `PLAN | file: fib_a.py | seeds: 0, 1 | count: 12 |
   format: comma | run: python3`, its values filled by a new
   **plan-copy component** (see §4) — schema selection by
   IDF-weighted prompt overlap, value extraction from the prompt
   by the shape of the values the records show (filename by
   extension, number runs, closed-vocabulary words). The stock
   v3/v4 copy component provably cannot fill such lines (values
   have shape 'other'; its source search requires completed
   values to appear in the source line).
3. **Interpreter-style code (the extension).** Dev runs showed the
   plan coming out perfect while the code ignored it (§5). So the
   taught code style makes the plan the program's own data: every
   program begins `P = "PLAN | ..."` (filled by the same plan-copy
   component), a shared parse line builds a dict, a one-word family
   tag comment follows, and the family body reads its parameters
   from the dict at run time. Within a family the body is
   byte-identical across pairs; only the plan string varies.
   Retrieval selects the family (its proven skill), plan-copy
   substitutes the values (its proven skill), and the program's
   own semantics bind them — including combinations no example
   demonstrated.

Supporting components, each added after a measured dev failure:
**plan-echo** (command lines `cat > <file> <<'EOF'` and
`python3 <file>` take the filename and command tail from the
plan — after a novel filename, retrieval died and the model
continued the prompt's sentence instead); **tag-copy** (the family
tag is selected by the same IDF-overlap machinery as plan schemas,
because plain retrieval chose the tag by family example-count —
it picked "prime" for every dev task); a constant trailing plan
field `run: python3` (a plan ending in a novel filename ends in
bytes that occur nowhere in the examples, and retrieval vanishes
at that boundary); harness turn rules (plan turns and single-line
command turns end at the first newline — same boundary problem).

## 2. Held-out results (frozen configuration)

Held-out: same families, unseen slot values and unseen value
combinations, plus the designated new-arrangement task
(up-to × comma primes — that combination was never shown) and one
labelled stretch task (CSV *average*; only *total* was taught).

| Condition | Solved | Substitution in code* | Plan fields |
|---|---|---|---|
| **pairs + plan + interpreter code** | **6/8** | **22/25** | 22/25 (+8/8 const) |
| pairs + plan, direct code | 0/8 | 0/25 | 22/25 (+8/8 const) |
| plan only (1 example/family), direct | 0/8 | 0/25 | 17/25 (+8/8 const) |
| pairs only, no plan | 0/8 | 0/25 | — |
| Round 8 curriculum (baseline) | 0/8 | 0/25 | — |
| No teaching (baseline) | 0/8 | 0/25 | — |

\* Substitution counts each prompt-supplied value (file, seeds,
count, range, up-to, input, column, op, format) as substituted if
it appears correctly in the produced program (as a literal, or in
the program's embedded plan string). The constant `run: python3`
field is excluded here and reported separately (8/8 wherever plans
were produced at all). Including it, the headline figures are
30/33 for both plan conditions.

Per task, main condition (steps = executed commands):

| Task | Solved | Steps | Plan | What happened |
|---|---|---|---|---|
| ho_fib (0,1 / 10 / spaces) | ✓ | 5 | 5/5 | Unseen combination of known values |
| ho_primes_range (20–60) | ✗ | 2 | 3/4 | **Plan wrong**: schema selection chose `up to: 20` over `range: 20, 60`; the program then faithfully executed the wrong plan and declared DONE |
| ho_primes_combo (up-to × comma) | ✓ | 2 | 4/4 | **The new-arrangement task**: combination never shown; the interpreter body composed it at run time |
| ho_wordcount | ✓ | 2 | 3/3 | |
| ho_csv_total | ✓ | 8 | 5/5 | Solved, then re-ran the episode instead of emitting DONE (see §5) |
| ho_reversal | ✓ | 5 | 3/3 | |
| ho_stats_mean | ✓ | 5 | 4/4 | |
| ho_csv_average (stretch) | ✗ | 5 | 3/5 | **Plan incomplete**: `mark`/`average` are outside the taught closed vocabularies, so the plan ended after `input`; the model then did the nearest taught task (total → 240) |

Dev set (6 tasks, used for all tuning): main condition 6/6,
plan fields 24/24, substitution 24/24. Direct-code plan condition
on dev: plans 18/18, solved 0/6. Pairs-only on dev: substitution
0/18, solved 0/6.

## 3. Ablation reading

- **Minimal pairs alone: no effect whatsoever.** Substitution
  0/33, solved 0/8, behaviour indistinguishable from Round 8.
  Showing a counting/retrieval learner the same task with
  different constants does not make the constants variables —
  there is no mechanism in the model that binds a prompt value
  to a code position, and pairs do not create one.
- **Plan alone (single examples): partial.** Plan fields 17/25 —
  with one example per family, several fields (the fib family's)
  cannot be learned as variables at all. Pairs are what make the
  *plan* generalise; they are necessary but radically
  insufficient.
- **Pairs + plan + direct code: the clean negative.** Identical
  plan quality to the winning condition (22/25, same three
  misses) and 0/8 solved, 0/25 substitution *in code*. The plan
  hypothesis as originally stated — "the plan anchors the
  literals and retrieval over its own plan pulls the right
  constants into the code" — is **falsified**: measured directly,
  retrieval cannot carry values from the plan into code literals,
  because its backward matches stop at exactly the bytes where
  the values differ, and the plan's distinctive fields sit
  farther back than the shared code prefix is long.
- **The interpreter restructure is what carried it.** Once the
  program's parameters live in a rigid-format string that a copy
  component can fill, and the body is a constant the retriever
  can reproduce, every remaining sub-problem (family selection,
  tag choice, command filenames) is a selection or copying
  problem — the two things Counts measurably does well.

## 4. The plan-copy component (predictor extension)

Added to this round's copy of `counts_retrieval.py` as
`predict_v5` (+ `plan_echo_counts`, `plan_tag_counts`); the
retrieval folder's original is untouched. Nothing about any task,
filename, or value is built in:

- **Schema**: prior PLAN records whose field labels match the
  labels already written determine the current field; records are
  subgrouped by (label, total length) so plan *termination* is
  selectable (word-count plans end at `input`; CSV plans continue).
- **Selection**: subgroups whose field varies and whose value can
  be extracted from the current prompt are candidates; ties break
  by IDF-weighted word overlap between the current prompt and
  each subgroup's own example prompts.
- **Extraction** by the shape of the values the field takes across
  records: filename → the prompt token with a matching extension;
  number list → the run of that many prompt numbers joined by
  ", "/" and "/" to "; single number → the first prompt number
  not part of such a pair; word → the candidate (from the label's
  global vocabulary) whose root occurs earliest in the prompt.
  A field constant within a schema but variable for its label
  globally is extracted from the prompt (this is what gives the
  unseen up-to × comma plan its `format: comma`).
- **Abstention**: if extraction fails, plain prediction decides
  the byte and the error stays measurable.

## 5. Where it still fails — precisely

1. **Plan schema selection can pick the wrong schema**
   (ho_primes_range). Both `up to` and `range` subgroups could
   extract a value from "from 20 to 60"; the IDF tie-break lost.
   A contributing cause is identified and owned: the stopword
   list used for overlap includes **"from"**, the single most
   discriminating word for the range schema. With the plan wrong,
   everything downstream was right — the failure is entirely
   "plan wrong", the first of the three hypothesised failure
   points. (Not fixed post-freeze; reported as found.)
2. **Closed vocabularies bound the plan** (stretch task).
   `average` and `mark` were never taught, so no subgroup could
   extract them and the plan truncated. Composition *within* the
   taught vocabulary works (ho_primes_combo); composition
   *beyond* it fails at the plan stage, before code is written.
3. **DONE is unreliable.** After a novel result output, retrieval
   dies at the turn boundary (the output bytes match nothing) and
   the model often restarts the episode — plan, write, run again —
   instead of emitting DONE (ho_csv_total used 8 steps; several
   dev tasks 5). Artefact checkers make this wasteful rather than
   fatal, but a second episode could in principle overwrite a
   correct program with a wrong one. It did not happen in this
   battery; it is the clearest remaining loop defect.
4. **Family/tag selection is frequency-sensitive.** Plain
   retrieval chose tags and bodies by summed extension weights —
   i.e., by how many examples a family has and whether families
   share a first byte (measured at one body-start position:
   correct byte lost 188 vs 192). The copy-style selection
   components exist precisely because raw retrieval arithmetic
   has this bias; anything not covered by a selection component
   still suffers from it.

## 6. Disclosures and limits

- max_len was raised 48 → 160 for **all** Round 11 conditions
  (frozen, dev-tuned): the interpreter layout puts ~55 bytes of
  shared parse line plus the plan string between the plan's
  fields and the body. Round 8's 0/8 was measured at 48 with its
  own harness; the r8 baseline here reproduces Round 8's
  *curriculum* under Round 11's frozen predictor/harness (and
  still scores 0/8, 0/33).
- Context window 8000 everywhere except the interpreter
  condition (12288; its curriculum is 11,244 bytes, every other
  curriculum ≤ 7,349). Long runs can slide the earliest examples
  out of even that window; not observed to decide a held-out task.
- The constant `run: python3` plan field is one free field in
  every plan-accuracy count; all headline substitution figures
  exclude it (22/25), with the inclusive figure (30/33) also
  reported.
- The interpreter style is a real restriction on what "writing
  code" means here: the model writes a config string and selects
  a demonstrated program body; the *program* does the computing.
  That is a legitimate and common programming pattern
  (config-driven programs), and it is also exactly the boundary
  of the result: Counts did not learn to compose novel code
  text. It learned — via curriculum + copy machinery — to aim
  demonstrated code at a novel task. Generalisation shown is
  over values and over combinations of taught primitives,
  within six families, in a sandbox, on tasks of this size.
- Sandbox discipline as Round 8 (per-task temp dirs, denylist,
  no network); the denylist never triggered in the final held-out
  runs. (During dev, my own primes body used a loop variable
  `dd` that trips the `\bdd\b` pattern — a curriculum bug, fixed
  by renaming, recorded here because it briefly masqueraded as a
  model failure.)

## 7. Artefacts

- `counts_retrieval.py` — v4 predictor copy + Round 11 extensions
  (`plan_copy_counts`, `plan_echo_counts`, `plan_tag_counts`,
  `predict_v5`), each documented in situ.
- `curriculum.py` — minimal-pairs curriculum (direct style);
  `curriculum_interp.py` — interpreter-style variant. All 16
  teaching transcripts in both styles were executed and verified
  truthful before use.
- `tasks.py` — dev + held-out batteries with artefact checkers,
  expected plans, and substitution needles.
- `agent.py`, `predictor.py`, `sandbox.py`, `run_eval.py` — the
  loop, generation, sandbox, runner.
- `FREEZE.md` — freeze timestamp and sha256 of every file above.
- `results_dev_*.json`, `results_ho_*.json` — full per-task
  results including every transcript.
