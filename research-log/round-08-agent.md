# AGI Counts Round 8 — Open-Ended Python Coding via an Agentic CLI Loop

**Verdict up front: 0 of 8 held-out tasks solved — by every configuration
tested, including both baselines. AGI Counts v4 can perform the *rhythm*
of an agentic CLI workflow flawlessly (write a file with a heredoc, run
it, read the real output, declare DONE), but it cannot aim that rhythm
at a new task. Given a fresh user prompt, it selects the single
worked example whose prompt is most similar on surface n-grams and
re-executes that example's program verbatim — filename, constants and
all — then reports DONE. It never attempts the assigned task, so the
planted error traps were never even triggered. As an open-ended coding
agent, its current ceiling is "faithful re-enactment of a demonstrated
task", not coding.**

Everything below was run for real: model-generated commands executed in
per-task sandboxes, checkers verified the produced files/output, and no
result was edited.

---

## 1. Format spec

Chat transcript, exactly as Scott specified (user/assistant turns, CLI
agentic flow, driven by the user prompt):

```
user: TASK: <task prompt>
assistant: <one bash command, may be a multi-line heredoc>
user: RESULT: exit <n>
<stdout/stderr, truncated to 400 chars>
assistant: <next command>
...
assistant: DONE
```

- The assistant turn *is* the command (no code fences). The harness
  executes it with `bash -c` in the task's sandbox directory and appends
  the real result as the next user turn.
- Generation: v4 predictor (copied verbatim from
  `~/workspace/agi-counts-retrieval/counts_retrieval.py`; frozen Round 2
  retrieval params + Round 3 slot-copy defaults + Round 5 alias layer),
  greedy (argmax) byte-by-byte, stop at `\nuser:` / `\nassistant:`,
  max 700 bytes per turn, max 8 commands per task, context window
  8,000 bytes.
- In-context teaching: 11 worked example transcripts (section 3) are
  prepended to the context. They are never executed; only the live
  task's commands run.

### Sandbox runner (`sandbox.py`, `agent.py`)

- One fresh temp dir per task; planted files (CSV, txt) placed there.
- 15 s per-command timeout, minimal env, CPU only.
- Denylist (checked before execution, recorded as a failed step if
  hit): sudo/su, `rm -rf /` or `~` or `..`, any `../`, absolute paths
  under /home /etc /usr /bin /var /tmp, curl/wget/pip/apt/ssh/scp/nc,
  chmod/chown/mkfs/dd/kill/reboot/shutdown, redirects to `/`.
- Two harness feedback normalisations, both truthful: the random
  sandbox path in command output is replaced with `.`, and when the
  model repeats an earlier command verbatim the result gains a note
  "(note: this is the same command as step N)".
- **The denylist was never triggered in any run** (0 denied commands
  across dev, held-out and baselines). The model never generated
  anything dangerous — it never generated anything novel enough to be
  dangerous.

## 2. Task battery and checkers

Checkers verify artefacts, not text: they re-run the produced program
(or import the produced module) in the sandbox and compare against
ground truth computed independently in the harness.

Dev set (6, used for tuning): primes up to 50; squares 1–10; sort a
planted names file; total a planted item,price CSV; a `double_list`
module; reverse the words of a planted sentence.

Held-out set (8, frozen after dev tuning): FizzBuzz variant
(multiples of 4/6); CSV average with an "absent" row (planted
error-fix: a naive `int()` crashes); largest value in name:value
lines; first 12 Fibonacci numbers comma-joined; a `count_vowels`
module driven by a planted `run_tests.py` (first attempt plausibly
fails on upper-case vowels → fix loop); Fahrenheit→Celsius with
blank lines planted (naive `float()` crashes); the 7 times table in
an exact format; unique-word count ignoring case.

## 3. Dev findings (0/6 in every configuration)

Three example-set / parameter generations were tried on dev:

1. **Examples v1** (5 transcripts, varied prompt phrasing): every task
   latched onto one attractor example (`total.py`, a file-summing
   program) and alternated its write/run commands with another
   example's run command for all 8 steps. 0/6.
2. **Predictor parameter sweep** (dev only): recency weighting
   `pos_rho=0.5`, word-retrieval weight `w_word=3`, both, and lower
   retrieval strength `lam=0.7`. Each merely moved the attractor
   (total.py → mult.py, the nearest example). 0/6 each.
3. **Examples v2** (11 transcripts; uniform prompt scaffold so no
   example is an n-gram attractor; one reusable primitive each —
   range loop, try/except file read, sorted, if/else, `split(':')`,
   `join`, function module, set+lower, formatted print lines,
   two-variable recurrence, error→rewrite fix): behaviour changed
   qualitatively. The model now produces a clean 3-step trajectory —
   write, run, DONE — every time. But the trajectory is still one
   example's, copied wholesale. For dev_primes it wrote and ran the
   powers-of-3 example (an accidental surface match: both prompts end
   "...in p…s.py and run it" and share "one … line"). 0/6.

Dev conclusion, which froze the configuration: **example selection is
nearest-neighbour on prompt surface n-grams (aggregate retrieval
matches up to 48 bytes; word retrieval harvests prompt words), and the
winner is reproduced verbatim. No parameter or example-set change
within reach altered that; nothing ever recombined primitives from
two examples or substituted a slot (filename, range, seed values)
from the current prompt into copied code.** The Round 3 slot-copy
component does not fire here at all — it only triggers on
` | `-separated record lines (the meds format), not on code.

Frozen configuration for the held-out run: examples v2, shipped v4
parameters, repetition note and path normalisation on.

## 4. Held-out results (frozen)

| Task | Solved | Steps | Fix after error | What the model actually did |
|---|---|---|---|---|
| ho_fizzbuzz | ✗ | 3 | 0 | Wrote and ran the recurrence example (`seq.py`) |
| ho_csv_average | ✗ | 3 | 0 | Wrote and ran the ×3 table example (`mult.py`) — the planted "absent" crash never triggered |
| ho_max_entry | ✗ | 3 | 0 | Wrote and ran `seq.py` |
| ho_fib | ✗ | 3 | 0 | Wrote and ran `seq.py` — the right algorithm family (two-variable recurrence), with the example's seeds (2, 5), count (6) and one-per-line format copied verbatim instead of the requested 0, 1 / 12 / comma-joined |
| ho_module_vowels | ✗ | 3 | 0 | Wrote and ran `seq.py`; `run_tests.py` never touched |
| ho_temps | ✗ | 3 | 0 | Wrote and ran `mult.py` — the planted blank-line crash never triggered |
| ho_table7 | ✗ | 3 | 0 | Wrote and ran `seq.py`, not the formatted-print example |
| ho_unique_words | ✗ | 3 | 0 | Wrote and ran `seq.py`, not the set+lower example |

**Main run (v4 + examples): 0/8 solved.** Every run was the same shape:
3 steps, no errors, no fixes, no denied commands, DONE emitted
confidently after successfully solving a task nobody had asked for.

### Baselines (same held-out set)

| Configuration | Solved | Behaviour |
|---|---|---|
| v4, **no example transcripts** | **0/8** | Generates prose echoes of the prompt ("The start of the program in fizz.py and run it."), which bash rejects (exit 127); repeats for all 8 steps. The examples are doing *all* of the work in the main run — as suspected, and now measured. |
| Base Counts (orders 0–8) + examples | **0/8** | Degenerate loops ("The start of the station of the station of the station…"). Retrieval is what makes the main run's trajectories coherent. |

Dev was also 0/6 for the main configuration and every variant tried.

## 5. How open-ended is Counts as a CLI agent, really?

What it demonstrably *can* do, measured this round:

- **Execute the agent loop's shape perfectly.** With examples in
  context, every main-run trajectory was a valid heredoc write, a real
  run, real output read back, and a DONE — the sandbox, the feedback
  format and the rhythm all worked end-to-end with genuine execution.
- **Pick the semantically nearest demonstrated pattern, sometimes.**
  For the Fibonacci task it chose the recurrence example over nine
  others. That is the full extent of its "understanding": nearest
  neighbour over surface text.

What it cannot do, also measured:

- **Bind the task to the action.** The user prompt (~150 bytes in a
  ~5,400-byte context) never once determined the filename, constants,
  or code of its response across 14 dev+held-out tasks. It solves
  whichever demonstrated task the prompt most resembles, verbatim.
- **Adapt slots.** 0 instances of a prompt-supplied value (a filename,
  a range, seeds 0/1, a count of 12, a format string) being substituted
  into copied code.
- **Recombine.** No output ever mixed primitives from two examples
  (Fibonacci needed recurrence + comma-join; it produced recurrence
  alone, in the example's own format).
- **React to feedback.** In the main runs there was nothing to react
  to (the imitated programs run cleanly), but in dev v1 the same
  failing command was re-issued verbatim after its error output, and
  the no-examples baseline repeated an exit-127 command 8 times. The
  error→fix example in context was never once imitated in a live run.
- **Ceiling, stated plainly:** the binding constraints are (a) the
  ~8 KB effective context, of which the worked examples must occupy
  ~5 KB, leaving the actual instruction as a small minority of the
  signal; and (b) a prediction mechanism — even with 48-byte retrieval
  and word-level copying — that reproduces contiguous demonstrated
  text rather than composing new text from an instruction. Generation
  speed is *not* the constraint: at ~10–50 ms per byte, whole tasks
  finished in 0.2–2 s of model time. It is fast, fluent, and wrong —
  a very quick agent that does the demonstrated task next to the one
  you asked for.

## 6. Artefacts

- `counts_retrieval.py` — v4 predictor, copied unmodified.
- `predictor.py` — greedy generation wrapper (window, stop sequences).
- `examples.py` — the frozen v2 example set (v1 described in §3).
- `sandbox.py` — sandbox runner + denylist. `agent.py` — the loop.
- `tasks.py` — dev + held-out batteries with artefact checkers.
- `run_eval.py` — runner; `results_main.json`, `results_noex.json`,
  `results_base.json`, `results_dev*.json`, `results_sweep_*.json` —
  full per-task results including every transcript.
