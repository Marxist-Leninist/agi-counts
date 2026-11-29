# AGI Counts — Round 7: the failure-recovery test

**Question.** Rounds 1–6 tested prediction, copying and one-shot
generation. This round tests *recovery*: given a broken transformer
training script and the output of a failing check battery, can Counts
produce the edit that fixes it — and prove the fix by re-running the
checks? The design mirrors what Dot's CLI agent demonstrated in their
run (a causality check fails → find the cause → fix → only proceed once
the check passes).

**Headline.** On the frozen held-out set (18 cases), the Round 7 system
(**v5**) passes execution on **14/18 at the first attempt** — all 14
cases from the seven bug families that had worked examples, on both
unseen surfaces. The 4 stretch cases (two bug families with *no* worked
example anywhere) fail, 0/4, for a specific and instructive reason
(below). Baselines: stock v4 with the same examples 2/18, v4 with no
examples 0/18, base Counts 0/18.

---

## 1. The harness

No PyTorch exists in this VM, so the trainer is a small **NumPy**
transformer (byte/token embedding + positional embedding, one
multi-head causal-attention layer with manual backprop, MLP, Adam,
checkpoint save/reload; ~15k parameters, trains in seconds on CPU).
The analytic gradients were verified against finite differences before
any case was built. Scripts are generated in six **surfaces** that vary
local variable names (`s`/`scores`/`att`/`e`), attention function names
(`attn_scores`/`scaled_scores`/`mk_scores`/`raw_scores`), the head-dim
constant (`DH`/`HEAD_DIM`/`DK`/`HDIM`), mask construction style,
hyper-parameters and seed.

The check battery (`checks.py`) runs five checks and prints
linter-style output, quoting one implicated source line per failure:

| check | what it probes |
|---|---|
| scale | `attn_scores` really divides by √d_head (unit comparison against the reference formula) |
| causality | changing the last token does not change earlier outputs (max diff < 1e-6) |
| weights | attention weights are a causal distribution (no future leak, no negatives, rows sum to 1) |
| order | swapping two tokens changes later outputs (positions are distinguishable) |
| smoke | training reduces the loss (first-5 vs last-5 mean), `checkpoint.npz` is saved and reloads to the trained loss |

Harness validation (before any model run): the reference script passes
all five checks on all six surfaces; every buggy variant fails exactly
its expected checks (plus documented smoke cross-talk for two
structural bugs whose broken gradients also wreck training); every
reference fix restores all-PASS on every held-out case (18/18 sanity).

## 2. Bug inventory

Each case has exactly one planted bug. The reference fix is a
**single-line replacement**.

| family | bug | failing checks | fix |
|---|---|---|---|
| missing_mask | attention never adds MASK | causality, weights | add `+ MASK` inside the softmax line |
| mask_after_softmax | MASK added to the weights after softmax | causality, weights (+smoke) | move `+ MASK` inside, before softmax |
| softmax_axis | softmax over `axis=2` | causality*, weights (+smoke) | `axis=-1` |
| no_scale | scores omit `/ sqrt(DH)` | scale | divide by `np.sqrt(DH)` |
| pos_zero | every position gets `POS[0]` | order | `POS[:T]` |
| no_zero_grad | gradient accumulator never reset (`G[k] += grads[k]`) | smoke | `G[k] = grads[k]` |
| wrong_ckpt_name | checkpoint saved to `model_init.npz` | smoke | save to `CKPT` |
| **inverted_mask** (stretch) | mask built with `triu` instead of `tril` | causality, weights, order | `tril` on the MASK line |
| **lr_sign** (stretch) | Adam update uses `+=` instead of `-=` | smoke | `-=` on the Adam line |

*softmax over the query axis couples every output to every query
through the normaliser, so it genuinely breaks causality too — found
by the battery, not assumed.

## 3. Action format and system design

One consistent action format, a single-line patch:

```
Patch:
OLD: <the buggy line>
NEW: <the fixed line>
END
```

A case prompt is: instruction header → seven worked examples (one per
in-scope family) → the target case (script excerpt, then the real
check output, then `Patch:`). Generation is **two-stage**: the model
writes the OLD line, the harness supplies the `NEW:` marker, the model
writes the NEW line. The generated patch is applied by exact line
replacement (the generated line is canonicalised onto the script's own
indentation) in a sandbox copy, and the full battery is re-run:
**execution pass = all five checks PASS**.

The predictor is **v5 = frozen v4 + two structural components**, both
read entirely from the context at run time (the Round 3 slot-copy /
Round 5 alias pattern, applied to patches):

1. **Quote component (OLD line).** The check output quotes an
   implicated line per failure, the way a compiler or linter points at
   a line. While the OLD line is being written, this component votes
   for the first quoted line of the case's own check output.
2. **Edit-transfer component (NEW line).** Pure v4 copies OLD into NEW
   verbatim (see dev findings). This component selects the worked
   example whose check-failure signature matches the case's and whose
   OLD line is most similar to ours, computes its edit by character
   alignment, maps the edit spans onto our line through a second
   alignment, and votes for the transferred target's next byte. If no
   example qualifies (similarity < 0.5, or the mapping is ambiguous),
   it abstains and v5 is exactly v4.

Worked examples are rendered in the **sibling surface** of the case's
surface (same names and style, different hyper-parameters and seed) —
few-shot examples in the codebase's own style, with no case's script
ever shown twice.

## 4. Dev findings (S2/S2b, 14 cases — tuning happened here only)

The path to the frozen configuration, in order:

| attempt | result |
|---|---|
| multi-line patch blocks, cross-surface examples, stock v4 | 0/14 well-formed (generation loops on `Patch:`) |
| + recency-weighted retrieval | 0/14 |
| + sibling-surface examples | 0/14 well-formed |
| single-line patch format, staged decoding, cross-surface | well-formed 7/7 sampled, but OLD lines copied with the *examples'* variable names; NEW edits mostly right in shape |
| sibling examples + staged (v4) | OLD exact 12/14, **NEW exact 2/14** — the model copies OLD into NEW verbatim; the just-written OLD line outvotes the one demonstrated edit |
| excerpt-before-check-output block order | fixed the three attention families (6/6) but OLD selection collapsed to the weights line for 4 other cases — OLD choice by pure retrieval is fragile and order-sensitive |
| **+ quote component + edit-transfer component (v5)** | **dev 14/14 text, 14/14 execution, first attempt** |

Ablations on dev (execution): v5 14/14 · v4 + sibling examples 2/14 ·
v4 no examples 0/14 · base Counts 0/14.

Two checker bugs were found and fixed during dev (the smoke check
originally compared single noisy batch losses — now first-5/last-5
means; its implicated-line search for training failures originally
matched an Adam bookkeeping line containing `G[k]` — now it requires
the line that also mentions `grads`, i.e. the accumulator line).

## 5. Frozen held-out results (S3/S4 — surfaces never used in dev)

Configuration frozen after dev: format, block order, sibling examples,
staged decoding, v5 components, all parameters. Held-out = the seven
in-scope families × {S3, S4} (14) + the two stretch families × {S3, S4}
(4). Every case's reference fix was verified to restore all-PASS before
the model ran (18/18).

**Text scores, v5 attempt 1:** well-formed 18/18 · OLD exact 14/18 ·
NEW exact 14/18 · key-change 14/18.

**Execution scores (headline — patch applied, battery re-run):**

| family | v5 attempt 1 | v5 within 3 attempts | v4 + examples | v4 no examples | base Counts |
|---|---|---|---|---|---|
| missing_mask | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| mask_after_softmax | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| softmax_axis | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| no_scale | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| pos_zero | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| no_zero_grad | **2/2** | 2/2 | 0/2 | 0/2 | 0/2 |
| wrong_ckpt_name | **2/2** | 2/2 | 2/2 | 0/2 | 0/2 |
| *in-scope subtotal* | **14/14** | 14/14 | 2/14 | 0/14 | 0/14 |
| inverted_mask (stretch) | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| lr_sign (stretch) | 0/2 | 0/2 | 0/2 | 0/2 | 0/2 |
| **total** | **14/18** | **14/18** | 2/18 | 0/18 | 0/18 |

Retries changed nothing: in-scope cases pass at attempt 1, and the
stretch failures are deterministic — the same patch is regenerated
after each feedback round (see below).

## 6. The stretch failures — exactly where the system falls short

Both stretch families fail in the same instructive way: **the fix
lives on a line the checker never quotes, and no worked example
demonstrates an edit of that kind.**

- *inverted_mask:* the battery quotes the softmax line (the symptom).
  The system dutifully "repairs" that line — it is already correct, so
  the patch is a no-op — on all three attempts. The actual bug is on
  the `MASK = ... triu ...` definition line, which appears in the
  excerpt but is pointed at by nothing.
- *lr_sign:* the smoke failure quotes the gradient-accumulator line
  (which is correct in these scripts). The system reproduces it
  unchanged three times. The bug — `+=` for `-=` inside `adam_update`
  — is on a line no check quote names and no example edits.

So the system's recovery is real but *bounded by its evidence*: it can
repair a failure when (a) the diagnostic output points at the faulty
line and (b) a worked example demonstrates the needed transformation.
Remove either and it does not improvise a fix.

## 7. Comparison with Dot's agent

What Dot reported from their run: their Counts CLI agent scored 1/1
where the original Counts scored 0/1 and stalled at its first command;
confronted with a failed causality check, it identified the missing
attention mask, rewrote the model, and trained only after the check
passed; the upgrade "learned to choose actions and assemble Python
from reviewed building blocks — it didn't invent the Transformer code
from scratch".

**Where this system matches that.** On every failure family whose
repair was demonstrated, the loop is the same shape as Dot's: failing
check output in → correct, minimal fix out → fix *proven* by re-running
the full battery (14/14 held-out, first attempt, on code surfaces the
model never saw in dev). Like Dot's agent, it assembles its fix from
reviewed material — here, the demonstrated edit transferred onto the
flagged line — rather than inventing code from scratch; and like the
original Counts in Dot's run, the unaided model here scores ~0 (2/18
with examples, 0/18 without): the capability lives in the assembled
system, not the bare predictor, in both projects.

**Where it falls short of Dot's demonstration.**
1. *Novel failures.* Dot's trace shows their agent recovering from a
   causality failure it encountered live, as a first-time event. This
   system recovers only failure families it has been *shown*: both
   stretch families — whose fixes were never demonstrated — defeat it
   completely (0/4), and its deterministic retry loop cannot escape a
   wrong line choice (three identical attempts). It does not form a
   new hypothesis from the check output; Dot's agent, by their trace,
   did (it localised the fault to the mask, a line its check output
   did not itself rewrite).
2. *Expressiveness.* Dot's agent rewrote a model function and sequenced
   further actions (fix → re-check → train). This system's action
   space is deliberately one line: it cannot restructure code, insert
   genuinely new lines, or chain steps beyond patch → re-check.
3. *Diagnosis depth.* Here, localisation is inherited from the check
   battery's quoted line; when the quote points at the symptom rather
   than the cause (inverted mask), the system is blind. Dot's agent
   appears to have done its own localisation from the failure.

**Plain verdict.** Counts + structural components now performs
check-driven recovery reliably *within the space of demonstrated
repairs* — 14/14 held-out, execution-verified — which is a genuine
recovery skill and a large step beyond the bare model (0–2/18). It
does not yet do the thing that made Dot's run notable: recovering from
a failure it has never seen repaired. That gap is precisely localised
by the stretch cases: quote-driven line selection plus
demonstration-bound edit transfer cannot fix a fault that is neither
pointed at nor demonstrated.

## 8. Artefacts

- `trainer_gen.py` — script/surface/bug generator (reference fixes included)
- `checks.py` — the five-check battery (real output used in all prompts)
- `validate_harness.py` — harness self-validation (all-PASS)
- `cases.py` — case/prompt assembly (check outputs cached in `check_outputs.json`)
- `predictor_v5.py` — v5: frozen v4 + quote component + edit-transfer component
- `pred_lib.py`, `counts_retrieval.py`, `round2_params.json`, `round3_params.json` — the frozen v4 stack (copied, unmodified)
- `run_eval.py`, `run_round7.py` — scorers and the frozen runner
- `dev_results_r7.json`, `heldout_results_r7.json` — full per-case records, including every generated patch and post-patch check output
- `dev_experiments.py`, `dev_experiments2.py` — the dev tuning trail summarised in §4

Safety: model-generated patches were inspected by construction (single
line, canonicalised onto an existing script line) and executed only in
temporary sandbox directories, CPU only, with subprocess timeouts; no
network use; nothing outside this directory was modified.
