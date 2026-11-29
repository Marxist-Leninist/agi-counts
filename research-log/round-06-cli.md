# AGI Counts Round 6 — "write a transformer with agentic CLI commands"

Scott's "fancy real test": can Counts, given a natural-language request,
produce the exact shell command an agent would run to write and launch
a transformer training script — with the requested hyperparameters in
the right places inside the code — and does the generated command
actually run?

Short answer: the plain model cannot do it at all (0 everywhere), but
with one generalisation of the Round 3 slot-copy mechanism — from
` | `-separated records to multi-line template blocks — the skill
transfers completely: **held-out exact match 14/14, all 84 slot values
correct, and 3/3 generated commands executed end-to-end and produced
the requested checkpoint files.**

## 1. Task format

Each prompt contains four worked examples and one target request.
An example pairs a request with the exact command block:

```
Request: write a transformer with 4 layers, 8 heads, d_model 256, train 300 steps, learning rate 0.001, save to tiny.pt
Command:
cat > train_transformer.py <<'EOF'
<full Python script; the only varying lines are:>
LAYERS = 4
HEADS = 8
D_MODEL = 256
STEPS = 300
LR = 0.001
OUT = "tiny.pt"
<rest of script identical in every example>
EOF
python3 train_transformer.py
```

The script is a real, self-contained transformer trainer: token +
positional embeddings, pre-norm blocks with multi-head causal
self-attention and ReLU MLPs, manual backpropagation, Adam, trained
as a character LM on a small built-in text, checkpoint saved with
`np.savez` to the requested filename. Six slots: `layers`, `heads`,
`d_model`, `steps`, `lr`, `out`.

Environment note: this VM has **no PyTorch** (checked first); NumPy
1.26.4 is installed, so the template is pure NumPy rather than
installing a large package. Before the template was frozen, the
trainer was verified standalone: numerical gradient check over all
parameters (worst relative error 2.4e-05) and a trial run (loss
3.35 → 1.68 in 30 steps at a tiny config, checkpoint written).

The model must generate the whole block (~6.2 KB, byte by byte,
greedy) after the final `Command:`. Scoring per case:

- **exact**: generated block identical to the expected block;
- **per-slot**: the six constants parsed out of the generated script
  and compared with the request;
- **template validity**: generated vs expected compared after
  replacing the six slot values with a placeholder (template fidelity
  independent of slot correctness).

## 2. Dev findings (12 dev cases; 4 phrasings: std / kv / paren / please)

| predictor | exact | template | slots |
|---|---|---|---|
| base Counts | 0/12 | 0/12 | 0/72 |
| plain v3 (Rounds 1–3 model, unchanged) | 0/12 | 0/12 | 0/72 |
| v4 slots-only ablation (see below) | 0/4 | 0/4 | 0/24 |
| **v4 (frozen)** | **12/12** | **12/12** | **72/72** |

Why plain v3 fails, measured, not guessed:

- At the block start it picks `c` (p≈0.55) but then drifts —
  `cached to {` instead of `cat > ...` — after which no suffix match
  exists and the generation degenerates into long runs of spaces.
- At a slot (context `LAYERS = `) its distribution is uniform over
  the four *example* values (0.224 each for first digits 1/2/4/8):
  retrieval can only vote for values it has seen, so an unseen
  requested value has essentially no chance. This is exactly the
  limitation Round 3's copy component addressed for meds records —
  but that component keys on ` | `-separated record lines and never
  fires on code.

The extension (template_copy.py), a generalisation of the same idea:

- segment the prompt into (Request, Command) example pairs;
- build the **consensus template** line-by-line across the example
  blocks: identical lines are fixed text; a differing line is a slot
  line, split into head/value/tail by locating each example's own
  slot value (extracted from its request) inside its line — this
  matters: a naive common-prefix split eats the shared `0.0` of
  every LR value into the "prefix" and corrupts the slot (found and
  fixed during dev);
- extract the target request's slot values with generic
  label-anchored patterns (the label is the identifier in the line
  head, e.g. `LAYERS`), with a shape+order fallback;
- while the generation stays on-template, vote for the next byte of
  the instantiated template; abstain (leaving plain v3 in charge) if
  it ever leaves the template shape. Mixed into the predictor with
  the same constants as Round 3's copy component (w=10,
  lam=0.95, kappa=1.0) — dev was perfect at these, so nothing was
  retuned.

Component unit test on dev: extraction correct on 12/12 requests;
walking along each expected block, the component votes for the
correct next byte at all ~6,215 positions of all 12 cases.

Ablation: with slot voting only (fixed text left to retrieval,
`vote_fixed=False`), dev collapses to 0/4 exact / 0 template /
0 slots — once retrieval drifts off the template (the `cached`
failure), slot guidance alone never gets it back. Voting for the
consensus fixed text as well as the slot values is what makes the
mechanism work; that is the direct analogue of Round 3 copying the
constant `taken` field.

## 3. Freeze

Approach frozen 2026-11-29T10:45:13Z (FREEZE.md) before the held-out
set existed. Held-out: 14 cases; slot values for layers {3,5,6,7},
d_model {96,160,320,448}, steps {45,75,120,180,250,500},
lr {0.002,0.0005,0.005,0.0015} and output filenames
{model_a.pt, ckpt-final.pt, web_net.pt, attn6.pt, m2.pt,
small_one.pt} never used as targets in dev; heads ∈ {2,4} (2 never a
target before; 4 seen only inside examples). Two phrasings —
'need' ("I need a transformer model with … model width … checkpoint
file …") and 'buildme' ("build me a {L}-layer transformer …; run
{S} steps (lr {LR}) and write the result to …") — appear nowhere in
dev or in the in-context examples; the other cases reuse dev
phrasings with unseen values.

## 4. Held-out scores (frozen v4, run once)

| predictor | exact | template | slots |
|---|---|---|---|
| **v4** | **14/14** | **14/14** | **84/84** |
| base Counts | 0/14 | 0/14 | 0/84 |
| plain v3 | 0/14 | 0/14 | 0/84 |

Per phrasing (v4): unseen 'need' 5/5, unseen 'buildme' 4/4,
std 2/2, kv 1/1, paren 1/1, please 1/1. The two phrasings the model
had never seen account for 9 of the 14 cases and are perfect —
extraction anchors on the slot labels and content words, not on the
dev phrasing templates.

## 5. Execution — the real test

The three designated held-out cases (0, 1, 2 — small configs) had
their **model-generated** blocks extracted, inspected (exactly the
heredoc write + run line; no network/deletion/absolute-path
constructs; all three passed inspection), and run with `bash` in
fresh sandbox directories (minimal env, no network use, hard
timeout). A generated command counts as passed only if the process
exits 0 and the checkpoint file with the *requested* name exists.

| case | request (phrasing) | result |
|---|---|---|
| 0 | 3 layers, 2 heads, d_model 96, 45 steps, lr 0.002 → model_a.pt ('need') | **PASS** — exit 0, model_a.pt (2,754,434 B), loss 3.35 → 0.68 |
| 1 | 3 layers, 4 heads, d_model 160, 75 steps, lr 0.0005 → ckpt-final.pt ('buildme') | **PASS** — exit 0, ckpt-final.pt (7,532,930 B), loss → 0.21 |
| 2 | 5 layers, 2 heads, d_model 96, 45 steps, lr 0.005 → m2.pt ('need') | **PASS** — exit 0, m2.pt (4,543,538 B), loss → 1.19 |

**Execution: 3/3.** Disclosure: case 1's first attempt hit the
240 s timeout because this VM's CPU is heavily shared (several agent
jobs were running; the training process was getting ~20% of a core).
It was re-run with a 600 s timeout and passed; case 0 was also
re-run through the harness for a uniform record and passed (its
first run had already produced model_a.pt with the identical byte
count — training is seeded and deterministic). The timeout was an
environment limit, not a defect in the generated command: the same
bytes that timed out at 240 s are the bytes that then ran to
completion.

## 6. Verdict

The slot-copy skill generalises from meds lines to code-bearing CLI
commands — with one honest qualification. What transfers is not the
Round 3 component itself (it never fires on code) but the *pattern*
behind it: learn the schema from the in-context examples, locate the
values in the request, and copy them into the schema's slots while
generating. Generalised from ` | `-fields to a line-aligned template
with labelled slots, it took the task from 0/14 (every baseline) to
14/14 exact on a frozen held-out set with unseen values and unseen
phrasings, and the generated commands genuinely train transformers:
3/3 executions produced the requested checkpoint with the loss
falling as expected.

Equally plain: the underlying Counts model learned nothing new here.
Base Counts and the full Round 1–3 model both score zero on every
metric — left to itself the model cannot even reproduce the fixed
template, let alone place unseen values. All of the capability lives
in the copy mechanism wrapped around it, exactly as in Round 3. What
Round 6 adds is evidence that the mechanism is not a meds trick: the
same learn-schema-then-copy-values pattern works on a ~6.2 KB
artefact with code inside it, two orders of magnitude larger than a
meds line, and survives contact with a real shell.

## Files

- `template_src.py` — the frozen script template (placeholders).
- `cli_synth.py` — task format, examples, dev cases.
- `template_copy.py` — the v4 component + predictor.
- `eval_lib.py`, `run_inc.py`, `run_eval.py`, `merge_results.py` —
  generation/scoring harness (greedy, mirrors Round 3 style).
- `gen_heldout.py`, `FREEZE.md` — held-out set + freeze record.
- `run_exec.py`, `exec_results.jsonl` — execution test + records.
- `dev_*.json`, `heldout_*.json`, `results/` — raw scores.
