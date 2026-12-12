# Internal learned routing: native-token binding experiment v1

## Claim being tested

Can a trained token-selection operation select the value bound to a requested
label when the value's native token never appeared in training, the wording is
new, and irrelevant padding increases? This is a one-token binding experiment.
It does not measure full language generation, stopping, arbitrary unseen labels,
multi-token values, reasoning, or AGI. Four label words are seen during training.

The current native router in `joint.hpp` first requires an exact repetition of
the preceding two tokens. Its four learned weights reweight matched distance
bands. Changing only those weights cannot propose candidates the exact cue
filter excluded. The experimental replacement learns attention over **every
prompt position** and contributes its output inside the normalized next-token
distribution. It does not parse IDs, search answer strings, construct an answer
dictionary, choose a semantic task branch, or substitute a completed answer.

## Frozen data

Run `python generate_binding.py --output data` once before fitting. Defaults:
1,024 training, 256 development and 512 test prompts, plus 1,024 paired
interventions. Each prompt contains four shuffled label/value records and a
query. Every prompt position remains a possible output location; instruction,
punctuation and padding tokens are not excluded from attention. Only the data
generator knows record boundaries and target positions.

Native `o200k_base` values are one token each. Train/dev/test value pools are
disjoint, and generation asserts every held-out value token is absent from all
training prompts. Wording splits hold out complete question templates while
reusing their vocabulary. Target record position is balanced, avoiding a fixed
first/last-record solution. Test strata are new values, new wording, 8 padding
tokens and 32 padding tokens. Padding counts are the number of repeated ` pad`
items after an ignore-padding header, not a claimed exact distance to the ID.

Test permutations preserve the answer. The record-removal control deletes the
only occurrence of the correct token and must be reported separately; this
pointer architecture cannot output that token without the Counts path. It is
not an additional independent generalisation sample or an unknown-answer test.

## Actual Counts cache contract

Generator JSONL has `id`, `split`, `tokens` (native integer IDs), `target`,
`category`, `prompt`, and audit fields. Model input is **tokens only**. Neither
`target` nor audit/category/ID fields may be input features.

The root's actual-checkpoint scorer should cache each unique prompt token's
probability, the unrestricted native global argmax token/probability, prompt
hash, native checkpoint/scorer identity, decoder and long-router activation
counts. This can be computed from tokens without reading the target. Record a
pure native-table cache separately from the current full native router cache.
No probability renormalization over just prompt candidates is permitted.

For mixture weight `g`, the model probability is

`p(y) = (1-g) * p_pointer(y) + g * p_actual_counts(y)`.

`p_pointer(y)` sums learned position probabilities where the prompt token equals
`y`. Tokens absent from the prompt have pointer mass zero. The exact global
mixture argmax is among every unique prompt token and the Counts unrestricted
argmax: outside the prompt all probabilities share multiplier `g`. A cache of
those probabilities is therefore sufficient without restricting Counts' output
vocabulary. A test target must never be inserted as an extra candidate.

## Model and controls

Use a small learned sequence encoder and pointer head, with fixed seeded random
token features so unseen native tokens have a defined representation. The
encoder and query/key projections are trained on answer-token likelihood.
No target-position supervision is needed; repeated occurrences are summed.
Save weights, native base identity, tokenizer, data hash and mixture policy.

Required paired results on the same prompts:

1. Actual Counts alone.
2. Learned pointer trained alone.
3. Internal learned pointer plus actual Counts.
4. That same hybrid checkpoint with Counts disabled, without retraining.

Also report same-checkpoint pointer probability alone. If a selected mixture
has zero Counts weight, it shows no Counts contribution. If the trained pointer
alone is as good, attribute the demonstrated operation to that learned module.
This still can be a model architecture result; it does not establish that count
memory caused it. Report the original router activation counts to locate the
old candidate failure. Do not describe a generic Markov cache as actual Counts.

## Predetermined training and acceptance

Use seeds 11, 22 and 33. Record learning curves at updates 256, 1,024 and 4,096,
or predeclared equivalent epochs, with one CPU thread and batch size 32. Select
the reported checkpoint using development data only among checkpoints that pass
the 95% training-probe fit gate. Keep the best-development checkpoint without
that fit condition separately as a diagnostic. Permit development-only
early stopping after at least 1,024 updates when development accuracy is at
least 98% for two consecutive checks; retain all earlier checkpoints/results.
The fitting and development-selection phase has a disclosed CPU wall-time cap,
initially 30 minutes for all seeds; final test evaluation is measured separately.
If the cap is reached, label incomplete seeds rather than silently
changing the stopping rule or claiming the architecture cannot learn.

Before opening test JSONL or evaluating test results, require all six selected
models to reach at least 95% training accuracy on a fixed train probe, and require
the fitting/selection phase to finish without budget exhaustion. Otherwise save
curves, checkpoints and `test_unsealed: false` and stop before test evaluation.
Failure to fit that probe is inconclusive about transfer. A diagnostic positive result requires at least 90%
new-value exact accuracy and 80% in each harder stratum, supported across all
three seeds. These are engineering decision thresholds, not proof of general
intelligence. Preserve any failures and do not tune against this test after
reading it. Pairwise corrected/broken counts and permutation consistency matter
alongside averages.

Use one ordered quality index while preserving its components:

`50 * macro_stratum_exact_accuracy + 50 * clip(1 - native_gold_nll_bits / log2(201000), 0, 1)`.

This uniform-native-token reference differs from the earlier byte pilot's
8-bit reference, so the two indices are not directly comparable. Report token
loss, exact results, training fit, parameter count, model bytes, update exposure,
cache build time, training time and full prompt-to-answer evaluation time.
Cached experiments do not measure native deployment latency.

## Software checks before training

Check padding masks; changing masked padding must not change the distribution.
Check output normalization, repeated-token mass aggregation, gradients, save/load
identity and same-checkpoint memory-off identity. Check all token positions,
including instruction/punctuation positions, are eligible. Test exact mixture
argmax against a dense synthetic vocabulary. Verify split/label hashes before
loading. No website deployment follows from this task alone: broader frozen
chat regression evaluation and a verified internal model improvement are needed.
