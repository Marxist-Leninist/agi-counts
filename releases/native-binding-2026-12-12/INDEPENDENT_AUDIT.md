# Independent audit of the native binding experiment

Audited 12 December 2026 from saved evidence only. No training or model inference
was rerun. This review independently recomputed the scores and paired comparisons
and checked dataset, cache, source and all six selected checkpoint hashes.

## Result

The learned hybrid achieved **512 correct selections out of 1,536 seed/case
evaluations (33.3333%)**. The separately trained pointer achieved **402/1,536
(26.171875%)**. Disabling Counts at inference changed **zero of 1,536 hybrid
outputs**. The native count table's direct contribution to exact selection is
therefore not demonstrated by this experiment. An effect during training remains
possible and requires a matched training control to isolate.

| Primary rank | Mode | Mean combined index | Exact accuracy | Correct by seed 11 /22 /33 |
|---:|---|---:|---:|---|
|1|Learned hybrid with actual native Counts|42.5369846884|33.3333%|135 /124 /253, each out of 512|
|2|Same hybrid weights, Counts disabled|42.3723180435|33.3333%|135 /124 /253|
|3|Pointer trained alone|32.2364811627|26.171875%|137 /107 /158|
|4|Original native Counts router/history|21.9160022022|0%|0/512; one frozen model|
|5|Pure native count-table path|0|0%|0/512; one frozen model|

Indices use the predeclared 50% macro exact accuracy and 50% normalized native
gold-token loss. The native uniform reference is 201,000 tokens. These indices
are not comparable to the earlier byte pilot. Native controls are not three
independent fits; their repeated comparison with neural seeds adds no new native
samples. The 1,536 neural evaluations reuse the same 512 test prompts across seeds.

Per-seed primary indices are:

|Mode|Seed11|Seed22|Seed33|
|---|---:|---:|---:|
|Hybrid|37.9593805514|34.8812660657|54.7703074481|
|Hybrid memory off|37.8164241006|34.7072606585|54.5932693713|
|Pointer alone|13.8694334898|33.4571820461|49.3828279523|

Seed11's standalone pointer has two more exact answers than its hybrid but much
worse gold loss; this explains their opposite ordering on the combined index.

## Paired evidence and controls

Against the separately trained pointer, the hybrid fixed 58 and broke 60 cases for
seed 11, fixed 46 and broke 29 for seed 22, and fixed 125 and broke 30 for seed 33. The
aggregate is 229 fixed versus 119 broken. The mean gain depends heavily on seed 33;
it is not a consistent gain in all three seeds. Against its own memory-off
ablation, every hybrid fixed 0, broke 0 and changed 0 outputs.

Reordering the four records preserved the hybrid prediction in only 661/1,536
paired evaluations (43.03%). Permuted-record correctness was 479/1,536 (31.18%).
Deleting the only correct-value occurrence gave 0/1,536 hybrid selections. That
last control does not establish abstention: it removes a pointer target and is
reported separately from the primary accuracy metric.

The hybrid's mean accuracy was 30.7292% on new values, 38.0208% on new wording,
34.1146% with 8 padding tokens and30.46875% with 32 padding tokens. These fail the
predeclared 90% new-value and 80% harder-stratum decision thresholds. Record order
is balanced, so an added descriptive comparison that always selected the first
record would score 128/512 (25%). That was not a trained primary baseline or a
uniform draw over every eligible prompt token.

## Additional uniform-prior diagnostic

Replacing the native Counts distribution by a uniform distribution while keeping
the trained pointer and each prompt's gate unchanged preserved all 1,536 outputs.
Its mean index was 42.8050698536 and its mean gold loss 8.4073167436 bits, compared
with 42.5369846884 and 8.5017729912 bits for the native hybrid. The native mixture's
small loss benefit over memory-off is consequently not specific to these count
statistics at inference.

This diagnostic is outside the primary matrix. Its design was written locally
while training was finishing; evaluation had started when its files were staged,
before the primary results were read. It is not claimed as a preregistered
primary comparison. There was no refit or changed checkpoint selection.

The algebra was checked independently for every saved case:

`p_uniform(y) = (1-g)*p_pointer(y) + g/201000`.

For all saved gates, `g < 1`, so adding the same uniform term cannot change the
pointer argmax. No target-only cache entry becomes a candidate. The maximum
reconstruction difference was 7.11e-15 bits for uniform loss and 5.86e-7 bits for
the native mixture, consistent with its saved float32 gates/log-sigmoids.

## Provenance and limits

All data-file, manifest, native-cache, evaluator/trainer and six selected
checkpoint hashes matched. Every selected model passed the declared **256-case
training-probe** fit gate, ranging from 95.703125% to 99.609375%; this is not a
measurement on all 1,024 training cases. Each model completed 4,096 updates and
131,072 sampled example presentations. Selected checkpoints differed and were
chosen using development results only. All six training completion records
preceded the original wall deadline. The original native router activated on
0/512 test prompts.

Each learned model has 78,402 parameters and a 323,281-byte selected checkpoint.
Native Counts stayed frozen at its identified 6.2B checkpoint while the pointer
received focused training. This is not an equal-training-budget architecture
comparison. The task selects one native token among all prompt positions, with
four familiar label words and wholly unseen value tokens. It does not test
multi-token generation, arbitrary new labels, stopping, broad chat or AGI.

The native mixture gate averaged 0.000238679 (about 0.02387% weight), with range
0.000001724 to0.003734451. Inference ablation and uniform replacement isolate
inference use; neither rules out a training-time gradient/regularization effect.
A matched uniform-prior-during-training control is needed before attributing the
separately trained hybrid's improvement specifically to Counts contents.

No token/private-key, personal-email or private absolute-path patterns were
found in the aggregate results, uniform diagnostic or frozen data artifacts.
This is a bounded text scan, not an exhaustive privacy proof. No deployment
claim follows from these results.
