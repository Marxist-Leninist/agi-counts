# Two-year research plan

Planning date: 11 December 2026. Horizon: December 2026–December 2028. These are review periods, not promises that a capability will appear by a date.

## Research question

Can a Counts system learn reusable operations and relationships from limited experience, retain them efficiently, and apply them to new wording, values and combinations?

The research commitment is to answering that question through sustained experiments. The mechanism can change as evidence accumulates. The current [research status](RESEARCH_STATUS.md) supports one-pass count fitting and some immediate exact-instance reuse; transfer and reliable task completion remain open. Two years provides room for several rounds of diagnosis, redesign and replication. Generalization should produce intermediate evidence throughout that period.

## Three coordinated tracks

| Track | Work | Main question |
|---|---|---|
| Non-neural Counts | Smoothed and structured counts, shared discrete features, variable binding, hierarchical context, online updates and retrieval | Can shared structure support transfer without a neural component? |
| Counts with learned components | Learned task/context routing, span selection, instruction training and stopping, with a separately measurable count memory | Does a small learned component make useful count information accessible on new tasks? |
| Efficient storage and serving | Direct access to compressed blocks, compact keys/offsets/counts, bounded caches and measured lossy variants | How much quality and response performance can be retained per byte and per unit cost? |

The pure and hybrid tracks use the same held-out task definitions. The count core, retrieval, hand-written routines and learned modules remain individually switchable for causal comparisons. A combined system is a valid product; its component contributions need separate measurements.

## Phase 1: establish the generalization tests

**December 2026–February 2027.** Complete the current learned pilot before selecting a new winner. Preserve source, checkpoints, data identities, decoder settings and raw completed results. Maintain development data for selection and a separate sealed test for reporting; repeated inspection turns a test into development evidence.

Build controlled task families that isolate distinct abilities:

- **Immediate learning:** apply one demonstration once, with an unchanged-checkpoint control. Report persistent updates separately from temporary in-context retrieval.
- **Copy and binding:** unseen random strings, unfamiliar names, multiple competing values, distractors and queries that change which value is requested.
- **Paraphrase:** withhold wording families, not merely individual prompts with familiar templates.
- **Composition:** train the component operations while holding out selected combinations and operation orderings.
- **Rule transfer:** show a demonstration, then change the input so copying its answer cannot solve the query.
- **Length transfer:** test longer strings, longer dependency distances and more steps than training contained.
- **Multi-turn revision and stopping:** change a fact or instruction, then require a correctly bounded answer.

Use controls with identical recent suffixes but different earlier facts. Change the relevant fact and check whether the answer changes appropriately; replace irrelevant context and check whether it stays stable. These tests distinguish useful access to context from merely accepting a large context window.

**Review evidence:** completed results, leakage controls, representative failures and the first ablation showing which mechanism caused any gain. A successful exact copy test alone does not satisfy the rule-transfer milestone.

## Phase 2: learn reusable structure

**March–June 2027.** Compare non-neural feature sharing with the learned routing/representation track at small enough scales for repeated controlled experiments. Candidate mechanisms include reusable task representations, named variable bindings, structured retrieval keys and multi-step state updates. These are hypotheses to test, not claimed implemented capabilities.

Required ablations are Counts alone, the learned module alone, the combined system, and the combined system with relevant memory removed or shuffled. Evaluate learned computation separately from supplied arithmetic or other executable helpers. If a helper produces the answer, retain that attribution in the result record.

Select on development results, then replicate promising changes across independent splits and, where training is stochastic, multiple matched seeds. Inspect component curves so that a gain in token loss cannot hide a regression in task completion.

**Review evidence:** improvement on unfamiliar wording or held-out combinations, retained gains on the original tasks, and a demonstrated contribution from each component being claimed. Revise a mechanism that fails this test; retain useful infrastructure and negative results.

## Phase 3: measure scaling and storage together

**July–December 2027.** Sweep data, retained entries and learned capacity independently. Test whether gains follow more data, better representation, larger memory, or some combination. Choose capacity and compression on development data rather than declaring a universal entries-per-token ratio from one corpus. The earlier scaling report found that its local 1:1 heuristic did not transfer reliably to an independent corpus. [Historical scaling evidence][S]

Keep two comparison regimes separate:

1. **Same data exposure:** match training material and report each method's full processing cost.
2. **Same resource allowance:** match hardware and measured CPU/GPU time; report the data each learner actually processes.

For each model record input tokens, unique data, repeat exposures, retained entries, learned parameters, serialized bytes, peak resident memory, measured accelerator memory where applicable, fit time and inference costs. Neural FLOPs and logical count updates have different units. Table entries and neural parameters should be compared through resources and measured performance rather than equal numeric labels.

Storage experiments proceed from a reproducible reference:

- Test lossless block coding, sorted-key deltas and compact index/count encodings with exact round trips and identical predictions.
- Measure cold loading, warm serving, cache growth, disk reads, time to first token and complete response time.
- Test lower precision, pruning and other lossy variants with task and loss deltas; record the original model and compression configuration.
- Benchmark direct compressed inference so the advertised storage saving does not require a much larger serving expansion.

**Review evidence:** quality/cost curves across several scales and corpora, plus a complete serving measurement. A tiny smoke run establishes that the pipeline works; architecture conclusions require sustained matched runs.

## Phase 4: expand from a demonstrated advantage

**January–December 2028.** Extend the strongest mechanisms to broader dialogue, knowledge revision and agent tasks, with unfamiliar task families reserved for evaluation. Continue the pure and hybrid comparison wherever it answers an unresolved question. Measure retention after successive updates and the cost of adding, correcting and removing information.

Publish coherent releases containing source, reproducible commands, data provenance, dependency versions, model/checkpoint hashes, scoring definitions and completed results. Preserve failures and superseded methods so progress can be assessed. Public examples should be separate from sealed evaluation items.

**Review evidence:** repeated improvements on new task families and a defensible practical advantage, such as rapid updates, useful memory, lower training cost or efficient serving. The evidence determines the scope of the claim.

## A single ranking with visible components

Every experiment publishes one combined index, sorted best to worst, alongside its raw components. Freeze the formula before the final test. Historical studies retain their original formulas; indices from different studies are not interchangeable.

For continuity, the current chat pilot uses:

`index = 0.5 × chat_accuracy_percent + 0.5 × clip(100 × (unigram_loss − model_loss) / unigram_loss, 0, 100)`

Use exactly the loss units, unigram reference, chat items and generation protocol fixed for that pilot. Report chat accuracy, loss, cutoff/abstention rates and resource use beside the index. A generalization claim additionally requires improvement in the relevant held-out task component; token-loss gains alone cannot satisfy it.

For broader suites, pre-register family weights and normalisation before evaluation. Include strong controls and compare the combined index with each component winner. Rank resources separately or incorporate them only through an explicitly defined, predeclared formula. Avoid choosing weights after seeing which method wins.

## What would change the research direction?

Continue a mechanism when gains survive fresh tasks, controls and resource accounting. Redesign it when additional scale repeatedly improves familiar continuation but fails transfer. Retain a useful memory or update system even if another component supplies task abstraction. The programme succeeds scientifically by establishing which mechanisms work, where they work, and what resources they need; broader capability claims require broader evidence.

[S]: https://github.com/Marxist-Leninist/agi-counts/blob/9d17f3a52d4a458b051582289467056d4abd6abc/releases/counts-scaling-2026-12-04/README.md
