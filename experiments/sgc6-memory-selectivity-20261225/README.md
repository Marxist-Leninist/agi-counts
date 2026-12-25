# SGC6 memory admission and injection ablation (independent, 2026-12-25)

**Not deployable.** The narrow deterministic prototype passes a structured synthetic panel but fails a separate harder challenge. This is not a learned improvement, general language understanding, or a proposed live repair.

Exact SGC6 engine source from release 766f801b57da80f26437ec191208198c50569e15, fixed app 4b14b59f3bfc1d60fa4337683511c72a90817ec6, actual HF Q4/tokenizer pin 04b414908a8b440df5a4731bec312b587406d50e. See preceding independent transfer source for exact assets. No weights changed, no TEST calibration, no symbolic/closed-form route. Existing earlier frozen panel unmodified.

## Evidence-admission results
The original matcher combines current/previous user text; the exact stale previous-turn score 26.83 and threshold inversion (valid paraphrase11.78 vs wrong entity24.95, wrong relation17.41, exclusion34.00) reproduced on actual engine with real tokenizer. Equal orange/purple conflict scores35.26 and0.5/0.5 weights select older first. Independent synthetic fixtures 12 regressions, 30 DEV, 90 TEST (42 known/48 unknown) frozen before evaluation together with deterministic source. No fit. The six TEST entity groups are distinct from DEV, with held-out phrase variants and deliberately unseen relation phrases. This is not natural language corpus evaluation.

| Actual selector on TEST | Correct fact ID /42 | Wrong known | Known abstain | False admission /48 unknown | Wrong support in mix /90 |
|---|---:|---:|---:|---:|---:|
| Original previous+current |30|12|0|48|84|
| Current only |24|13|5|37|68|
| Explicit narrow policy |36|0|6|0|0|

The policy uses bounded canonical aliases, all entity words, explicit singular reference in the previous turn only, explicit correction marker, history before first explicit correction, and abstains on conflicting values. Independent labels are an exact synthetic construction oracle, never supplied to policy or generator. The unsupported six known questions use unseen relation aliases. The policy is not safe for unstructured ordinary utterances: the unchanged separate nine-example challenge scored **1/9**, with four false admissions (nested entity, temporal predicate, quoted metalinguistic reference, negation), one wrong known admission after an implicit correction, and three known abstentions. Preserve this negative. No use of a simple score threshold can correct the demonstrated inversions.

## Actual Q4 generation ablation
Pre-frozen eight-example TEST subset, five known/three unknown. Same released CountRes weights, real tokenizer, fixed base distribution alphaCond=.16/alphaGlob=.80/alphaUni=.04/gammaPpmi=1.15, same prompt cap180 and output cap84, same greedy/EOS/repetition logic. Text injection changes actual prompt lengths by design; no timing equivalence claim. The selected single actual episode's native matcher score and token IDs are used, not the gold. Stock coupled route separately uses its original dynamic base mixture, text, episodic sparse and extra boost.

| Arm | Known strict /5 | Known loose /5 | Clean unknown /3 | Unsupported text inserts /8 | Unsupported sparse mixes /8 |
|---|---:|---:|---:|---:|---:|
| None |0|0|0|0|0|
| Text |0|1|0|0|0|
| Sparse |0|0|0|0|0|
| Both |0|3|0|0|0|
| Both + 0.90 extra boost |0|4|0|0|0|
| Stock coupled |0|4|0|4|7|

All four no-admission examples (three unknown and one known unseen alias) have identical generated token IDs across all five fixed-mixture arms including ordinary chat. Stock coupled changed the ordinary-chat generation. Only narrow invariance is established. Clean admission denial is not clean generated abstention: ALL six arms score zero for strict answer or clean unknown. Loose is answer-containing without uncertainty, not semantic correctness. No promotion. Next: learn/evaluate on actual licensed natural evidence with relation contrast and explicit unknowns, separate update/history from extraction, no tuning this panel or hiding structured routing.

## Reproduce
Use earlier source-only independent SGC6 transfer experiment https://github.com/Marxist-Leninist/agi-counts/tree/59e3d27c1682bb04b8138fc231886bec0287ce80/experiments/sgc6-independent-transfer-20261225 and exact asset setup in its README (both parent levels including original gate.js and verify.py scorer definitions). Place fixed app file (SHA22d8ec1771666318a22a3856b5f198786ba7a46bfca46ddebff765d1a0204457) from 4b14b59f3bfc1d60fa4337683511c72a90817ec6 in compatibility/sgc6_app.js under the SGC6 scratch directory. Place this source in child selective-memory. Run node freeze.js then node evaluate.js, node adversarial.js, and timeout 240s nice -n19 taskset -c <available-core> node --max-old-space-size=256 ablation.js. Run python verify.py to independently re-score all local audits. This publication includes source and aggregate receipts only, no private local rows, generated text, fixture JSON or weights; synthetic fixtures are reproducible from source. Independent Python checked 132 selector rows, 48 generation rows and 9 adversarial rows, no additional generation. No live edits, new GPU rentals, or paid resources.
