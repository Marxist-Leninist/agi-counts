# AGI Counts: generalisation research release

AGI Counts explores fast count-based language-model fitting, reusable memory and learned routing. The long-term objective is broad, reliable general intelligence. This release makes the existing 6.2B model easier to run and makes the next generalisation experiments reproducible.

**[Public project](https://github.com/Marxist-Leninist/agi-counts) · [6.2B checkpoint](https://huggingface.co/ScAGI/agi-counts-6200m) · [Playground](https://zqx.lat/agi-counts-100m/?model=6200m&decoder=discount32)**

## What is included

| Component | Start here |
| --- | --- |
| Verified public 6.2B checkpoint, identities and resumable download | [CHECKPOINTS.md](CHECKPOINTS.md) |
| Native inference directly from the compressed table | [runtime6200/README.md](runtime6200/README.md) |
| Frozen tests for new values, wording, binding, composition and retention | [generalization/README.md](generalization/README.md) |
| Completed three-seed neural/count-reference ablation pilot | [docs/REFERENCE_PILOT.md](docs/REFERENCE_PILOT.md) |
| Exact-replay boundary, archived checkpoint evidence and locally rerun memory controls | [cliff/README.md](cliff/README.md) |
| Storage accounting, duplicate detection and measured compression evidence | [storage/docs/STORAGE.md](storage/docs/STORAGE.md) |
| Historical evidence and its scope | [docs/RESEARCH_STATUS.md](docs/RESEARCH_STATUS.md) |
| Development plan and decision points | [docs/TWO_YEAR_PLAN.md](docs/TWO_YEAR_PLAN.md) |

## Run the model

The large checkpoint is stored once on Hugging Face, pinned to revision `66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9`. The count table and router total approximately 42.48 decimal GB. GitHub holds the source and small evidence files.

```bash
python3 tools/checkpoint.py list
python3 tools/checkpoint.py fetch --output /path/to/counts-6200m
```

Then follow the [runtime build instructions](runtime6200/README.md). The reader uses the indexed compressed model in place. It does not need to create the 158.11 GB unpacked table. The local server exposes text generation; the research checkpoint is not a standard Transformers `AutoModel` package.

For a much smaller historical demonstration, see [the Tiny Shakespeare reference release](../attention-2026-12-03/README.md). Its checkpoint, tokenizer, data and scores differ from the modern 6.2B release.

## Generalisation experiments

The next objective is to learn an operation that survives new values, new wording and combinations absent from training. Exact replay, in-context recall, persistent updates, answer generation and teacher-forced prediction are measured separately.

The new evaluator supplies one combined ranking:

`50 × macro task accuracy + 50 × clip(1 − gold bits per UTF-8 byte / 8, 0, 1)`

It retains the component scores. The fixed eight-bit uniform-byte reference belongs to this new protocol; its numbers are not directly interchangeable with earlier token-loss indices. Storage and time are reported beside quality, including the measured scope of end-to-end timing.

Required controls include the actual Counts model alone, the learned component alone, their combination, the same learned checkpoint with memory removed, a context-removal control, simple Markov models and a suitably trained Transformer. Equal-data and equal-resource comparisons are separate experiments.

The included small GRU/count-cache pilot is a **new reference experiment**. Its generic count component is labelled `count_memory_reference`; it is not substituted for the production Counts model. It uses random neural initialization, development-only interpolation selection and three seeds. It is intended to expose failures and validate the experiment, and cannot establish an architecture-wide winner.

The first completed reference pilot scored **0/88 exact answers in every configuration**. Development selected zero count-memory weight at every checkpoint; the selected hybrid equalled the neural-only model. Its complete results, exact executed source and costs are [published here](docs/REFERENCE_PILOT.md). This failure is retained as a baseline for the next experiment.

## The seven-to-eight-token recall boundary

The supplied 6.2B replay archive reports **64/64 at seven shared tokens and 1/64 at eight** with a weighted count overlay. An added full-history exact-memory layer records **896/896 replays** across 14 gap conditions. These are archived checkpoint results; this release did not rerun the large model. Local source checks reproduce the key collisions and test conflicting bindings, unknown records and changed wording.

The added memory is a programmed exact-match mechanism. Strict mode supplies no vote for any of the 512 paraphrase cases; that is a memory-abstention result, not a measured whole-decoder accuracy. An exploratory gap mode also casts unwanted votes, so it is not an established generalisation fix. This release publishes the source, exact templates, receipts and limits as research evidence. See [the detailed boundary report](cliff/docs/LOOKUP_BOUNDARY.md).

## Why the fast fitting deserves investigation

The earlier implementation fits count tables in a single pass over its input, with multiple suffix updates per byte. The published historical studies contain real advantages over their simple fixed-order and hard-backoff controls. The one-demonstration studies also show a sharp distinction between exact reuse and transfer to paraphrased or new-rule cases. See the [evidence review](docs/RESEARCH_STATUS.md) for the exact splits, scores and limitations.

The research programme preserves that fast acquisition while investigating shared representations, context selection, entity binding, reusable operations and storage cost. Better retrieval and less storage are useful outcomes even before broad instruction following improves.

## Reproduce the small checks

The downloader, storage tool and generalisation contract have dependency-free tests:

```bash
python3 -m unittest discover -s tests -v
python3 -m unittest discover -s storage/tests -v
python3 -m unittest discover -s generalization/tests -v
```

Runtime reader tests require `runtime6200/requirements.txt`; the neural pilot additionally requires PyTorch. Compiler checks and synthetic reader checks establish software behaviour, not model intelligence. Source identities are recorded in `runtime6200/SOURCE_HASHES.json` and [the release inventory](SOURCE_INVENTORY.json).

## Project structure

Public source and completed, reviewed evidence live in this repository. Private working runs and operational receipts live in the owner's separate private development repository. A public code snapshot is mirrored into the Hugging Face checkpoint repository with its GitHub commit identity. Future releases should preserve that link without duplicating large checkpoint objects.

Contributions should include reproducible commands, data/checkpoint identity, a stated training budget, generated-answer scores, prediction loss and relevant ablations. Please keep development and test selection separate, preserve failed comparisons and avoid attributing a controller's result to the underlying count table without testing the contribution.
