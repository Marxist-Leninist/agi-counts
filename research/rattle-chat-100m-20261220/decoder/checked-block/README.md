# Rattle Counts decoder: checked block-index release

## Result

On 20 December 2026 at 04:21:07 GMT, the checked-helper block-index decoder was installed in the existing 100M Counts service on GETH. Its native binary SHA-256 is `b302b41ccf8c3aa0102b90381c9737b4c44bea4ee3668a33e786c540d12b802c`. The service PID remained 4077347; no process restart or checkpoint reload was performed. A verified predecessor binary remains available for rollback.

The live 256-token HTTP request took 0.325775888 seconds from request submission through complete JSON response. All 256 token IDs matched the recorded native reference. This timing includes HTTP on the server loopback interface, prompt tokenization, native process startup, generation and response collection. It excludes a user's internet connection and browser rendering, so it is not labelled browser button-to-done latency.

The current page is [100M Counts chat](https://zqx.lat/rattle-attention-lab/counts-100m-chat.html). It supports up to 256 output tokens and displays exact decoded text and token IDs. The page source was already present in both existing Counts repositories when checked; this release adds the checked decoder source and evidence.

## Comparison

| Rank | Decoder | Combined index | Median 256 tokens | Tokens/s | State |
|---:|---|---:|---:|---:|---|
|1|Checked block index, optimized|100.00|0.3083 s|830.4|deployed|
|2|Record cache candidate|77.27|3.5334 s|72.5|comparison only|
|3|Earlier positional decoder|76.68|4.8524 s|52.8|previous baseline|

The selected decoder was approximately 15.74 times faster than the earlier positional build in these measurements. The original record-cache experiment improved its matched baseline by 1.373 times, but the block-index implementation was substantially faster and became the selected release. The cache candidate was not put into service.

The combined deployment index uses equal 25% weights for serialized inference storage, measured inference throughput, unchanged training work, and exact-output preservation. The final two terms are tied invariants for this inference-only change, not invented new training-speed or blind-chat scores. Storage includes the checkpoint, lookup directories, opening prior and binary. Each speed/storage term is normalized to the best measured candidate and the final score to 100. `ranking.json` contains the formula inputs. This is a decoder engineering index, not an intelligence score; it does not claim better answers.

All native timings include process startup through complete stdout collection. The two comparisons used the same GETH host, CPU 15 affinity, checkpoint, templates, prompts, seeds and 256-token limit, but were separate interleaved rounds. There are 8 timed 256-token runs per candidate. No hard wall-clock bound or general hardware speed guarantee is claimed.

The earlier positional and cache builds used baseline compiler mode. The selected block build also uses optimization and whole-program compilation, so the overall speedup includes both implementation and compiler settings.

The checked and unmodified optimized block implementations measured 0.3082915525 s and 0.3197143795 s respectively. Their timing ranges overlap; the approximately 3.7% difference is treated as measurement variation, not a new speedup claim from adding proofs.

## Implementation

The retained model has 100,000,000 count entries in 1,200,000,028 bytes. The public checkpoint hash is `85cfe9de9897490157c2daf6a051649d4fca932103207be9fe2cc0f609ff7316`.

The sparse directory stores the last key of each block of at most 128 rows. Lookup searches this directory in memory, reads a contiguous block and an optional preceding guard row, then searches/enumerates the block in memory. Bucket order, backoff, counts, opening prior and sampling order stay the same. The sidecar is 6,251,032 bytes, about 0.52% of checkpoint size. Its SHA-256 is `124ec2f2ae9228f46a1458a80d465509cb16de101316365b655d6ccaa09d6bd8`.

A parallel SG worker supplied the original block-index optimization. This continuation independently checked it, integrated actual proof-checked helper bodies, compared the candidate against the live and rebuilt controls, and deployed the checked integration. The predecessor source is included for an exact reviewable diff.

## What Rattle checked

The deployed source directly imports three helper functions from `proof/fence/fence_helpers.rt`:

* `guarded_window`: computes the exact start, row count and byte count; proves a nonempty window of at most 128 rows plus an optional guard, at most 1,548 bytes, and an end within the supplied bucket boundary.
* `record_byte_offset`: computes exactly 28 + 12 × starting row and proves the admitted read fits the 100M-row payload.
* `window_admitted`: exactly implements the preceding-key and last-key conditions that bracket the search.

The helper MIR theorem and typing check both passed. Six deliberately broken variants were rejected: 129 row cap, missing guard subtraction, missing guard bytes, one-byte offset error, accepting an equal preceding key, and reversing the final-key condition. An exact integration check permits only the reviewed substitutions in the peer source. Source SHA-256 is `7b03e95502ba55ac50c8357161cf2fe161004b2a5781b9eb5fca71aa08eacad6`; helper SHA-256 is `09e57723cf5e83a8ff449e629d72e614c2d42ee508a8c22ab369b3b2aef337e4`.

The earlier cache experiment also has four checked helpers and five rejected mutations. Those receipts are retained as experiment evidence, not as the active implementation.

These are component proofs under explicit preconditions. The complete caller/search loop, array invariants, checkpoint immutability, filesystem/kernel, compiler and machine-code correspondence are outside the theorem. Existing fingerprint-matched core contracts and checked logic were reused; the entire core theorem was not rebuilt. Accordingly the whole native application still builds with `--unproved`. A native build note is included; no full-executable proof label has been applied.

## Independent validation

A separate scanner checked all 100,000,000 checkpoint rows and all 781,374 fences across 256 buckets. It verified strict key order, bucket membership, key domain, count cutoff, exact block-end fence keys, full checkpoint SHA-256, and all immutable-memfd seals. The live PID, index and sidecar identities were unchanged through the scan. It used 1,607 bounded reads, at most 786,432 bytes each, and took 8.247 seconds.

An independent fixture oracle covered 36 sequences and 3,528 generated token IDs per binary, including greedy/several fixed seeds, opening-prior on/off, backoff and a table larger than the cache. Eight malformed inputs were rejected by each tested binary. The same checks passed for the original block implementation and the checked integration. Real-checkpoint comparisons covered multiple prompts, seeds and lengths, with all token IDs matching.

The separate predecessor experiment had 144 boundary comparisons and 5 corrupted-directory cases; this report's own claims are backed by the included full scan, oracle and live receipts. Token equality preserves outputs on the tested cases. It does not show that the model answers questions more intelligently. The raw continuation still needs separate conversational-quality research.

## Reproduction and deployment

`build.py` requires the pinned Rattle compiler SHA-256 `31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a` and the recorded library sources. The selected build uses `-O3 --whole-program --threads 1`, with the actual checked helper crate linked. The build receipts and library fingerprints identify the inputs. Core source is matched to the proof's dependency snapshot.

`verify_decoder.py` constructs its own small fixture and oracle. `benchmark_blocks.py` is an SG-specific live benchmark requiring the existing sealed checkpoint and tokenizer. The proof verifier requires the fingerprint-matched Rattle logic/core artifacts and reuse receipt; see its README. The large model, tokenizer files, compiler and full Rattle dependency tree are external dependencies, not included or uploaded to GitHub.

`deploy_checked_decoder.py` checks predecessor and candidate hashes, saves and verifies a rollback copy, atomically replaces only the native binary, then checks full 256-token output parity and service health. A failed post-replacement check restores the predecessor only if the candidate is still the current binary, preserving concurrent changes. The deployment script received an independent review; the swap, sync and first receipt write are inside its rollback-protected block.

## Separate training status

At 04:21:34 GMT, the i5's separate 13B run had counted and sorted all 13 billion input tokens into 204 shards and was still performing its final native merge. Its completed native-verification receipt did not yet exist. This release does not describe that checkpoint as finished.

The next larger Rattle target remains 200 million stored entries with 300 million synthetic dialogue content tokens, excluding formatting. A separate local candidate package was prepared and reviewed, with 14 tests passing, but remains disabled and was not installed or launched. Another SG agent reported an existing `train200` feeder; its exact live process/output had not been independently located at the time of this report. Targeted process checks and a request for the exact host/path were made. No duplicate teacher or trainer was started. The optional staged package's exclusion of older corpus shards is an experiment choice, not a user requirement; overlap with the prior 100M corpus is allowed for a larger fresh run.

## Artifact policy

This package contains source, selected native binary, proofs, verification scripts and receipts. It contains no checkpoint weights, API credentials or private conversation data. Timed prompts are synthetic examples written for the benchmark. The incomplete initial benchmark using escaped newlines was explicitly discarded before the accepted template-matched runs; none of its timings contribute to the comparison.
