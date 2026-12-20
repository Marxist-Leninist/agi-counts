# Native Rattle block lookup

The live [100M Counts demo](https://zqx.lat/rattle-attention-lab/counts-100m-chat.html) uses the 128-row block decoder. It keeps the checkpoint, traversal order, learned opening distribution and sampling rule. Count updates are separate from this inference change.

## Paired timings

The 12 cases in benchmark.py exercise 8 through 256 output tokens. They include greedy decoding, seeded sampling and runs with and without the opening distribution. Each of four builds returned the same **1,256 IDs** on the pinned 100M table. The order of the binaries rotates with the test case. The combined speed index is 100 times the total IDs per second divided by the fastest result, conditional on ID equality. This is an inference comparison, not a quality score.

| Rank | Rattle build | Index | Aggregate tokens/s | Median for 256 tokens |
| --- | --- | ---: | ---: | ---: |
| 1 | Block lookup, whole-program O3 | 100.00 | 902.4 | 0.266 s |
| 2 | Block lookup, baseline | 35.12 | 317.0 | 0.728 s |
| 3 | Positional reads, whole-program O3 | 7.95 | 71.7 | 3.835 s |
| 4 | Previous deployed positional reads | 5.72 | 51.6 | 4.952 s |

The aggregate ratio is 17.47×. The median 256-token ratio is 18.59× across three cases. Native timing includes process launch, directory and prior loading, sampling and collection of stdout. Tokenization and network time are outside that interval. These are short measurements on a shared host with a resident checkpoint. The previous production binary is labelled deployed in comparison.json. The new release is block_O3. Paths and compiler settings can change reference binary hashes. A rebuild of the new release matched its recorded SHA-256 exactly.

Three separate loopback HTTP requests for “hi” with seed 77 returned the same 256 IDs in 0.209, 0.370 and 0.352 seconds. The server rejected 7 and 257. The UI measures elapsed time on the user's device from submit to processing the complete reply, including network time. It counts the full raw output even when a role marker ends the main display early.

## How it works

Each sorted bucket has a directory of its last key per 128 rows, using 6,251,032 bytes for the 100M model. Binary search in memory identifies the earliest possible block. A positional read includes the preceding row when needed to check that no candidate was skipped. A miss past the directory end is checked against the actual last row. A block is scanned until the exclusive upper bound or the bucket end. The implementation rejects inconsistent bounds and retries interrupted and short reads. The trusted checkpoint, index and derived directory must be validated before use.

One traced single-token probe issued 4,953 positional reads in the former decoder and 256 in the new one. A block read can transfer more bytes. The results do not imply less total I/O or a universal timing bound. Search is still logarithmic in bucket size. There is no change to the mathematical sampling distribution on well-formed inputs.

The [checked Rattle and AnTT helpers](proof/README.md) cover order comparisons, guarded offsets and a conditional complete-read bound. They use core contracts. The native executable uses --unproved. Its equivalence on the sampled cases is empirical. Test fixtures additionally check 144 comparisons around block boundaries and reject five malformed directories. No result demonstrates better conversation quality.

## Reproduction

Set RATTLE_BIN and RATTLE_SRC to the matching compiler and Rattle source root. Use Linux x86-64, Python 3.11+ and tokenizers. Run from this directory with the checkpoint and its original index, a matching tokenizer and a learned opening file prepared by ../reply_prior.py. The ./counts binary has the same arguments as ../decoder.rt and requires INDEX.blocks beside INDEX. Use fresh output paths and verify the original index, tokenizer, checkpoint and opening hashes first. comparison.json and the parent release README record their hashes.

```sh
bash build.sh --comparison
python3 -B test_blocks.py ./positional-baseline ./counts
python3 fences.py "$MODEL" "$INDEX" "$INDEX.blocks"
python3 benchmark.py "$MODEL" "$INDEX" "$PRIOR" "$TOKENIZER" ./positional-baseline ./positional-O3 ./block-baseline ./counts
```

The benchmark writes comparison.json. Run in a disposable checkout to retain the original receipt. No weights, directory keys, private prompts or credentials are included.
