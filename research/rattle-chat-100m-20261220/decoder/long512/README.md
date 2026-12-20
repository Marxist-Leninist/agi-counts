# 100M Counts · native decoding through 512 tokens

The [SG chat page](https://zqx.lat/rattle-attention-lab/counts-100m-chat.html) uses the [short decoder](../checked-block/) for 8–256 tokens and the long decoder here for 257–512. Both search the same 128-row block directory and use the [same checked helpers](../checked-block/proof/fence/) for read lengths, byte offsets and admission. The optional opening prior is unchanged. Native Rattle handles all lookup and sampling.

## Results on the production checkpoint

The [paired run](paired.json) alternated the previous and current implementations over 13 requests of 8–512 tokens. All 3,273 sampled IDs matched. The checkpoint and seeds were held fixed. For each implementation, aggregate throughput is total IDs divided by the sum of the native request durations. The combined speed index is 100 times that throughput divided by the fastest throughput, after requiring exact token agreement.

| Rank | Implementation | Index | Native tokens/s | Median 256 | Median 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | 128-row blocks with whole-program optimisation | 100.00 | 889.4 | 0.244 s | 0.518 s |
| 2 | Earlier short and long decoders | 8.24 | 73.3 | 4.973 s | 5.500 s |

The [Rattle arithmetic check](timing/) confirms a 12.13× aggregate improvement in this run. It includes both compiler and algorithm changes. The comparison times launch through complete stdout collection and excludes tokenization, HTTP and the browser. There were three cases at each of the two reported lengths on a shared CPU host with resident weights. These timings do not predict tail latency.

An additional [five-case test](long-checks.json) compared all 2,177 long outputs by token ID and checked the first 256 IDs of each against the short decoder. Some prompts overlap with the paired run. Do not add the counts together. The [loopback HTTP checks](loopback.json) returned 512 IDs in 0.444, 0.406 and 0.367 seconds for the same message and seed. The long worker rejected 7 and 513, and its 257- and 512-token replies began with the exact short reply.

The [block lookup proofs](../block128/proof/) and [integrated helpers](../checked-block/proof/fence/) have specific preconditions. The full decoder and Linux I/O remain outside the proof. The native build uses --unproved. Wall-clock speed and agreement on these examples are measured. Matching the previous outputs preserves the existing limits on relevance and generalisation.

## Reproduction

Set RATTLE_BIN and RATTLE_SRC as described in the [block build instructions](../block128/). Use bash build.sh on a compatible Linux x86-64 host with the same Rattle toolchain. Use the original bucket directory, the derived buckets.idx.blocks and reply-start-prior.bin. For compatibility with the existing long worker, the final optional argument is the old fence-index.bin. The worker checks its hash on startup and the decoder checks the header. Search always uses buckets.idx.blocks. No model data is in this directory.

To reproduce the comparisons in a disposable working directory, supply the paths of the reference binaries and tokenizer. The two historical workers are identified by SHA-256 in paired.json. Ensure the directory contains the four named data files and compare those digests with the pinned release receipts.

```sh
python3 paired.py "$MODEL" "$TOKENIZER" "$OLD_SHORT" "$NEW_SHORT" "$OLD_LONG" ./block512
python3 compare_long.py "$MODEL" "$TOKENIZER" "$OLD_LONG" "$NEW_SHORT" ./block512
python3 -B ../block128/test_blocks.py "$NEW_SHORT" ./block512
```
