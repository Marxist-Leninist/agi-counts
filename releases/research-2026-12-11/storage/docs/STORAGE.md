# Storage status and next experiments

## Verified public checkpoint

The 6.2B release is already public and ungated at [ScAGI/agi-counts-6200m](https://huggingface.co/ScAGI/agi-counts-6200m/tree/66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9). Its immutable [manifest](https://huggingface.co/ScAGI/agi-counts-6200m/resolve/66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9/manifest.json) identifies ordered download parts, exact sizes and SHA-256 hashes. The public metadata declares the FineWeb-Edu source revision and filtering recipe; a source declaration is not an independent audit of every document.

| Component | Bytes | Meaning |
| --- | ---: | --- |
| Uncompressed native table | 158,110,992,776 | Logical native checkpoint, recorded by the trainer. |
| Indexed compressed native table | 42,452,251,279 | Downloadable in 317 parts; supports inference without full unpacking. |
| Embedded native index and locator records | 617,903,856 | Already included in the compressed table; do not add it a second time. |
| Learned 4K router | 28,871,288 | Separate one-part artifact. |

The table stores 6.2 billion retained entries, giving **6.8471 compressed bytes per entry**, including its index. These are table entries, not neural parameters. Decimal GB uses 10^9 bytes; binary GiB uses 2^30 bytes. The table is approximately 42.452 GB or 39.537 GiB.

The native reader maps the index and decompresses blocks on demand. Download size, mapped address space, resident RAM, operating-system page cache, peak training workspace and provider storage billing are separate measurements.

## Compression evidence

The release includes a sanitized record in [`storage-evidence-2026-12-11.json`](../examples/storage-evidence-2026-12-11.json). These are previously recorded runs inspected while packaging this release; the large experiments were not rerun for packaging.

| Representation | Scope | Original bytes | Result bytes | Reduction |
| --- | --- | ---: | ---: | ---: |
| `CNTPFX01` prefix archive | Full 6.2B table | 42,452,251,279 | 34,866,161,793 | 17.87% |
| Native zstd level 6 | Separate 16,384-frame sample | 71,272,977 | 68,585,110 | 3.77% |
| `CNSLIM01` grouped compact archive | Same 16,384-frame sample | 71,272,977 | 46,419,392 | 34.87% |

The full prefix-archive record reports a byte-exact restoration matching the native model's SHA-256. Its complete public download was not verified for this release; the canonical public checkpoint remains the native indexed format.

The grouped compact experiment sampled 128 runs of 128 neighbouring frames, stratified across the source index. Restoring the compact sample reproduced the level-6 native sample's SHA-256; three corrupted inputs were rejected. The 34.87% reduction compares the compact sample with the original level-3 sample. Relative to the intervening level-6 native sample, the reduction is 32.32%.

`CNSLIM01` is an **offline archive**. The inspected implementation restores native bytes before normal inference, and exact reconstruction requires the recorded zstd version/profile. It is not evidence that serving the whole model now uses 34.87% less storage, RAM, bandwidth or time. A sample saving is not a full-model result.

## Development priorities

1. **Make the seekable prefix representation convenient to serve and verify.** Preserve independent blocks and test identical decoded rows, candidate scores and generated outputs. Measure random-read latency, cache misses and end-to-end completion time alongside file size before changing the default.
2. **Use stronger grouped compression for archival copies where restore cost is acceptable.** Include the decoder version and a complete restoration check. Benchmark restored-byte throughput and peak memory; a smaller archive can require more work before serving.
3. **Keep mirrors economical.** GitHub should hold source, metadata and pinned checkpoint links. Hugging Face should hold the large objects. Avoid transferring an identical 42 GB checkpoint into a second repository merely to call it a mirror.
4. **Measure temporary and historical copies.** A release archive, the active native file, training-sort output, rollback copy and old repository revisions can all consume storage. SHA-256 matches identify duplicate content; they do not prove that deleting a replica is appropriate or that a provider bills it twice.
5. **Test selective pruning and lossy value compression separately.** Such changes can alter rare-pattern recall and must be evaluated for quality. A four-bit count value is not a four-bit complete entry: token keys, offsets, index records and decoder metadata still exist.

The embedded index is about 1.46% of the compressed native table. Even eliminating it entirely would save only that fraction. Most of the opportunity is in representing keys/counts and avoiding unnecessary full copies, while preserving efficient reads.

## Scale forecasts

At the measured native bytes per entry, 12.4 billion entries would require approximately **84.905 GB for the compressed table alone**. This is a linear scenario, not a measured 12.4B release size. Key lengths, frequency distribution, pruning, codec settings and index structure can change the ratio. Router data, metadata, temporary fitting space, backups and replicas require additional space.

Storage comparisons should report the same held-out quality and training-data conditions. A smaller file that has discarded useful rows is a different quality/storage point; a lossless representation change can instead preserve exact model bytes or decoded rows.

## Read-only accounting tool

From the `storage` directory:

```bash
python3 tools/storage_report.py examples/counts-6200m-storage.json --forecast-entries 12400000000
python3 tools/storage_report.py /path/to/downloaded/manifest.json
```

The tool supports the public release's multipart manifest schema and a simple `files` inventory. It avoids double-counting a multipart parent plus its parts, rejects inconsistent part totals, reports per-component bytes, identifies same-hash content, and labels its scaling assumptions.

Pass two or more manifests to compare inventories and detect content repeated across releases:

```bash
python3 tools/storage_report.py first/manifest.json second/manifest.json
```

Hashes in a manifest are claims until the local files are checked. Explicit verification reads every listed file and can therefore read tens of gigabytes:

```bash
python3 tools/storage_report.py /path/to/manifest.json --verify-root /path/to/download-root
```

Verification rejects path traversal and reports missing, corrupted or unhashable entries. The tool never deletes, rewrites, downloads or deduplicates model files. It does not inspect tensor contents or infer model quality. Its duplicate estimate describes logical content, not guaranteed reclaimable disk space.

The aggregate example inventory represents reconstructed files. The original download manifest represents part files. Verify each against the corresponding directory layout.
