# Counts lookup boundary research

This bundle contains an archival 6.2B checkpoint experiment, its exact source/data subset, an additional exact-memory implementation, and small local checks. Start with [the findings and limits](docs/LOOKUP_BOUNDARY.md). Historical checkpoint scores and locally rerun memory checks are labelled separately.

## Fast checks: no model download

Python 3.10 or newer is sufficient; these checks use only the standard library.

```bash
python3 -m unittest test_history_controls test_window_cliff -v
(cd recorded && python3 test_history.py)
python3 summarize_replay.py
```

`test_history_controls.py` validates original source/data hashes, the ordered input hash, real-token suffix collisions, all 64 conflicting contexts, 256 unknown-record cases, 512 paraphrase cases, changed bindings, record order, serialization, the off switch and full-context fallback. It does not run model inference. The deterministic tokenizer fixture was regenerated with `o200k_base` from archived synthetic records and templates. It contains no private corpus text.

`window_cliff.py` is a separate suffix-counter demonstration. It uses synthetic integer tokens, trains and replays the same records, and has no checkpoint or neural component:

```bash
python3 window_cliff.py --records 64 --max-order 8 --max-shared 12 --dataset-output replay-cases.jsonl
```

## Optional checkpoint rerun

The public checkpoint is [ScAGI/agi-counts-6200m](https://huggingface.co/ScAGI/agi-counts-6200m/tree/66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9), pinned at revision `66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9`. Use the release's checkpoint fetcher to reconstruct and verify `counts-6200m.cntflat.zst` and `counts-6200m-4k.joint`. The indexed compressed table can be read directly, without full-table decompression.

The release's sibling `runtime6200/` directory supplies the native Python runtime, C++ reader and required headers. The two files in `vendor/` are the exact archived Plus decoder and selected profile, recovered by hash. Adjust paths explicitly if your checkout layout differs.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install tiktoken zstandard
mkdir -p work/vendor work/run
cp vendor/discount_plus.py vendor/profile.json work/vendor/
cp ../runtime6200/inference6200/runtime6200.py ../runtime6200/inference6200/exact_short.py work/vendor/
g++ -O3 -std=c++17 ../runtime6200/inference6200/causal6200.cc -o work/vendor/causal6200
cp recorded/*.py recorded/*.json work/run/
export COUNTS_VENDOR="$(pwd)/work/vendor"
export COUNTS_ROOT="/absolute/path/to/verified-checkpoint"
export COUNTS_PYTHON="$(pwd)/.venv/bin/python"
cd work/run
"$COUNTS_PYTHON" one_shot.py
"$COUNTS_PYTHON" distance.py
"$COUNTS_PYTHON" test_on_counts.py
"$COUNTS_PYTHON" partial.py
```

These commands write new measurements into `work/run/`, preserving archived receipts. `o200k_base` must be available to tiktoken; first use may download the tokenizer. This rerun reads a large checkpoint and needs appropriate disk space and memory. It was not run during this review. The original environment used Python 3.12. Binary hashes may differ with another compiler; the original binary hash is retained for provenance, not imposed as a cross-platform build requirement.

The original scripts evaluate first-token prediction using Discount 32 Plus. They do not test free-generation stopping. No live deployment, checkpoint update, private chat pilot or training job is included.

## Files and origin

- `recorded/`: byte-identical completed source and receipts selected from the original ZIP. `native.json` holds synthetic prompts, token IDs, targets and raw predictions for the original five-template study.
- `vendor/`: recovered Plus decoder and selected profile. Shared native runtime sources are reused from `runtime6200/`.
- `fixtures/`: compressed regenerated tokenization for dependency-free controls.
- `SOURCE_MANIFEST.json`: archive/source/vendor/fixture hashes and provenance.
- `local-audit.json`: reproducible local audit summary and one combined ranking for the archived 896-replay experiment.

The original `Counts_Recall_Research.zip` is 104,065 bytes with SHA-256 `b596b3445a2afdc3bc196e6da7832718ed582136057acfa038eca14f84f03996`. It was supplied by the project owner on 11 December 2026. All 24 original manifest entries were verified; unrelated pilot and browser-selector artifacts are outside this subset. Source semantics are preserved; this bundle adds provenance, documentation and local control tests.
