# Indexed 6.2B Counts runtime

This is a source snapshot of the native count-table and learned 4K-router runtime. It reads the indexed compressed checkpoint directly. It does not require writing the 158.11 GB uncompressed table to disk.

The reader maps the approximately 617.9 MB index and decompresses requested blocks. A mapped index is not the same as total resident RAM: weights, token arrays, cached blocks, the router process and the operating system's page cache also contribute.

## Checkpoint

Use the public checkpoint at [ScAGI/agi-counts-6200m](https://huggingface.co/ScAGI/agi-counts-6200m), pinned to revision `66578b21cb433b4a2d3a7ea1b2689fb82b5c2ad9`.

Download and verify the ordered parts in its manifest, then concatenate each artifact's parts in manifest order. The model directory must contain:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `counts-6200m.cntflat.zst` | 42,452,251,279 | `cced09a13a8158d5e3c446d74473d697d12f535aaf1a2b0e74b9e9507724f236` |
| `counts-6200m-4k.joint` | 28,871,288 | `37628773bb389aaca249061ad58c5e701257369477c1cf3773b26c0f090be769` |

Do not treat the `.zst` suffix as an instruction to unpack the file. The runtime uses its indexed format in place. This snapshot is specific to the pinned 6.2B checkpoint, vocabulary and router. It is not a loader for every historical Counts format.

## Build and run

Run from this directory on a little-endian Linux system with Python 3 and a C++17 compiler:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
g++ -O3 -std=c++17 inference6200/causal6200.cc -o learned
.venv/bin/python inference6200/runtime6200.py --root /path/to/verified-model --learned ./learned --port 18532
```

The service listens on `127.0.0.1`. It has no user authentication and should remain local unless an authenticated serving layer is deliberately added. The tokenizer is `o200k_base`; its first load may fetch the tokenizer data if it is not already cached.

Example request:

```bash
curl -sS http://127.0.0.1:18532/generate -H 'Content-Type: application/json' -d '{"prompt":"The colour is","decoder":"discount32","max_tokens":32,"temperature":0}'
```

The 4K router uses learned weights over exact matching context cues. It is distinct from the newer neural chat adapter and from the symbolic recall/arithmetic add-on. This source snapshot includes neither of those add-ons. Model output is experimental text completion; successful loading is not evidence of reliable instruction following.

## Verification

The included synthetic reader tests check indexed reads and scorer parity without loading a large checkpoint:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

After downloading the real checkpoint, an optional runtime self-test checks decoder candidate scoring, stream events and use of an exact cue beyond 2,048 tokens:

```bash
.venv/bin/python inference6200/runtime6200.py --root /path/to/verified-model --learned ./learned --self-test
```

The full self-test performs actual inference and can take time. It is not part of the small synthetic test suite and is not a generalisation benchmark.

## Source provenance

The five original runtime/build source files are preserved byte for byte. `SOURCE_HASHES.json` records their SHA-256 values and sizes. The C++ router implementation corresponds to the 6.2B generation code; the published training bundle and checkpoint manifest provide additional provenance. The README, requirements and synthetic tests were added for this release. No service credentials, private data or deployment configuration are included.
