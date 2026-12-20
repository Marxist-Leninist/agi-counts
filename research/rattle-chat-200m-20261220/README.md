# Rattle Counts • 200M-entry training candidate

This is a separate run directory. It does not replace the 100M checkpoint.
The target is **300,000,000 generated dialogue tokens**, excluding role
separators, followed by an exact **200,000,000 distinct entries**.
The last complete dialogue is retained, so report the actual content total
from the receipt. The template-inclusive ceiling is 360,000,000 tokens.
An insufficient corpus or too few unique entries stops the run without padding.

## Inputs

Use Linux x86-64 with a compatible Rattle build. The tested baseline compiler
emits AVX2 even in its experimental legacy-memory mode. A pre-AVX2 host can do
token preparation. Run the native fixture successfully on the intended host
before a full run. Setting COUNTS_QEMU to an installed qemu-x86_64 or
qemu-x86_64-static explicitly requests CPU emulation. Emulation is optional,
adds overhead and must be tested separately.

Use Python 3.11+ with tokenizers, pyarrow and NumPy. Place the following
files under corpus/ beside train.py.

- qwen-tokenizer.json from Qwen/Qwen2.5-Coder-0.5B-Instruct.
- train-00000-of-00006.parquet through train-00005-of-00006.parquet from
  [smol-magpie-ultra](https://huggingface.co/datasets/HuggingFaceTB/smoltalk/tree/5feaf2fd3ffca7c237fc38d1861bc30365d48ffa).
  Only the shards needed to reach the target are consumed.

The feeder checks pinned SHA-256 values before processing. It preserves
the 100M experiment's role formatting and hash-based 1% dialogue holdout.
It rejects repeated exact dialogues, invalid role sequences, embedded template
markers and oversized documents. It cannot rule out semantic duplicates.

Budget 36 GB of free workspace beyond the corpus for worst-case valid data,
plus space for failed attempts. For T template-inclusive tokens, at most
4T events are emitted at 8 bytes each. Compact rows occupy 12 bytes each.
The final file is 2,400,000,028 bytes. Each stage checks space separately
and leaves 3 GiB in reserve. Compaction runs one bucket at a time.
Raise the open-file limit to at least 272 if needed.

## Run

Set RATTLE_BIN to the compiler and RATTLE_SRC to the absolute path of its
rattle directory containing library/. Run these commands in a fresh checkout.

```sh
bash build.sh
python3 -B smoke.py
python3 -Bu train.py
python3 -B verify.py
```

For token preparation alone, run `python3 -Bu train.py --prepare-only`.
Reusing the same directory with the full command resumes from the committed
token pack, complete bucket set and each validated compact bucket.
Interrupted token preparation, partitioning, and final rank restart that stage.
Pending directories are retained. A process lock excludes parallel writers.
The run plan binds the training input record and both native executables.
A changed binding or corrupt bucket fails closed.

## What the checks establish

Native Rattle performs count emission, radix sorting, compaction, the
frequency histogram and deterministic threshold selection. Python handles
dataset preparation, progress, checkpoint orchestration and validation.
The verifier independently counts raw keys with NumPy, checks every compact
row, and compares all selected rows under bucket then ascending key tie
ordering. Only a successful verification publishes the verified directory
under production-200m/. It contains 200m.ckpt and checkpoint.json.
Keep this checkpoint separate from the 100M decoder, which expects a
different magic value and row count.

The smoke test independently computes the expected result on synthetic data,
checks resume, and exercises six rejection cases. It does not report a
full 200M run. The native builds use --unproved. The tests provide empirical
checks and do not establish a proof of the executable or chat quality.

## Ivy Bridge compatibility test

On a Core i5-3330 the original baseline build failed with SIGILL. The
separate ivy_build.py post-link step accepts only the two exact baseline
artifact hashes used here. It uses the previously built Rattle native-v2
memory-legacy-smoke fixture with SHA-256
10a7e4f45317f0c25ef49adcf5ae650cb422b7dd82f38d07101f781b820adeeb.
It selects the scalar copy, fill and compare helpers and uses zero-safe
bit scans where the baseline expects LZCNT or TZCNT. GNU binutils is required.
The two original executables remain unchanged. The post-link step is outside
the Rattle proof boundary and must be reassessed for a new compiler. The
fixture binary is an external build input and is excluded from Git.

Run `python3 ivy_build.py /path/to/memory-legacy-smoke` in a fresh build
directory containing the two pinned binaries. Run `python3 -B ivy/smoke.py`
before using this variant. The i5 returned exactly the same fixture digest,
resume result and six rejection outcomes as the AVX2 host. The only
tested i5 hashes are listed in ivy-receipt.json. A full 200M checkpoint
still requires independent readback after the run finishes.
