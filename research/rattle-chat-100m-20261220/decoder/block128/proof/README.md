# Sparse lookup helper checks

Rattle accepted the theorem and typing of five total helper functions. AnTT rejected two deliberate boundary errors. The original skip comparison keeps a block when its final key equals the inclusive lower bound. The original stop comparison excludes a row at the exclusive upper bound. Changing either equality case failed with a counterexample.

These claims depend on a nondecreasing key order in each bucket and correct bucket limits. The order assumptions are explicit inequalities over arbitrary keys. The guarded first read covers at most 128 data rows and one preceding row. The two offset helpers check a maximum read of 1,548 bytes and an exclusive end of at most 1,200,000,028 bytes for this checkpoint.

For a single prefix lookup, the earlier decoder probes each nonempty bucket at least once and then reads each matching row. The block scan charges each block with a match to a distinct matching row. Each bucket has at most one read with no match, including a final-row miss check. Given these counts, the helper bounds complete data reads by the earlier probe count plus matching rows, strictly below that sum if the probe count exceeds the number of nonempty buckets. It excludes interrupted and short reads, initial index loading, and other process I/O.

These are separate helper contracts. Checking the entire loop, the correspondence between these helpers and the deployed binary, the core theorem, Linux I/O and elapsed time remains outside this proof. The measurements and token comparisons test the executable separately.

## Replay

Use Python 3.11 or newer and a matching trusted Rattle toolchain. Set RATTLE_BIN to the compiler, RATTLE_LOGIC_SOURCE to the resolved source root with the rattle, antt and x86-model trees, and RATTLE_LIFECYCLE_VERIFY to the Rattle fork's rattle/library/child_process/verification/rattle_lifecycle/verify.py helper. The logic source revision used was 4a9d53abe8edd2a9e96c667ae1a1b4570f06d9de in Marxist-Leninist/rattle. The helper script used here had SHA-256 506f9f550fa11cf20622bca36c46880d3b893d010877da9ec3080a799a6a5229.

Set RATTLE_CHECKED_LOGIC and RATTLE_CORE_DEPS to the matching previously checked logic and core contract directories, including their sidecars. To produce them from source, the matching lifecycle verifier can generate both in a new work directory.

```sh
python3 "$RATTLE_LIFECYCLE_VERIFY" --compiler "$RATTLE_BIN" --source-root "$RATTLE_LOGIC_SOURCE" --work-dir "$PWD/dependencies" --threads 1
export RATTLE_CHECKED_LOGIC="$PWD/dependencies/checked_logic"
export RATTLE_CORE_DEPS="$PWD/dependencies/core"
```

Run `python3 verify.py result` with a fresh output directory name. The script checks the two original stages, requires both mutants to fail for the expected logical reason and saves result/receipt.json. The recorded run reused trusted checked inputs. Compiler caches and model weights are excluded.
