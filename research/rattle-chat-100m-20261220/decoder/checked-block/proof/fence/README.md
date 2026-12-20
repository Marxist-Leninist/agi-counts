# Checked block-read helpers for the selected sparse-fence decoder

The sparse-fence implementation keeps the existing checkpoint and searches
781,374 block endpoint keys in a small sidecar. It reads at most 128 records at a
time, including one preceding guard record on the first block where needed.
This directory checks the **actual helpers called by
`checked_block_decoder.rt`** for that path.

The successful proof receipt is `check-03/receipt.json`. Rattle accepted the
helper MIR theorem and typing check, and rejected all six deliberate source
mutations. Earlier check directories are incomplete setup attempts.

## Checked statements

| Helper | Guarantee |
| --- | --- |
| `guarded_window(at, end, guard)` | Under `at < end <= 100000000`, `guard <= 1`, and `guard <= at`, returns the exact start, `min(128, end-at)` record count, and `12 * (count+guard)` byte length. There is at least one record, the buffer needs at most 1548 bytes, and the read ends no later than the supplied bucket end. |
| `record_byte_offset(start, bytes)` | Under the stated nonempty, bounded read extent, returns exactly `28 + 12*start`; the full read remains within the 1,200,000,028-byte checkpoint. |
| `window_admitted(guard, previous_key, final_key, first)` | Returns exactly the old decoder's two guard checks combined. If accepted, a present preceding record has key strictly below `first`, and the final read record has key at least `first`. |

All three functions are total. Negative controls rejected a 129-row cap,
omission of the guard subtraction, omission of the guard from the byte count,
an offset one byte too large, accepting an equal preceding key, and reversing
the final-key comparison. The verifier requires the intended unproved-goal
diagnostic; unrelated failures do not count as successful controls.

## Integration and identities

The candidate imports and calls the checked source:

```rust
use counts_fence::{guarded_window, record_byte_offset, window_admitted};
```

Its build adds:

```text
counts_fence=proof/fence/fence_helpers.rt,core
agrank=checked_block_decoder.rt,core,std,counts_fence
```

The integration changes only the existing read-window arithmetic, offset
arithmetic, and guard predicate. `verify_integration.py` checks the exact
transformation and source identities. It is a source-binding check, not a proof
of the entire decoder.

| Artifact | SHA-256 |
| --- | --- |
| Original sparse-fence decoder | `c9ed5b03f3f6d5886353b2c6e99eb35961da24e267f711910a53a527ebec1294` |
| Candidate decoder | `7b03e95502ba55ac50c8357161cf2fe161004b2a5781b9eb5fca71aa08eacad6` |
| Actual helper source | `09e57723cf5e83a8ff449e629d72e614c2d42ee508a8c22ab369b3b2aef337e4` |
| Accepted theorem | `049c42864b7449acf03195a825a8d439296be99330a5e20a1e4a56e08f23d739` |
| Accepted typing | `230ab2615efaafab4e32327aef233dd1d27f860d87c21e0ec24676f1bf7bf9a7` |

The native binary must be recorded separately after building and tested for
parity and performance before promotion. These helpers apply to this 100M-entry
decoder. A future larger decoder needs updated bounds and a fresh proof.

## What remains outside the proof

The helper theorem is conditional on its numeric preconditions. It does not
prove the caller always meets them, the complete lower-bound search, match
enumeration, sampling, OS reads, checkpoint identity, immutability, compiler
correctness, or the full linked executable. The decoder remains `--unproved`.

Independent read-only validation in
`../../independent-live-fence-validation.json` checked every one of the 100M
rows and every one of the 781,374 fence endpoints, including key order, bucket
membership, count cutoff, checkpoint hash and sealed-memfd flags. That is
concrete validation of the live data premises; it is separate from these
universally quantified helper proofs.

The proof reuses pinned core contracts and checked logic after provenance
verification. It does not rebuild the full core theorem. There is no theorem
here about wall-clock speed or answer quality. Measure those separately.

Run `verify.py` with the same arguments documented in the parent proof README,
using a fresh output directory. Its receipt contains the exact invocation,
compiler and dependency fingerprints, proof output identities and mutation
logs. The successful compiler SHA-256 is
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
