# Checked helpers for the Counts record cache

The Rattle checker accepted the **actual helper source used by the cache**, with
both its MIR theorem and typing check. The successful evidence is in
`check-04/receipt.json`; the theorem and typing files are beside it. No full core
theorem was rebuilt. Core contracts and checked logic were reused only after
matching their source, artifact, compiler and previous-receipt fingerprints.

## Claims checked

| Production helper | Checked statement |
| --- | --- |
| `cache_hit` | The result is exactly `valid && cached_row == requested_row`; a hit requires validity and equality of the full row index. |
| `cache_slot` | The result equals `row % 16384` and is strictly below 16384 for every `u64` row. |
| `record_offset` | Given `row < rows <= 200000000`, the result equals `28 + 12 * row`, is at least 28, and the entire 12-byte record ends within `28 + 12 * rows`, at most 2400000028 bytes. Its arithmetic does not overflow. |
| `cache_store` | The final validity byte is 1 and the stored row, key and count equal the supplied values exactly. |

Every helper is `#[total]`. These are claims about the helper bodies, not test
samples or an unrelated arithmetic formula.

Five deliberately wrong source variants were rejected with genuine unproved-goal
errors: replacing hit conjunction with disjunction, using 16385 cache slots,
adding one byte to the record offset, storing count zero, and leaving validity
zero. The verifier checks the relevant function name and refusal type, so a
parse error or an unrelated failure does not pass a negative control.

## Production integration

The decoder imports a crate named `counts_cache`:

```rust
use counts_cache::{cache_hit, cache_slot, record_offset, cache_store};
```

Add these dependencies to the native build:

```text
counts_cache=proof/cache_helpers.rt,core
agrank=cached_decoder.rt,core,std,counts_cache
```

Do not replace the helpers with handwritten copies after proof checking. Compare
the helper hash before compiling. The checked source SHA-256 is
`0a70a2bb94722e1115c72dc34207fea9b4636ce902787af035104c777bc1c84a`.

## Scope and assumptions

The helpers do not establish that arbitrary bytes supplied to `cache_store`
represent the requested record. The caller must fill the cache only after a
successful, fully validated record read. The runtime's immutable checkpoint
binding is essential: cached bytes may become stale if a different caller uses a
mutable file. Production uses the existing sealed checkpoint with its hash and
length verified before inference.

The cache arrays, their allocation, full decoder control flow, candidate order,
random state, file reads, Linux, and compiler correctness were not proved by this
check. The full linked decoder therefore retains its existing `--unproved`
status. The result also does not prove faster wall-clock execution or better
answers. Those require independent timing and output comparisons; identical
tokens under a fixed input and seed preserve that sample's output quality.

## Reproduction

Use the matching Rattle source, compiler, checked logic, core artifacts, and the
successful provenance receipt that originally created those dependency
artifacts. The verifier refuses mismatched provenance or compiler-detected stale
tracked source. Its output directory must be new.

```text
python3 verify.py \
  --compiler /path/to/compiler \
  --source-root /path/to/rattle-repository \
  --checked-logic /path/to/checked_logic \
  --core-artifacts /path/to/core \
  --reuse-receipt /path/to/dependency-receipt.json \
  --output /path/to/fresh-output
```

If the snapshot omits the lifecycle verifier used to validate dependency reuse,
pass its pinned path with `--dependency-verifier`. Its hash is recorded in the
receipt. The successful run used compiler
`31a995f7e315c61d8dee2a4fbb08c4a20ef73233ee831d7730bd2f46b606587a`.
The exact invocations, fingerprints and rejection logs are in the receipt.

Generated theorem SHA-256:
`aca1dad0de9df2e60a66fef82c642ea94dc59788d813f66290b5cea35c36870d`.

Typing SHA-256:
`7b56861b8aca6296f6de2a12172191fd5df06aeb6c3db2ba956d850aa19d9fe4`.

Earlier `check-01` through `check-03` directories record setup attempts, including
the refused stale remote source path. They are not successful proof receipts.
