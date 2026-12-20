# Checked arithmetic for the measured speedup

The [paired run](../paired.json) recorded 13 native request durations per implementation for the same 3,273 IDs. The previous workers took **44,654,270,999 ns** in total. The replacement workers took **3,679,927,312 ns**.

For the same nonzero number of IDs, the ratio of aggregate throughputs equals the old total time divided by the new total time. Rattle checks both integer sums and these inequalities by cross multiplication.

```text
12,130 × 3,679,927,312 ≤ 1,000 × 44,654,270,999
1,000 × 44,654,270,999 < 12,135 × 3,679,927,312
```

That puts the measured ratio in **[12.130, 12.135)**. It rounds to **12.13×**. This statement concerns the saved observations. It does not certify the measurements, the clock, token parity for arbitrary inputs, or the performance of future requests.

## Replay

Use the same compiler, checked logic, core contracts and helper environment as in the [lookup proof instructions](../../block128/proof/README.md). With Python 3.11 or later, from this directory run the following commands with a fresh output directory.

```sh
python3 -B bind.py | cmp - timing.rt
python3 -B verify.py result
```

The binder pins the JSON digest and converts decimal milliseconds to integer nanoseconds without binary floating-point arithmetic. The replay requires the generated source to match timing.rt, checks the theorem and typing, and asks the prover to reject two false replacements. The first claims the speedup was at least 12.14×. The second claims it was below 12.134×. In the receipt, an exit code of 1 on a negative control is an expected logical rejection. The verifier rejects unrelated tool failures.

The proof uses the recorded numbers as constants. The harness, the Python binder, and the production executable are outside the theorem. No timing measurement is treated as an axiom about hardware.
