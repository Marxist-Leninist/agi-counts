# Scheduling amendment before test evaluation

The original run started at **2026-12-11 23:35:46 UTC** with a shared fitting and
development-selection wall deadline of **2026-12-12 00:05:46 UTC**. Its measured
update time made completion of all six models sequentially unlikely.

The experiment therefore uses up to three concurrent seed workers on existing
CPU resources, with one PyTorch compute thread and one interop thread per worker.
The original worker completes seed11's pointer-alone and hybrid models. Separate
train-only workers execute seeds22 and33. The training workers do not stop
peers. A separate supervisor sends SIGTERM only to the original study's process
group after both seed11 pointer-alone and hybrid training summaries are complete,
preventing duplicate seed22/33 training. Each new worker receives only the
remaining original wall budget.

This changes scheduling before any test outcome is inspected. The dataset,
native Counts cache, architecture, training loss, initialization, sample order,
seeds, optimizer, learning rate, batch size, update checkpoints, development
selection and fit gate remain unchanged. `learned_pointer.py` is preserved.
`learned_pointer_parallel.py` adds a train-only exit and CPU accounting; it never
evaluates test data when invoked with `--train-only`.

`evaluate_existing.py` requires all six completed selected checkpoints, matching
data/cache identities and training settings, at least95% training-probe accuracy,
and completion by the original deadline. It refuses evaluation when a worker
exhausted its budget. Only after this gate passes does it parse and score the
test/control JSONL. Any partial later-seed work in the original directory is
ignored through explicit seed-to-directory mappings.

The aggregate report separately records elapsed wall time, component fit wall
durations, worker process CPU measurements and evaluation CPU time. Missing CPU
measurements remain explicitly unavailable; overlapping worker wall durations
are not called elapsed wall time. Original-worker CPU time is unavailable unless
separately observed. Aggregation must mark it missing and must not invent a total
from overlapping wall durations. Report component fit wall times, measured
parallel-worker CPU time and full elapsed wall time separately. The source
hashes of both trainer versions and the evaluator are recorded with the gate
receipt.

Example invocation after all six models have completed:

```bash
python evaluate_existing.py --dataset data --cache native-cache.jsonl \
  --cache-receipt native-cache-receipt.json \
  --seed-run 11=runs-v1 --seed-run 22=runs-seed22 --seed-run 33=runs-seed33 \
  --output aggregate-v1
```

This amendment provides no authorization or mechanism for a website deployment.
