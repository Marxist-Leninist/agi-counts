#!/bin/bash
set -eu
cd "$(dirname "$0")"
for i in $(seq 1 90);do
  test -f data-manifest.json && break
  sleep 2
done
test -f data-manifest.json || { echo 'verified dataset not ready'; exit 75; }
exec 8>run.lock
flock -n 8 || exit 75
test ! -e receipt.json || { echo 'already complete'; exit 75; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u freeze.py
timeout 600 python -u experiment.py
