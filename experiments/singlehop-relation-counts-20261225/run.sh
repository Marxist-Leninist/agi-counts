#!/bin/bash
set -eu
cd "$(dirname "$0")"
test -f fresh-manifest.json
exec 8>run.lock
flock -n 8 || exit 75
test ! -e receipt.json || exit 75
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u freeze.py
timeout 750 python -u experiment.py
