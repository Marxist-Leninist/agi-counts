#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bash partition/build.sh
bash merge/build.sh
sha256sum partition/partition merge/resumable
