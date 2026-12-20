#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
L="${RATTLE_SRC:?set RATTLE_SRC to the Rattle source root}/library"
Rt="${RATTLE_BIN:?set RATTLE_BIN to the Rattle compiler}"
build() {
 local name=$1 source=$2
 shift 2
 "$Rt" build --unproved "$@" --threads 1 --crate-name agrank --output "$name" \
 --library-crates core,os,access,heap,global,alloc,std \
 "core=$L/core/src/lib.rt" "os=$L/os/src/lib.rt,core" \
 "access=$L/access/src/lib.rt,core,os" "heap=$L/heap/src/lib.rt,core,access,os" \
 "global=$L/global/src/lib.rt,core,access,os" "alloc=$L/alloc/src/lib.rt,core,global" \
 "std=$L/std/src/lib.rt,core,access,alloc,global,heap,os" "agrank=$source,core,std"
}
build counts fast.rt -O3 --whole-program
if [[ ${1:-} == --comparison ]]; then
 build block-baseline fast.rt --baseline
 build positional-O3 ../decoder.rt -O3 --whole-program
 build positional-baseline ../decoder.rt --baseline
fi
