set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
L="${RATTLE_SRC:-$root/rattle-i5-rebuild/src/rattle}/library"
Rt="${RATTLE_BIN:-$root/rattle-i5-rebuilt/ci/compiler}"
cd "$here"
"$Rt" build --unproved -O3 --whole-program --threads 1 --crate-name agrank --output block512 --library-crates core,os,access,heap,global,alloc,std "core=$L/core/src/lib.rt" "os=$L/os/src/lib.rt,core" "access=$L/access/src/lib.rt,core,os" "heap=$L/heap/src/lib.rt,core,access,os" "global=$L/global/src/lib.rt,core,access,os" "alloc=$L/alloc/src/lib.rt,core,global" "std=$L/std/src/lib.rt,core,access,alloc,global,heap,os" counts_fence=../checked-block/proof/fence/fence_helpers.rt,core agrank=long.rt,core,std,counts_fence
