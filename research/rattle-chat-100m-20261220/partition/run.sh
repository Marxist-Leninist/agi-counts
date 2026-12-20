#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
test "$#" = 3 || { echo "usage: run.sh ABS_INPUT ABS_FRESH_OUT TOKEN_CEILING" >&2; exit 2; }
[[ "$1" = /* && "$2" = /* && "$3" =~ ^[0-9]{1,9}$ ]]
cap=$((10#$3))
(( cap > 0 && cap <= 165000000 )) || { echo "bad cap" >&2; exit 2; }
test -f "$1" && test ! -e "$2" && test ! -L "$2"
parent=$(dirname "$2")
test -d "$parent"
avail=$(df -B1 --output=avail -- "$parent" | tail -1 | tr -d ' ')
reserve=4421225500
required=$((reserve + 32 * cap + 1048576))
(( avail >= required )) || { echo "space guard: available=$avail required=$required (incl. $reserve reserve)" >&2; exit 3; }
nofile=$(ulimit -n)
[[ "$nofile" = unlimited ]] || (( nofile >= 272 ))
umask 077
exec ./partition "$1" "$2" "$cap"
