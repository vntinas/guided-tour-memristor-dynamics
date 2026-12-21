#!/usr/bin/env bash
# Sequential runner of unit s4imp stage commands through the shared slot limiter (one slot at a time).
# Each stage command is resumable and stays under ~4 min; exit 75 (all slots busy) is retried.
# Usage (from anywhere): models/primary/s2s4_s4imp/run_sets.sh <module> <set> [<set> ...]
#   module: stage_cases (sets: nominal prep26 prep27 prep28 extra25 ...) or any other module name with set "-".
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PRIMARY="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$PRIMARY/../.." && pwd)"
PY=python3
LOG="$ROOT/logs/s2s4/s4imp_primary"
MOD=$1; shift
cd "$PRIMARY"
for S in "$@"; do
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
    if [ "$S" = "-" ]; then
      "$ROOT/tools/slot.sh" --wait 240 -- timeout 290 "$PY" -B -m "s2s4_s4imp.$MOD" > "$LOG/${MOD}.log" 2>&1
    else
      "$ROOT/tools/slot.sh" --wait 240 -- timeout 290 "$PY" -B -m "s2s4_s4imp.$MOD" --set "$S" --budget-s 240 > "$LOG/${MOD}_v2_$S.log" 2>&1
    fi
    rc=$?
    if [ $rc -eq 75 ]; then echo "$MOD $S: slots busy, retry $attempt"; sleep 20; continue; fi
    if [ $rc -eq 3 ]; then echo "$MOD $S: budget reached, continuing"; continue; fi
    echo "$MOD $S: exit $rc"
    break
  done
done
echo "runner done"
