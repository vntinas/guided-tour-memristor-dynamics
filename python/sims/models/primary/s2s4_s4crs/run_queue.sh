#!/usr/bin/env bash
# Sequential queue of unit s4crs parts (primary lineage). One slot at a time through tools/slot.sh;
# exit 75 (all slots busy) is retried; any other failure stops the queue.
# Usage: run_queue.sh "<part> [args]" "<part> [args]" ...   (from anywhere)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
PRIMARY="$(cd "$HERE/.." && pwd)"
ROOT="$(cd "$PRIMARY/../.." && pwd)"
LOG="$ROOT/logs/s2s4/s4crs_primary"
PY=python3
mkdir -p "$LOG"
cd "$PRIMARY" || exit 1
for job in "$@"; do
  name=$(echo "$job" | tr ' +' '_p' | sed 's/-/m/g')
  while true; do
    "$ROOT/tools/slot.sh" --wait 240 -- timeout 295 $PY -B -m s2s4_s4crs.run_s4crs $job > "$LOG/run_${name}.log" 2>&1
    rc=$?
    [ $rc -ne 75 ] && break
    sleep 15
  done
  echo "$(date '+%H:%M:%S') $job rc=$rc $(tail -1 "$LOG/run_${name}.log" | cut -c1-200)" >> "$LOG/queue.log"
  if [ $rc -ne 0 ]; then echo "queue stopped at: $job (rc=$rc)" >> "$LOG/queue.log"; exit $rc; fi
done
echo "$(date '+%H:%M:%S') queue finished" >> "$LOG/queue.log"
