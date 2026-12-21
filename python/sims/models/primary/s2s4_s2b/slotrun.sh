#!/usr/bin/env bash
# Run one s2b task through the shared slot limiter with a hard 290 s wall limit; retry on exit 75 (all slots busy).
# Usage: models/primary/s2s4_s2b/slotrun.sh <task> [args...]
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT" || exit 1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT/models/primary"
for i in 1 2 3 4 5 6; do
  "$ROOT/tools/slot.sh" --wait 240 -- timeout 290 python3 -B -u -m s2s4_s2b.run "$@"
  rc=$?
  [ $rc -ne 75 ] && exit $rc
done
exit 75
