#!/usr/bin/env bash
# Re-issue one bundled, resumable (--skip-done) task list through slotrun.sh until every part exists (exit 0).
# Each issue is a separate process under the slot limiter and the 290 s hard limit.
D="$(cd "$(dirname "$0")" && pwd)"
for i in $(seq 1 ${LOOP_MAX:-20}); do
  "$D/slotrun.sh" "$@" --skip-done
  rc=$?
  echo "loop iteration $i rc=$rc"
  [ $rc -eq 0 ] && exit 0
  [ $rc -ne 3 ] && [ $rc -ne 124 ] && [ $rc -ne 75 ] && exit $rc
done
exit 3
