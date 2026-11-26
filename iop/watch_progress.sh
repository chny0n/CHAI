#!/usr/bin/env bash
# Live progress window for the IOP-Compass runs: shows the dataset-build log, then follows the
# newest training log in iop/logs/ (switches automatically when a newer one appears).
cd "$(dirname "$0")"
echo "=== IOP-Compass progress (close this window any time; it does not affect the runs) ==="
echo "--- dataset build (build_iop_dataset.log) ---"
tail -n 30 -f build_iop_dataset.log &
TPID=$!
until grep -qE "saved .*csv|Traceback" build_iop_dataset.log 2>/dev/null; do sleep 5; done
sleep 2; kill $TPID 2>/dev/null
echo
echo "--- waiting for training logs in iop/logs/ ---"
cur=""
while true; do
  newest=$(ls -t logs/*.log 2>/dev/null | grep -v '\.err' | head -1)
  if [ -n "$newest" ] && [ "$newest" != "$cur" ]; then
    [ -n "$TPID" ] && kill $TPID 2>/dev/null
    cur=$newest
    echo; echo "--- following $cur ---"
    tail -n 40 -f "$cur" &
    TPID=$!
  fi
  sleep 10
done
