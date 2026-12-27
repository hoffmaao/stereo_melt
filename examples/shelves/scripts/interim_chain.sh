#!/usr/bin/env bash
# What a shelf can go on with while the ICESat-2 (SlideRule) login is missing: once the preis2 era chain is done, an interim
# epoch graph from the strips before ICESat-2 (tag preis2, no radar), and beside it the later eras' other control caches.
#
#   cd /wd2/projects/stereo_melt/examples
#   nohup setsid nice -n 19 taskset -c 22-31 bash shelves/scripts/interim_chain.sh thwaites \
#       > shelves/thwaites/logs/interim_chain.log 2>&1 < /dev/null &
#
# Its altimetry stacks serve the full graph too (ALT_TAG=preis2). Stop it (kill -- -PID) before starting is2era or 2024.
# Last line: INTERIM_CHAIN_DONE | INTERIM_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; L=shelves/$SHELF/logs
WAIT=$L/era_chain_preis2.log bash shelves/scripts/graph_chain.sh "$SHELF" preis2 eolis,ctempo,lvis,atm --no-radar \
  > "$L/graph_chain_preis2.log" 2>&1 &
until grep -qE "^ERA_CHAIN_(DONE|FAILED)" "$L/era_chain_preis2.log"; do sleep 120; done
for era in is2era 2024; do
  NO_FETCH=1 CACHES_ONLY=1 bash shelves/scripts/era_chain.sh "$SHELF" "$era" 1 > "$L/era_caches_$era.log" 2>&1
  tail -n 1 "$L/era_caches_$era.log"
done
wait
tail -n 1 "$L/graph_chain_preis2.log"
grep -q "^GRAPH_CHAIN_DONE" "$L/graph_chain_preis2.log" || { echo INTERIM_CHAIN_FAILED_graph; exit 1; }
for era in is2era 2024; do grep -q "^ERA_CHAIN_CACHED" "$L/era_caches_$era.log" || { echo "INTERIM_CHAIN_FAILED_caches_$era"; exit 1; }; done
echo INTERIM_CHAIN_DONE
