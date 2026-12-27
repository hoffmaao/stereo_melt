#!/usr/bin/env bash
# One era of one shelf's strips, from raw to aligned: control caches, pc_align, and the uncorrected ingest of the strips no
# alignment reached.
#
#   cd /wd2/projects/stereo_melt/examples
#   nohup setsid nice -n 15 bash shelves/scripts/era_chain.sh thwaites is2era 8 \
#       > shelves/thwaites/logs/era_chain_is2era.log 2>&1 < /dev/null &
#
# Arguments: shelf, era (preis2 | is2era | 2024, shelves.config.ERAS), strips aligned side by side. The control comes from
# the workspace stores that serve every shelf: shelves.fetch_atl06 (ICESat-2), shelves.fetch_cryotempo + store_cryotempo
# (CryoSat-2), shelves.fetch_airborne (ATM, LVIS); the strips from shelves.fetch_strips, the mosaic tiles from
# scripts/prepare_all.sh. CACHES_ONLY=1 stops before the alignment. Resumable: rerun the same line; cached and aligned
# strips are skipped. No strip is aligned or ingested while /wd2 has less than 500 GB free (shelves.config.MIN_FREE_GB).
# Progress: $PY -m shelves.strip_ledger --shelf thwaites.
# Last line: ERA_CHAIN_DONE | ERA_CHAIN_CACHED (CACHES_ONLY=1) | ERA_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; ERA=$2; N=$3
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
L=shelves/$SHELF/logs
case $ERA in                                     # source:processes
  preis2) SOURCES="cryotempo:3 atm:1 lvis:1" ;;
  is2era) SOURCES="is2:3 cryotempo:3 atm:1 lvis:1" ;;
  2024) SOURCES="is2:3 cryotempo:3" ;;
  *) echo "unknown era $ERA"; exit 1 ;;
esac
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "failed: $1"; echo "ERA_CHAIN_FAILED_$1"; exit 1; }

ls "shelves/$SHELF/data/rema_mosaic"/*.tif > /dev/null 2>&1 || fail rema_mosaic
log "control caches: $SOURCES"
for job in $SOURCES; do
  s=${job%:*}; n=${job#*:}; flag=--no-prefetch; [ "$s" = is2 ] && flag=
  for ((i = 0; i < n; i++)); do
    $PY -u -W ignore -m shelves.cache_control --shelf "$SHELF" --source "$s" --era "$ERA" $flag --lane "$i/$n" > "$L/cache_${ERA}_${s}_$i.log" 2>&1 &
  done
done
wait
for job in $SOURCES; do
  s=${job%:*}; n=${job#*:}
  for ((i = 0; i < n; i++)); do grep -q "cache summary" "$L/cache_${ERA}_${s}_$i.log" || fail "cache_$s"; done
  log "$s: $(grep -h 'cache summary' "$L/cache_${ERA}_${s}_"*.log | sed 's/=//g' | tr '\n' ';')"
done
[ -n "${CACHES_ONLY:-}" ] && { echo ERA_CHAIN_CACHED; exit 0; }

log "align, $N at a time, $(df -BG --output=avail /wd2 | tail -n 1 | tr -d ' ') free"
$PY -u -W ignore -m shelves.align_strips --shelf "$SHELF" --era "$ERA" --parallel "$N" >> "$L/align_$ERA.log" 2>&1
rc=$?
log "align rc=$rc: $(grep 'batch summary' "$L/align_$ERA.log" | tail -n 1)"
[ $rc = 2 ] && fail disk_floor
[ -e "shelves/$SHELF/data/ASP/align_done_$ERA" ] || fail align

log "uncorrected ingest"
$PY -u -W ignore -m shelves.ingest_nocorr --shelf "$SHELF" --era "$ERA" --workers 4 >> "$L/ingest_$ERA.log" 2>&1
rc=$?
tail -n 2 "$L/ingest_$ERA.log"
[ $rc -le 1 ] || fail ingest                     # 1 = single strips failed, named in the log; 2 = disk floor; 3 = offset to check
$PY -u -W ignore -m shelves.strip_ledger --shelf "$SHELF" 2> /dev/null
echo ERA_CHAIN_DONE
