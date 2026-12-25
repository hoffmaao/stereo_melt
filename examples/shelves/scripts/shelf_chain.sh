#!/usr/bin/env bash
# A shelf of the Amundsen or Bellingshausen Sea, from its 16 m strips on disk to the melt of the layer transport graph. The strips enter where PGC delivers them, with the class offsets of Pine Island's
# aligned strips; the epoch graph solves every strip's offset and tilt from ICESat-2, CryoSat-2 and the airborne lasers (before ICESat-2 pc_align puts strips farther from their place than PGC does).
#   cd /wd2/projects/stereo_melt/examples; nohup setsid nice -n 7 bash shelves/scripts/shelf_chain.sh dotson_crosson fast > shelves/dotson_crosson/logs/shelf_chain.log 2>&1 < /dev/null &
# Arguments: shelf or part of a big one (shelves/parts.py: its stack is cut from the whole shelf's), melt recipe (fast | slow, shelves/melt_tiles.py). env STACK_ONLY (1: stop after the raw stack), TAG (d16), ALT, WORKERS (3), SPLITS (full), CORE (60, cells of a tile's own), MELT (empty: stop before the melt). Everything on disk is skipped.
# Last line: SHELF_CHAIN_DONE | SHELF_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
s=$1; RECIPE=$2; TAG=${TAG:-d16}; B=shelves/$s; case $s in *_p[0-9]) B=shelves/${s%_p?}/parts/$s ;; esac; ALT=${ALT:-is2grid,eolis,ctempo,lvis,atm}
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
run() { local log=$1; shift; OMP_NUM_THREADS=2 /home/hoffmaao/miniconda3/envs/stereo_melt/bin/python -W ignore -u -m "$@" >> "$log" 2>&1; }
log() { echo "[$(date '+%F %T')] $*"; }
fail() { echo "SHELF_CHAIN_FAILED_$1"; exit 1; }
mkdir -p $B/{logs,processed,results,figures}; [ "$B" != "shelves/$s" ] || mkdir -p $B/data/{ASP,ASP_nocorr}/asp_aligned
[ "$(df -BG --output=avail /wd2 | tail -n 1 | tr -dc 0-9)" -ge 500 ] || fail disk_floor
if [ "$B" != "shelves/$s" ] && ! grep -qs "^wrote" $B/logs/cut_stack_$TAG.log; then
  log "stack cut from the whole shelf's"
  run $B/logs/cut_stack_$TAG.log shelves.parts stack --shelf "$s" --tag "$TAG" || fail cut
  log "$(grep ^wrote $B/logs/cut_stack_$TAG.log | tail -n 1 | cut -c1-260)"
elif ! ls $B/processed/${s}_stack_250m_${TAG}_2*.nc > /dev/null 2>&1; then
  log "strips as delivered"
  run $B/logs/ingest_$TAG.log shelves.ingest_nocorr --shelf "$s" --era preis2 --bias -1.36 --delivered --workers 4 || log "some strips before ICESat-2 failed: $(grep -c FAILED $B/logs/ingest_$TAG.log)"
  run $B/logs/ingest_$TAG.log shelves.ingest_nocorr --shelf "$s" --era is2era --era 2024 --bias -1.26 --delivered --workers 4 || log "some later strips failed: $(grep -c FAILED $B/logs/ingest_$TAG.log)"
  log "stack"
  run $B/logs/build_stack_$TAG.log shelves.build_stack --shelf "$s" --tag "$TAG" --delivered --workers 6 || fail stack
  log "$(grep ^wrote $B/logs/build_stack_$TAG.log | tail -n 1 | cut -c1-260)"
fi
[ -z "${STACK_ONLY:-}" ] || { echo SHELF_STACK_DONE; exit 0; }
if [ ! -e $B/data/radar_clock.csv ]; then log "radar"; run $B/logs/radar_irmcr2.log shelves.radar_irmcr2 --shelf "$s" || fail radar; fi
case $s in thwaites | dotson_crosson) export SMOOTH=0 GROW= ;; esac      # registry: ase_fused (its smoothing is in it); all others MEaSUREs, smoothed by shelves/velocity.py
OCEAN=1 CUT= FIRN=imau bash shelves/scripts/sector_chain.sh "$s" "$TAG" "$ALT" > $B/logs/chain_$TAG.log 2>&1
tail -n 1 $B/logs/chain_$TAG.log; grep -q SECTOR_CHAIN_DONE $B/logs/chain_$TAG.log || fail chain
[ -n "${MELT-1}" ] || { echo SHELF_CHAIN_DONE; exit 0; }
log "melt"
CORE=${CORE:-60} RECIPE=$RECIPE WORKERS=${WORKERS:-3} FORMS=layer SPLITS=${SPLITS:-full} bash shelves/scripts/sector_melt.sh "$s" "$TAG" imau 2010.85 2025.0 > $B/logs/melt_$TAG.log 2>&1
tail -n 2 $B/logs/melt_$TAG.log; grep -q SECTOR_MELT_DONE $B/logs/melt_$TAG.log || fail melt
echo SHELF_CHAIN_DONE
