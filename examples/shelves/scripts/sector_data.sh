#!/usr/bin/env bash
# The data of a sector of a big shelf far from grounded control: strips at 16 m, ICESat-2 and CryoSat-2 point stores of the sector, ERA5, every strip uncorrected with the
# class offsets of Pine Island's aligned strips (their planes come from the altimetry later), the raw 250 m stack. Then sector_chain.sh and sector_melt.sh take over.
#   nohup setsid nice -n 6 bash shelves/scripts/sector_data.sh ross ross_front ross_south > shelves/logs/sector_data_ross.log 2>&1 < /dev/null &
# Arguments: sector, its shelves. Everything on disk is skipped. Last line: SECTOR_DATA_DONE | SECTOR_DATA_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SECTOR=$1; shift; SHELVES=("$@")
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj OMP_NUM_THREADS=2
run() { local log=$1; shift; /home/hoffmaao/miniconda3/envs/stereo_melt/bin/python -W ignore -u -m "$@" >> "$log" 2>&1; }
log() { echo "[$(date '+%F %T')] $*"; }
fail() { echo "SECTOR_DATA_FAILED_$1"; exit 1; }
for s in "${SHELVES[@]}"; do mkdir -p shelves/$s/{logs,processed,results,figures} shelves/$s/data/{ASP,ASP_nocorr}/asp_aligned; done
log "strips, ICESat-2, CryoSat-2, ERA5"
(for s in "${SHELVES[@]}"; do run shelves/$s/logs/fetch_strips.log shelves.fetch_strips --shelf "$s" --workers 6 || exit 1; done) & A=$!
(while pgrep -f "shelves.fetch_atl06 --sector" > /dev/null || pgrep -f "shelves.fetch_atl06 --workers" > /dev/null; do sleep 10; done; run shelves/logs/fetch_atl06_$SECTOR.log shelves.fetch_atl06 --sector "$SECTOR" --workers 6) & B=$!
(run shelves/logs/fetch_cryotempo_$SECTOR.log shelves.fetch_cryotempo --shelves "${SHELVES[@]}" --workers 8) & C=$!
(for s in "${SHELVES[@]}"; do run shelves/$s/logs/cache_climate.log shelves.cache_climate --shelf "$s" || exit 1; done) & D=$!
wait $A || fail strips; log "strips on disk"
for s in "${SHELVES[@]}"; do
  run shelves/$s/logs/ingest_and_stack.log shelves.ingest_nocorr --shelf "$s" --era preis2 --bias -1.36 --unaligned-too --workers 4 || fail "ingest_$s"
  run shelves/$s/logs/ingest_and_stack.log shelves.ingest_nocorr --shelf "$s" --era is2era --era 2024 --bias -1.26 --unaligned-too --workers 4 || fail "ingest_$s"
  run shelves/$s/logs/build_stack_rec.log shelves.build_stack --shelf "$s" --tag rec --workers 6 || fail "stack_$s"
  log "$(grep ^wrote shelves/$s/logs/build_stack_rec.log | tail -n 1 | cut -c1-260)"
done
wait $D || fail climate; wait $B || fail atl06; log "ICESat-2 on disk"
wait $C || fail cryotempo; run shelves/logs/fetch_cryotempo_$SECTOR.log shelves.store_cryotempo --sector "$SECTOR" --workers 6 || fail cryotempo_store
log "CryoSat-2 store done"; echo SECTOR_DATA_DONE
