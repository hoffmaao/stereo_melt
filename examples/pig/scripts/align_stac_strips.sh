#!/usr/bin/env bash
# Control caches + ASP alignment for the strips added from PGC's STAC catalog
# (2026-10-03, PIG_FETCH_STAC=1 PIG_FETCH_SHELF_ONLY=1 pig.fetch_strips): the
# in-window ones whose footprint reaches grounded ice, so pc_align has control.
# Each era gets its production align flags (run_is2ctempo_chain.sh,
# run_ctempo_chain.sh); both land in data/ASP_stac, which build_stack and
# tilt_fit read with PIG_SOURCES=stac. Shelf-only strips are not listed: no
# grounded control reaches them.
#
# Usage (from the repo root):
#   nohup setsid bash examples/pig/scripts/align_stac_strips.sh \
#     > examples/pig/logs/align_stac_strips.log 2>&1 < /dev/null &
#
# Inputs:  pig/scripts/stac_strips_{is2era,preis2}.txt (one dem_id per line)
# Sentinels: ALIGN_STAC_DONE / ALIGN_STAC_FAILED_<stage>

set -uo pipefail
cd /wd2/projects/stereo_melt/examples

PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1
LOG_DIR=pig/logs
IS2ERA=pig/scripts/stac_strips_is2era.txt
PREIS2=pig/scripts/stac_strips_preis2.txt
ALL=pig/logs/stac_strips_all.txt
STRIPS=/wd2/projects/stereo_melt/data/REMA/strips
cat "$IS2ERA" "$PREIS2" > "$ALL"

stamp() { date '+%Y-%m-%d %H:%M:%S'; }
log() { echo "[$(stamp)] $*"; }

# 1. Wait for the STAC download to land every listed strip (DEM written last-but-companions).
while :; do
  missing=0
  while IFS= read -r id; do
    [ -z "$id" ] && continue
    [ -s "$STRIPS/$id.tif" ] || missing=$((missing + 1))
  done < "$ALL"
  [ "$missing" -eq 0 ] && break
  log "waiting for $missing strips to download"
  sleep 300
done
log "all $(wc -l < "$ALL") listed strips on disk"

# 2. Control caches (the 2026-07-10 cleanup removed pig/data/ASP and its caches).
log "control caches: IS2 (IS2 era), CryoTEMPO, ATM, LVIS"
$PY -u -m pig.cache_icesat2 --dem-id "@$IS2ERA" > "$LOG_DIR/stac_cache_is2.log" 2>&1 &
P1=$!
$PY -u -m pig.cache_cryotempo --dem-id "@$ALL" > "$LOG_DIR/stac_cache_cryotempo.log" 2>&1 &
P2=$!
$PY -u -m pig.cache_atm --dem-id "@$ALL" > "$LOG_DIR/stac_cache_atm.log" 2>&1 &
P3=$!
$PY -u -m pig.cache_lvis --dem-id "@$ALL" > "$LOG_DIR/stac_cache_lvis.log" 2>&1 &
P4=$!
rc=0
for p in $P1 $P2 $P3 $P4; do wait "$p" || rc=1; done
for f in is2 cryotempo atm lvis; do log "cache $f: $(tail -n 1 "$LOG_DIR/stac_cache_$f.log")"; done
[ "$rc" -ne 0 ] && log "a cache stage exited non-zero (a cache with no hits exits 1); aligning what has control"

# 3. Align, each era with its production flags.
log "align IS2 era ($(wc -l < "$IS2ERA") strips)"
$PY -u -m pig.align_strips --control is2+cs2 --cs2-source cryotempo --use-atm --use-lvis \
  --asp-suffix _stac --start 2018-10-13 --end 2024-01-10 --parallel 3 --dem-id "@$IS2ERA" \
  > "$LOG_DIR/stac_align_is2era.log" 2>&1 &
A1=$!
log "align pre-IS2 ($(wc -l < "$PREIS2") strips)"
$PY -u -m pig.align_strips --control cs2 --cs2-source cryotempo --use-atm --use-lvis \
  --asp-suffix _stac --start 2010-01-01 --end 2018-10-13 --parallel 3 --dem-id "@$PREIS2" \
  > "$LOG_DIR/stac_align_preis2.log" 2>&1 &
A2=$!
rc=0
wait "$A1" || rc=1
wait "$A2" || rc=1
N=$(ls pig/data/ASP_stac/asp_aligned/*-trans_reference-DEM.tif 2>/dev/null | wc -l)
log "aligned DEMs in ASP_stac: $N of $(wc -l < "$ALL") listed"
if [ "$N" -eq 0 ]; then
  echo ALIGN_STAC_FAILED_align
  exit 1
fi
echo ALIGN_STAC_DONE
