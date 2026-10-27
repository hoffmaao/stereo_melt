#!/usr/bin/env bash
# Control caches + ASP alignment for strips over grounded ice only (2026-10-24), into data/ASP_ground (read with
# PIG_SOURCES=ground). Each era gets its production align flags (align_stac_strips.sh, align_stac_2024.sh):
# pre-IS2 CryoTEMPO + ATM + LVIS, IS2 era IS2 + CryoTEMPO + ATM + LVIS, 2024 IS2 + CryoTEMPO.
#
#   nohup setsid bash pig/scripts/align_ground_strips.sh <list stem> > pig/logs/align_ground_<stem>.log 2>&1 < /dev/null &
#
# <list stem> names pig/scripts/<stem>_{preis2,is2era,2024}.txt (e.g. ground_216). Waits for the download
# sentinel FETCH216_DONE when the stem is ground_216. Sentinels: ALIGN_GROUND_DONE / ALIGN_GROUND_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
STEM=${1:-ground_216}
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_END_TIME=2025-01-01 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
LOG_DIR=pig/logs
PRE=pig/scripts/${STEM}_preis2.txt; IS2=pig/scripts/${STEM}_is2era.txt; Y24=pig/scripts/${STEM}_2024.txt
ALL=$LOG_DIR/${STEM}_all.txt; SAT=$LOG_DIR/${STEM}_is2all.txt; AIR=$LOG_DIR/${STEM}_air.txt
cat "$PRE" "$IS2" "$Y24" | grep -v '^$' > "$ALL"
cat "$IS2" "$Y24" | grep -v '^$' > "$SAT"
cat "$PRE" "$IS2" | grep -v '^$' > "$AIR"
STRIPS=/wd2/projects/stereo_melt/data/REMA/strips
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

if [ "$STEM" = ground_216 ]; then
  until grep -q FETCH216_DONE "$LOG_DIR/fetch_ground_216.log" 2>/dev/null; do sleep 120; done
fi
n_on=0; while IFS= read -r id; do [ -s "$STRIPS/$id.tif" ] && n_on=$((n_on + 1)); done < "$ALL"
log "$n_on of $(wc -l < "$ALL") listed strips on disk"
[ "$n_on" -eq 0 ] && { echo ALIGN_GROUND_FAILED_download; exit 1; }

log "control caches: IS2 ($(wc -l < "$SAT")), CryoTEMPO ($(wc -l < "$ALL")), ATM + LVIS ($(wc -l < "$AIR"))"
$PY -u -m pig.cache_cryotempo --dem-id "@$ALL" > "$LOG_DIR/${STEM}_cache_cryotempo.log" 2>&1 &
PC=$!
$PY -u -m pig.cache_atm --dem-id "@$AIR" > "$LOG_DIR/${STEM}_cache_atm.log" 2>&1 &
PA=$!
$PY -u -m pig.cache_lvis --dem-id "@$AIR" > "$LOG_DIR/${STEM}_cache_lvis.log" 2>&1 &
PL=$!
$PY -u -m pig.cache_icesat2 --dem-id "@$SAT" > "$LOG_DIR/${STEM}_cache_is2.log" 2>&1 &
PI=$!
wait $PC; wait $PA; wait $PL      # a cache with no hits exits 1: align what has control
for f in cryotempo atm lvis; do log "cache $f: $(tail -n 1 "$LOG_DIR/${STEM}_cache_$f.log")"; done

log "align pre-IS2 ($(wc -l < "$PRE") strips)"
$PY -u -m pig.align_strips --control cs2 --cs2-source cryotempo --use-atm --use-lvis \
  --asp-suffix _ground --start 2010-01-01 --end 2018-10-13 --parallel 8 --dem-id "@$PRE" \
  > "$LOG_DIR/${STEM}_align_preis2.log" 2>&1 &
A1=$!
wait $PI
log "cache is2: $(tail -n 1 "$LOG_DIR/${STEM}_cache_is2.log")"
A2=; A3=
if [ -s "$IS2" ]; then
  log "align IS2 era ($(wc -l < "$IS2") strips)"
  $PY -u -m pig.align_strips --control is2+cs2 --cs2-source cryotempo --use-atm --use-lvis \
    --asp-suffix _ground --start 2018-10-13 --end 2024-01-10 --parallel 3 --dem-id "@$IS2" \
    > "$LOG_DIR/${STEM}_align_is2era.log" 2>&1 &
  A2=$!
fi
if [ -s "$Y24" ]; then
  log "align 2024 ($(wc -l < "$Y24") strips)"
  $PY -u -m pig.align_strips --control is2+cs2 --cs2-source cryotempo \
    --asp-suffix _ground --start 2024-01-10 --end 2025-01-01 --parallel 3 --dem-id "@$Y24" \
    > "$LOG_DIR/${STEM}_align_2024.log" 2>&1 &
  A3=$!
fi
for p in $A1 $A2 $A3; do wait "$p" || log "an align batch exited non-zero"; done
N=0; while IFS= read -r id; do [ -s "pig/data/ASP_ground/asp_aligned/$id-trans_reference-DEM.tif" ] && N=$((N + 1)); done < "$ALL"
log "aligned: $N of $(wc -l < "$ALL")"
[ "$N" -eq 0 ] && { echo ALIGN_GROUND_FAILED_align; exit 1; }
echo ALIGN_GROUND_DONE
