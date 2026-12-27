#!/usr/bin/env bash
# Control caches + ASP alignment for the 33 PGC 2024-release strips that reach the PIG shelf and grounded ice
# (scripts/stac_strips_2024.txt, from the 2026-10-17 inventory new_strips_2026_10_17.csv). Same recipe as
# align_stac_strips.sh's IS2 era, with the window opened to 2025 (PIG_END_TIME); lands in data/ASP_stac, read with
# PIG_SOURCES=stac. Canon-window runs are unaffected: build_stack filters strips by the window.
#
#   nohup setsid bash examples/pig/scripts/align_stac_2024.sh > examples/pig/logs/align_stac_2024.log 2>&1 < /dev/null &
#
# Sentinels: ALIGN_2024_DONE / ALIGN_2024_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_END_TIME=2025-01-01 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
LOG_DIR=pig/logs
LIST=pig/scripts/stac_strips_2024.txt
log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "control caches for $(wc -l < $LIST) strips: IS2, CryoTEMPO"
$PY -u -m pig.cache_icesat2 --dem-id "@$LIST" > "$LOG_DIR/stac2024_cache_is2.log" 2>&1 &
P1=$!
$PY -u -m pig.cache_cryotempo --dem-id "@$LIST" > "$LOG_DIR/stac2024_cache_cryotempo.log" 2>&1 &
P2=$!
wait $P1; wait $P2
for f in is2 cryotempo; do log "cache $f: $(tail -n 1 "$LOG_DIR/stac2024_cache_$f.log")"; done

# pc_align is CPU-heavy: wait for the LADDIE ensemble to free the cores
while pgrep -f LADDIE_program >/dev/null; do sleep 120; done
log "align 2024 strips"
$PY -u -m pig.align_strips --control is2+cs2 --cs2-source cryotempo \
  --asp-suffix _stac --start 2024-01-10 --end 2025-01-01 --parallel 6 --dem-id "@$LIST" \
  > "$LOG_DIR/stac2024_align.log" 2>&1 || log "align exited non-zero"
N=0
while IFS= read -r id; do [ -s "pig/data/ASP_stac/asp_aligned/$id-trans_reference-DEM.tif" ] && N=$((N + 1)); done < $LIST
log "aligned: $N of $(wc -l < $LIST)"
[ "$N" -eq 0 ] && { echo ALIGN_2024_FAILED_align; exit 1; }
echo ALIGN_2024_DONE
