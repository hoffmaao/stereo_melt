#!/usr/bin/env bash
# The 2024 PGC strips into the all-source epoch graph (2026-10-17): 2024-only raw stack (ASP_stac) -> merged onto
# is2ctempo_all2 as is2ctempo_all3 (2010-01-01_2025-01-01) -> the all2 graph recipe over the extended window.
# Waits for align_stac_2024.sh and altimetry_2024.sh. Sentinels: G2024_DONE / G2024_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_VELOCITY=fused PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
P=pig/processed
log() { echo "[$(date '+%F %T')] $*"; }
until grep -qE "ALIGN_2024_(DONE|FAILED)" pig/logs/align_stac_2024.log && grep -q ALT2024_DONE pig/logs/altimetry_2024.log; do sleep 120; done
grep -q ALIGN_2024_DONE pig/logs/align_stac_2024.log || { echo G2024_FAILED_align; exit 1; }
log "$(grep aligned: pig/logs/align_stac_2024.log)"

log "2024-only raw stack (ASP_stac, window 2024-01-10 .. 2025-01-01)"
PIG_SOURCES=stac PIG_START_TIME=2024-01-10 PIG_END_TIME=2025-01-01 $PY -u -m pig.build_stack --res 250 --tag stac2024 \
  > pig/logs/build_stack_250m_stac2024.log 2>&1 || { echo G2024_FAILED_build; exit 1; }

log "merge onto is2ctempo_all2 -> is2ctempo_all3"
PIG_END_TIME=2025-01-01 $PY -u -m pig.scripts.merge_raw_stacks \
  --tags is2ctempo_all2@2010-01-01_2024-01-10 stac2024@2024-01-10_2025-01-01 --out is2ctempo_all3 \
  --link-window 2010-01-01_2024-01-10 > pig/logs/merge_all3.log 2>&1 || { echo G2024_FAILED_merge; exit 1; }
tail -3 pig/logs/merge_all3.log
ln -sfn pig_min_extent_250m_is2ctempo_sheltilt_qcey_2010-01-01_2024-01-10.nc \
  $P/pig_min_extent_250m_is2ctempo_all3_tidetime_2010-01-01_2025-01-01.nc

log "epoch graph, all sources + radar, 2010-2025"
PIG_SOURCES=stac,nocorr PIG_END_TIME=2025-01-01 OMP_NUM_THREADS=16 $PY -u -m pig.build_epoch_graph --mode alt \
  --tag is2ctempo_all3 --from-raw --retime-tides --alt-sources is2grid,eolis,ctempo,lvis,atm --radar \
  --basis hat --knot-years 1 --value-sigma 100 --replane --write-stack \
  > pig/logs/epoch_graph_all3_2024.log 2>&1 || { echo G2024_FAILED_graph; exit 1; }
tail -3 pig/logs/epoch_graph_all3_2024.log | cut -c1-300
echo G2024_DONE
