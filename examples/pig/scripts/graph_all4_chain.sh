#!/usr/bin/env bash
# Every catalog strip over the grid into the all-source epoch graph (2026-10-27): the groundall raw stack
# (ASP_ground aligned + ASP_nocorrground no-control strips, built with PIG_SOURCES=ground,nocorrground) merged onto
# is2ctempo_all3 as is2ctempo_all4, then the all3 graph recipe. No overlap cut: trunk-only strips enter as they are.
# Waits for the groundall build_stack. Sentinels: GALL4_DONE / GALL4_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_VELOCITY=fused PIG_END_TIME=2025-01-01 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
P=pig/processed; W=2010-01-01_2025-01-01
log() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "pig.build_stack --res 250 --tag groundall" > /dev/null; do sleep 300; done
[ -s $P/pig_stack_250m_groundall_$W.nc ] || { echo GALL4_FAILED_build; exit 1; }
log "$(grep -E 'wrote|epochs' pig/logs/build_stack_250m_groundall.log | tail -2)"

log "merge groundall onto is2ctempo_all3 -> is2ctempo_all4"
$PY -u -m pig.scripts.merge_raw_stacks --tags is2ctempo_all3 groundall --out is2ctempo_all4 \
  --link-window 2010-01-01_2024-01-10 > pig/logs/merge_all4.log 2>&1 || { echo GALL4_FAILED_merge; exit 1; }
tail -3 pig/logs/merge_all4.log
ln -sfn pig_min_extent_250m_is2ctempo_sheltilt_qcey_2010-01-01_2024-01-10.nc \
  $P/pig_min_extent_250m_is2ctempo_all4_tidetime_$W.nc

log "epoch graph, all sources + radar, 2010-2025"
PIG_SOURCES=stac,nocorr,ground,nocorrground OMP_NUM_THREADS=16 $PY -u -m pig.build_epoch_graph --mode alt \
  --tag is2ctempo_all4 --from-raw --retime-tides --alt-sources is2grid,eolis,ctempo,lvis,atm --radar \
  --basis hat --knot-years 1 --value-sigma 100 --replane --write-stack \
  > pig/logs/epoch_graph_all4.log 2>&1 || { echo GALL4_FAILED_graph; exit 1; }
tail -3 pig/logs/epoch_graph_all4.log | cut -c1-300
echo GALL4_DONE
