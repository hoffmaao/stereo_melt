#!/usr/bin/env bash
# 125 m raw stack over 2010-2025 from every aligned root (production + ASP_stac incl. the 2024 PGC strips +
# ASP_nocorr incl. nocorr50), built in four time windows in parallel and merged as is2ctempo_all3 (2026-10-19).
# Sentinels: S125_DONE / S125_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_VELOCITY=fused PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj PIG_SOURCES=stac,nocorr
log() { echo "[$(date '+%F %T')] $*"; }
WINS="2010-01-01_2014-01-01 2014-01-01_2018-01-01 2018-01-01_2021-01-01 2021-01-01_2025-01-01"
for w in $WINS; do
  s=${w%_*}; e=${w#*_}
  PIG_START_TIME=$s PIG_END_TIME=$e OMP_NUM_THREADS=2 $PY -u -m pig.build_stack --res 125 --tag all3w \
    > pig/logs/build_stack_125m_all3w_$w.log 2>&1 &
done
wait
for w in $WINS; do
  [ -s pig/processed/pig_stack_125m_all3w_$w.nc ] || { log "missing window $w"; echo S125_FAILED_build; exit 1; }
  log "$w: $(grep -E 'strips' pig/logs/build_stack_125m_all3w_$w.log | tail -n 1 | cut -c1-160)"
done
echo S125_BUILT
