#!/usr/bin/env bash
# The all-source epoch graph at 125 m (2026-10-19): the 125 m raw stack resampled from the 2 m aligned DEMs (881
# strips incl. the 2024 STAC strips) and the 125 m altimetry, same recipe as the 250 m all3 graph.
# Sentinels: G125_DONE / G125_FAILED
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_VELOCITY=fused PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
echo "[$(date '+%F %T')] epoch graph 125 m, all sources + radar, 2010-2025"
# re-merge the four windows (the first merge cut 73-character dem_ids to the first window's 72)
PIG_END_TIME=2025-01-01 $PY -u -m pig.scripts.merge_raw_stacks --res 125 --out is2ctempo_all3 \
  --tags all3w@2010-01-01_2014-01-01 all3w@2014-01-01_2018-01-01 all3w@2018-01-01_2021-01-01 all3w@2021-01-01_2025-01-01 \
  --link-tag is2ctempo --link-window 2010-01-01_2024-01-10 > pig/logs/merge_125m_all3.log 2>&1 || { echo G125_FAILED_merge; exit 1; }
tail -2 pig/logs/merge_125m_all3.log
PIG_SOURCES=stac,nocorr PIG_END_TIME=2025-01-01 OMP_NUM_THREADS=16 $PY -u -m pig.build_epoch_graph --res 125 \
  --mode alt --tag is2ctempo_all3 --from-raw --retime-tides --alt-sources is2grid,eolis,ctempo,lvis,atm --radar \
  --basis hat --knot-years 1 --value-sigma 100 --replane --write-stack \
  > pig/logs/epoch_graph_125m_all3.log 2>&1 || { echo G125_FAILED; exit 1; }
tail -3 pig/logs/epoch_graph_125m_all3.log | cut -c1-300
echo "[$(date '+%F %T')] G125_DONE"
