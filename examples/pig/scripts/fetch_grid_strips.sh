#!/usr/bin/env bash
# Download the strips over the stack grid that we never fetched (2026-10-24): the 216 grounded-only strips that
# share grounded ice with shelf strips first, then every other AOI strip still missing. Sentinels in the logs:
# FETCH216_DONE / FETCHREST_DONE (non-zero exit = strips still missing; listed at the end of each log).
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
$PY -u -m pig.scripts.fetch_stac_ids --dem-id @pig/scripts/ground_strips_216.txt --workers 4 > pig/logs/fetch_ground_216.log 2>&1
echo "FETCH216_DONE rc=$?" >> pig/logs/fetch_ground_216.log
$PY -u -m pig.scripts.fetch_stac_ids --workers 4 > pig/logs/fetch_grid_rest.log 2>&1
echo "FETCHREST_DONE rc=$?" >> pig/logs/fetch_grid_rest.log
