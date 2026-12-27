#!/usr/bin/env bash
# What each shelf needs beside its strips and the shared point stores: the ERA5 pressure series at its centre and the REMA mosaic tiles of the rock control.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid nice -n 10 bash shelves/scripts/prepare_all.sh > shelves/logs/prepare_all.log 2>&1 < /dev/null &
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
for s in ${SHELVES:-dotson_crosson getz cosgrove abbot venable stange bach george_vi wilkins}; do
  mkdir -p shelves/$s/logs
  ls shelves/$s/data/climate/era5_pressure_*.nc > /dev/null 2>&1 || $PY -W ignore -m shelves.cache_climate --shelf $s > shelves/$s/logs/cache_climate.log 2>&1
  $PY -W ignore -m shelves.cache_rema_mosaic --shelf $s > shelves/$s/logs/cache_rema_mosaic.log 2>&1
  echo "[$(date '+%F %T')] $s: $(ls shelves/$s/data/climate/*.nc 2> /dev/null | wc -l) pressure series, $(ls shelves/$s/data/rema_mosaic/*_dem.tif 2> /dev/null | wc -l) mosaic tiles"
done
echo "PREPARE_ALL_DONE $(date '+%F %T')"
