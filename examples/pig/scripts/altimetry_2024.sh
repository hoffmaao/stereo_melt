#!/usr/bin/env bash
# 2024 altimetry epochs (EOLIS swath, ICESat-2 whole grid, CryoTEMPO POCA) on the canon grid, for the 2024 strips
# (PIG_END_TIME=2025-01-01 window: ERA5 cube era5_pressure_2010-01-01_2025-01-01.nc). Sentinel: ALT2024_DONE
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_END_TIME=2025-01-01 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
for s in eolis is2grid ctempo; do
  echo "[$(date '+%F %T')] $s"
  $PY -u -m pig.build_altimetry_stack --source $s --start 2024-01 --end 2024-12 --grid pig/processed/pig_stack_250m_is2ctempo_sheltilt_qcey_tilt_corrected_2010-01-01_2024-01-10.nc > pig/logs/alt2024_$s.log 2>&1 \
    && echo "  $(tail -n 1 pig/logs/alt2024_$s.log | cut -c1-200)" || echo "  FAILED $s"
done
echo ALT2024_DONE
