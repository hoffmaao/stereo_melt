#!/usr/bin/env bash
# Altimetry epochs on the 125 m grid, 2010-2024 incl. the 2024 control (ICESat-2 grid, EOLIS swath, CryoTEMPO POCA,
# LVIS, ATM), tag is2ctempo_all3 (2026-10-19). Same periods as the 250 m set. Sentinel: ALT125_DONE
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_END_TIME=2025-01-01 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
G=pig/processed/pig_stack_125m_is2ctempo_tilt_corrected_2010-01-01_2024-01-10.nc
one() { $PY -u -m pig.build_altimetry_stack --res 125 --tag is2ctempo_all3 --grid $G --source $1 --start $2 --end $3 \
          > pig/logs/alt125_$1_$2_$3.log 2>&1 && echo "  ok $1 $2..$3: $(tail -n 1 pig/logs/alt125_$1_$2_$3.log | cut -c1-160)" \
          || echo "  FAILED $1 $2..$3"; }
lane1() { one is2grid 2018-10 2024-01; one is2grid 2024-01 2024-12; one lvis 2011-10 2015-10; one atm 2010-10 2019-11; }
lane2() { one eolis 2010-12 2012-12; one eolis 2013-01 2015-03; one eolis 2015-04 2017-06; one eolis 2024-01 2024-12; }
lane3() { one eolis 2017-07 2019-09; one eolis 2019-10 2021-12; one eolis 2022-01 2024-01; }
lane4() { one ctempo 2010-01 2024-01; one ctempo 2024-01 2024-12; }
lane1 & lane2 & lane3 & lane4 & wait
echo ALT125_DONE
