#!/usr/bin/env bash
# Every Amundsen and Bellingshausen shelf's strips at 16 m (shelves.fetch_strips), one shelf after another; a strip that two shelves share is
# fetched once. Resumable. About 15,000 strips, 120 GB.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid nice -n 10 bash shelves/scripts/fetch_all_strips.sh > shelves/logs/fetch_all_strips.log 2>&1 < /dev/null &
cd /wd2/projects/stereo_melt/examples
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
for s in ${SHELVES:-thwaites dotson_crosson cosgrove venable getz abbot stange bach george_vi wilkins}; do
  echo "[$(date '+%F %T')] $s"
  $PY -W ignore -m shelves.fetch_strips --shelf "$s" --workers "${WORKERS:-8}" 2>&1 | grep -v "gmt:"
done
echo "FETCH_ALL_DONE $(date '+%F %T')"
