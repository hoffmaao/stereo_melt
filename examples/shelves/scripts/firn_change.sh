#!/usr/bin/env bash
# The heights of a shelf without another firn model's change with time, and the levels solved again on them: <graph>_egm2_imau_dfirn_<model>_first (shelves/firn_changes.py, shelves/graph_resolve.py),
# as scripts/sector_chain.sh does for IMAU-FDM. One shelf (or part) after the other.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid bash shelves/scripts/firn_change.sh gemb venable getz_p1 > shelves/logs/firn_change_1.log 2>&1 < /dev/null &
cd /wd2/projects/stereo_melt/examples
MODEL=$1; shift; TAG=${TAG:-d16}; PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
log() { echo "[$(date '+%F %T')] $*"; }
for s in "$@"; do
  B=shelves/$s; case $s in *_p[0-9]) B=shelves/${s%_p?}/parts/$s ;; esac; L=$B/logs
  G=$(ls -d "$PWD/$B/processed/${s}_epoch_graph_250m_${TAG}_"*_egm2_imau | head -n 1); [ -n "$G" ] || { log "$s: no graph"; continue; }
  [ -e "${G}_dfirn_${MODEL}_first" ] && { log "$s: done before"; continue; }
  [ -e "${G}_dfirn_$MODEL" ] || { log "$s: heights without ${MODEL}'s change"; OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 nice -n "${NICE:-2}" $PY -W ignore -m shelves.firn_changes --graph "$G" --model "$MODEL" --label "dfirn_$MODEL" > "$L/firn_${MODEL}_$TAG.log" 2>&1 || { log "$s: firn_changes failed"; continue; }; }
  log "$s: levels"
  OMP_NUM_THREADS=${THREADS:-8} OPENBLAS_NUM_THREADS=${THREADS:-8} nice -n "${NICE:-2}" $PY -W ignore -m shelves.graph_resolve --graph "${G}_dfirn_$MODEL" --label first > "$L/graph_${MODEL}_$TAG.log" 2>&1 || { log "$s: graph_resolve failed"; continue; }
  log "$s: $(grep "^wrote" "$L/graph_${MODEL}_$TAG.log" | tail -n 1 | sed 's/.*processed.//' | cut -c1-200)"
done
echo FIRN_CHANGE_ENDED
