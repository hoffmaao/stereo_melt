#!/bin/bash
# The two halves of every shelf on the level run's wide cells, for the noise part of the error map (shelves.melt_tiles halves, shelves.melt_error): one shelf at a time, as soon as its recipe is chosen.
#   nohup setsid bash shelves/scripts/region_halves.sh SHELF ... >> shelves/logs/region_halves.log 2>&1 < /dev/null &        # from examples/; THREADS (3 per half), NICE (6), TAG (d16)
cd "$(dirname "$0")/../.." || exit 1
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; TAG=${TAG:-d16}_imau
export OMP_NUM_THREADS=${THREADS:-3} PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
base() { case $1 in *_p[0-9]) echo "shelves/${1%_p?}/parts/$1" ;; *) echo "shelves/$1" ;; esac; }
todo=("$@")
while [ ${#todo[@]} -gt 0 ]; do
  later=()
  for s in "${todo[@]}"; do
    P=$(base "$s")/processed/${s}_melt_$TAG
    if [ -e "$P.json" ] && [ -e "${P}_level.npz" ]; then
      $PY -W ignore -m shelves.melt_tiles halves --shelf "$s" --tag "$TAG" --threads "${THREADS:-3}" --nice "${NICE:-6}" >> "$(base "$s")/logs/halves_$TAG.log" 2>&1 && log "$s: halves done" || log "$s: halves failed"
    else
      later+=("$s")
    fi
  done
  todo=("${later[@]}")
  [ ${#todo[@]} -gt 0 ] && sleep 120
done
log REGION_HALVES_ENDED
