#!/usr/bin/env bash
# The melt of a sector prepared by sector_chain.sh, with the layer transport graph on 250 m cells in tiles, and the flotation form beside it on the same tiles (shelves/melt_tiles.py).
#   nohup setsid nice -n 5 bash shelves/scripts/sector_melt.sh ross_j9 rec imau 2009.0 2025.0 > shelves/ross_j9/logs/melt_rec.log 2>&1 < /dev/null &
# Arguments: shelf, tag, firn model whose change in time is out of the heights, first and last thickness knot (years). env WORKERS (3), THREADS (3), GPU (cuda:0), SPLITS (full: no halves), FORMS, RECIPE (slow | fast), CORE (100, fast 60: cells of a tile's own; the layer solve's factor grows with about the cube of a tile's cells).
# Last line: SECTOR_MELT_DONE | SECTOR_MELT_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; TAG=$2; FIRN=$3; T0=$4; T1=$5; PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt; P=$PWD/shelves/$SHELF/processed
export PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
G=$(ls -d "$P/${SHELF}_epoch_graph_250m_${TAG}_"*"_dfirn_${FIRN}_first" | head -n 1); K=$(ls "$GM/data/${SHELF}_full_${TAG}_graph_"*"_egm2_imau.npz" | head -n 1); NAME=${TAG}_$FIRN
T() { $PY -W ignore -m shelves.melt_tiles "$1" --shelf "$SHELF" --tag "$NAME" "${@:2}" || { echo "SECTOR_MELT_FAILED_$1"; exit 1; }; }
CORE=${CORE:-$([ "${RECIPE:-slow}" = fast ] && echo 60 || echo 100)}
T setup --recipe "${RECIPE:-slow}" --package "$K" --graph "$G" --eta "$P/${SHELF}_eta_field_250m_glen_m20_s3km.npz" --tide "$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz" --t-start "$T0" --t-end "$T1" --core "$CORE"
[ -e "$P/${SHELF}_melt_${NAME}_level.npz" ] || T level --threads 6 --nice 5
for halves in "full" "A B"; do                  # the maps first, then what their noise is
  [ "$halves" = "A B" ] && [ "${SPLITS:-full A B}" = full ] && break
  for f in ${FORMS:-layer floating}; do
    T run --form $f --splits $halves --workers "${WORKERS:-3}" --threads "${THREADS:-3}" --device "${GPU:-cuda:0}" --nice 5
    for s in $halves; do T join --form $f --split $s; done
  done
done
echo SECTOR_MELT_DONE
