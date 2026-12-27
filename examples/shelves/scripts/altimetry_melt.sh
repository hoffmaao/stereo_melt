#!/usr/bin/env bash
# Melt of a piece prepared by altimetry_piece.sh, from ICESat-2 and CryoSat-2 alone on 500 m cells: flotation on 1 km cells for the prior's width, then the layer transport graph in tiles of 60 km.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid nice -n 6 bash shelves/scripts/altimetry_melt.sh ross_p07 > shelves/logs/melt_ross_p07.log 2>&1 < /dev/null &
# env WORKERS (2), THREADS (3), GPU (cuda:0), FORM (layer), T0 (2011), T1 (2025). Last line: PIECE_MELT_DONE | PIECE_MELT_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt; P=$PWD/shelves/ross/sectors/$SHELF/processed
export PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
G=$(ls -d "$P/${SHELF}_epoch_graph_500m_alt_"*"_dfirn_imau_first" | head -n 1); K=$(ls "$GM/data/${SHELF}_full_500m_alt_graph_"*"_egm2_imau.npz" | head -n 1)
T() { $PY -W ignore -m shelves.melt_tiles "$1" --shelf "$SHELF" --tag alt_imau "${@:2}" || { echo "PIECE_MELT_FAILED_$1"; exit 1; }; }
[ -e "$P/${SHELF}_melt_alt_imau.json" ] || T setup --recipe slow --package "$K" --graph "$G" --eta "$P/${SHELF}_eta_field_250m_glen_m20_s3km.npz" --tide "$GM/data/external/${SHELF}_tide_layer_cats2008_alt.npz" \
  --t-start "${T0:-2011}" --t-end "${T1:-2025}" --altimetry-alone --core 120 --margin 12
[ -e "$P/${SHELF}_melt_alt_imau_level.npz" ] || T level --threads "${THREADS:-3}" --nice 0
T run --form "${FORM:-layer}" --splits full --workers "${WORKERS:-2}" --threads "${THREADS:-3}" --device "${GPU:-cuda:0}" --nice 0
T join --form "${FORM:-layer}" --split full
echo PIECE_MELT_DONE
