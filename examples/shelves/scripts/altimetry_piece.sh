#!/usr/bin/env bash
# Melt of a piece of a big shelf from ICESat-2 and CryoSat-2 alone, on 500 m cells (shelves/ross_sectors.py says why): grid with the REMA mosaic, ERA5, passes, epoch graph, exact geoid and firn,
# package with the smoothed MEaSUREs velocity, viscosity. The stages are sector_chain.sh's; the mosaic (the "strip" of the graph) weighs on nothing. The melt solve: altimetry_melt.sh.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid nice -n 8 bash shelves/scripts/altimetry_piece.sh ross_p07 > shelves/logs/piece_ross_p07.log 2>&1 < /dev/null &
# env WORKERS (4). Last line: PIECE_DONE | PIECE_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; TAG=alt; RES=500; ALT=is2grid,ctempo; CURV=2; N=${WORKERS:-4}
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
B=shelves/ross/sectors/$SHELF; L=$B/logs; P=$B/processed; S=$P/${SHELF}_stack_${RES}m_$TAG; W=2010-01-01_2025-01-01; mkdir -p $L
log() { echo "[$(date '+%F %T')] $*"; }
stage() {                                        # stage <name> <output or "-"> <threads> <module and flags>
  local name=$1 out=$2 n=$3; shift 3
  [ -e "$out" ] && { log "$name: $(basename "$out") exists"; return; }
  log "$name"
  OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n $PY -W ignore -u "$@" > "$L/${name}_$TAG.log" 2>&1 || { tail -n 5 "$L/${name}_$TAG.log"; echo "PIECE_FAILED_$name"; exit 1; }
  grep "^wrote" "$L/${name}_$TAG.log" | tail -n 1
}
stage climate "$B/data/climate/era5_pressure_$W.nc" 1 -m shelves.cache_climate --shelf "$SHELF"
stage grid "${S}_$W.nc" 1 -m shelves.ross_sectors stack --shelf "$SHELF" --tag $TAG --res $RES
stage correct_stack "${S}_corrected_$W.nc" 1 -m shelves.correct_stack --shelf "$SHELF" --tag $TAG --res $RES --workers 1
stage min_extent "$P/${SHELF}_min_extent_${RES}m_${TAG}_corrected_$W.nc" 2 -m shelves.build_min_extent_mask --shelf "$SHELF" --tag ${TAG}_corrected --res $RES --no-ocean-test
stage viscosity "$P/${SHELF}_eta_field_250m_glen_m20_s3km.npz" 2 -m shelves.glen_eta_field --shelf "$SHELF" --tag $TAG --res $RES
for s in ${ALT//,/ }; do
  have=$(ls "$P/${SHELF}_altstack_${RES}m_${TAG}_${s}_"[0-9]*.nc 2> /dev/null | head -n 1)
  stage "alt_$s" "${have:--}" 1 -m shelves.build_altimetry_stack --shelf "$SHELF" --tag $TAG --source "$s" --res $RES --workers "$N" --chunk 12
done
LABEL=alt_${ALT//,/_}_hat1y_c${CURV}_v100_replane_loose10m0.0005_cut_ctempo0.15m_blind_strip; T=${TAG}_graph_$LABEL; G=$P/${SHELF}_epoch_graph_${RES}m_${TAG}_$LABEL
stage graph "$P/${SHELF}_stack_${RES}m_${T}_$W.nc" 4 -m shelves.build_epoch_graph --shelf "$SHELF" --tag $TAG --res $RES --alt-sources $ALT --no-radar --curv-sigma $CURV \
  --loose-strips 10 5e-4 --cut ctempo --cut-ez 0.15 --withhold strip --solver direct
K=$GM/data/${SHELF}_full_${RES}m_${T}_vgrow.npz
stage package "$K" 2 -m shelves.export_melt_inputs --shelf "$SHELF" --tag "$T" --res $RES --extent-tag ${TAG}_corrected --velocity-smooth 3000 --velocity-grow 0.15 12000 --out "$K"
stage tide "$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz" 2 $GM/examples/pig/export_tide_layer.py --package "$K" --graph "$PWD/$G" \
  --era5 "$PWD/$B/data/climate/era5_pressure_$W.nc" --out "$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz"
stage static_fields "$PWD/${G}_egm2_imau" 2 -m shelves.static_fields --shelf "$SHELF" --graph "$PWD/$G" --package "$K" --firn imau --label egm2_imau
stage firn "${G}_egm2_imau_dfirn_imau" 2 -m shelves.firn_changes --graph "$PWD/${G}_egm2_imau" --model imau --label dfirn_imau
stage graph_firn "${G}_egm2_imau_dfirn_imau_first" 4 -m shelves.graph_resolve --graph "$PWD/${G}_egm2_imau_dfirn_imau" --label first
echo PIECE_DONE
