#!/usr/bin/env bash
# A sector of a big shelf, from its raw 250 m stack to graph_melt's package, by the recipe of beardmore_chain.sh for ice far from grounded control: every strip with a free
# plane (datums come from the altimetry in the epoch graph), exact geoid, IMAU firn whose change in time is out of the heights before the levels are solved, MEaSUREs velocity
# smoothed over 0.15 of the distance to the edge (3-12 km, shelves/velocity.py; SMOOTH=2000 GROW= for a 2 km Gaussian), viscosity from Glen's law at -20 C, tiles for the melt solve. No mean dynamic topography. A stage whose output exists is skipped.
#
#   cd /wd2/projects/stereo_melt/examples
#   nohup setsid nice -n 5 bash shelves/scripts/sector_chain.sh ross_j9 rec is2grid,ctempo > shelves/ross_j9/logs/chain_rec.log 2>&1 < /dev/null &
#
# Arguments: shelf, tag of the raw stack, altimetry sources. Last line: SECTOR_CHAIN_DONE | SECTOR_CHAIN_FAILED_<stage>
# Shelves of the Amundsen Sea (shelf_chain.sh): OCEAN=1 (a cell that was open water in the strips is no shelf), CUT= (CryoSat-2's passes in one piece), SMOOTH=0 GROW= (the fused velocity as it is).
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; TAG=$2; ALT=$3; SMOOTH=${SMOOTH:-3000}; GROW=${GROW-0.15 12000}; CURV=${CURV:-2}; CUT=${CUT-0.15}
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
B=shelves/$SHELF; case $SHELF in *_p[0-9]) B=shelves/${SHELF%_p?}/parts/$SHELF ;; esac; L=$B/logs; P=$B/processed; S=$P/${SHELF}_stack_250m_$TAG
W=$(ls "$S"_2*.nc | head -n 1 | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}_[0-9]{4}-[0-9]{2}-[0-9]{2}')
log() { echo "[$(date '+%F %T')] $*"; }
stage() {                                        # stage <name> <output or "-"> <threads> <module and flags>
  local name=$1 out=$2 n=$3; shift 3
  [ -e "$out" ] && { log "$name: $(basename "$out") exists"; return; }
  log "$name"
  OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n $PY -W ignore -u "$@" > "$L/${name}_$TAG.log" 2>&1 || { tail -n 5 "$L/${name}_$TAG.log"; echo "SECTOR_CHAIN_FAILED_$name"; exit 1; }
  grep "^wrote" "$L/${name}_$TAG.log" | tail -n 1
}
stage correct_stack "${S}_corrected_$W.nc" 1 -m shelves.correct_stack --shelf "$SHELF" --tag "$TAG" --workers 6
stage min_extent "$P/${SHELF}_min_extent_250m_${TAG}_corrected_$W.nc" 4 -m shelves.build_min_extent_mask --shelf "$SHELF" --tag "${TAG}_corrected" $([ -n "${OCEAN:-}" ] || echo --no-ocean-test)
stage viscosity "$P/${SHELF}_eta_field_250m_glen_m20_s3km.npz" 4 -m shelves.glen_eta_field --shelf "$SHELF" --tag "$TAG"
for s in ${ALT//,/ }; do
  have=$(ls "$P/${SHELF}_altstack_250m_${TAG}_${s}_"[0-9]*.nc 2> /dev/null | head -n 1)
  [ "$s" = eolis ] && [ -z "$have" ] && [ -n "${EOLIS_LOG:-}" ] && until grep -q "EOLIS_DONE\|Error" "$EOLIS_LOG"; do sleep 20; done       # shelves/fetch_eolis.py is still filling the store
  stage "alt_$s" "${have:--}" 1 -m shelves.build_altimetry_stack --shelf "$SHELF" --tag "$TAG" --source "$s" --workers 6 --chunk 12
done
[ -e "$B/data/opr_picks.parquet" ] && RADAR=${RADAR-1} || RADAR=     # thickness from the sounders (radar_irmcr2.py), where a flight crossed; RADAR= leaves it out
LABEL=alt_${ALT//,/_}${RADAR:+_radar}_hat1y_c${CURV}_v100_replane_loose10m0.0005${CUT:+_cut_ctempo${CUT}m}; T=${TAG}_graph_$LABEL; G=$P/${SHELF}_epoch_graph_250m_${TAG}_$LABEL
stage graph "$P/${SHELF}_stack_250m_${T}_$W.nc" 8 -m shelves.build_epoch_graph --shelf "$SHELF" --tag "$TAG" --alt-sources "$ALT" $([ -n "$RADAR" ] || echo --no-radar) --curv-sigma "$CURV" \
  --loose-strips 10 5e-4 ${CUT:+--cut ctempo --cut-ez $CUT} --solver direct
stage verdicts "$P/${SHELF}_stack_250m_${T}_vg500_$W.nc" 4 -m shelves.write_graph_verdicts --shelf "$SHELF" --tag "$TAG" --label "$LABEL"
K=$GM/data/${SHELF}_full_${T}_vg500_v$([ -n "$GROW" ] && echo grow || echo "$SMOOTH").npz
stage package "$K" 4 -m shelves.export_melt_inputs --shelf "$SHELF" --tag "${T}_vg500" --extent-tag "${TAG}_corrected" --velocity-smooth "$SMOOTH" ${GROW:+--velocity-grow $GROW} --out "$K"
stage tide "$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz" 4 $GM/examples/pig/export_tide_layer.py --package "$K" --graph "$PWD/$G" \
  --era5 "$PWD/$B/data/climate/era5_pressure_$W.nc" --out "$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz"
stage static_fields "$PWD/${G}_egm2_imau" 4 -m shelves.static_fields --shelf "$SHELF" --graph "$PWD/$G" --package "$K" --firn imau --label egm2_imau
for m in ${FIRN:-imau gemb}; do                  # the firn's change comes out BEFORE the levels are solved (graph_resolve.py says why)
  stage "firn_$m" "${G}_egm2_imau_dfirn_$m" 4 -m shelves.firn_changes --graph "$PWD/${G}_egm2_imau" --model "$m" --label "dfirn_$m"
  stage "graph_$m" "${G}_egm2_imau_dfirn_${m}_first" 8 -m shelves.graph_resolve --graph "$PWD/${G}_egm2_imau_dfirn_$m" --label first
done
echo SECTOR_CHAIN_DONE
