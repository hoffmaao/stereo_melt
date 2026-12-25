#!/usr/bin/env bash
# Beardmore sector of the Ross Ice Shelf, from the recovered 250 m stack (shelves.adopt_stack) to graph_melt's package: corrections,
# minimum extent, altimetry epochs, epoch graph, verdicts, package with a smoothed velocity, tide layer, exact geoid and firn, and for each
# firn model its change in time out of the heights and the levels solved again. Static MEaSUREs velocity, no mean dynamic topography (DTU22
# stops at 79 S), no radar. A stage whose output exists is skipped. ALT_TAG rec2: altimetry with CryoSat-2's own tide and barometer (rec: taken out twice).
# ALT=is2grid,ctempo,glas,atm TIDE_TAG=rec_is2 SMOOTH=3000 GROW="0.15 12000": ICESat-2 over the shelf too (its cells enter the melt solve) and MEaSUREs smoothed as in sector_chain.sh.
#
#   cd /wd2/projects/stereo_melt/examples
#   nohup setsid nice -n 10 bash shelves/scripts/beardmore_chain.sh > shelves/beardmore_shelf/logs/chain_rec.log 2>&1 < /dev/null &
#
# Last line: BEARDMORE_CHAIN_DONE | BEARDMORE_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=beardmore_shelf; TAG=${TAG:-rec}; ALT_TAG=${ALT_TAG:-rec2}; ALT=${ALT:-is2ground,ctempo,glas,atm}; SMOOTH=${SMOOTH:-2000}; GROW=${GROW:-}; TIDE_TAG=${TIDE_TAG:-$TAG}; CURV=${CURV:-2}; W=2009-01-01_2024-01-10
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
B=shelves/$SHELF; L=$B/logs; P=$B/processed; S=$P/${SHELF}_stack_250m_$TAG
log() { echo "[$(date '+%F %T')] $*"; }
stage() {                                        # stage <name> <output or "-"> <threads> <module and flags>
  local name=$1 out=$2 n=$3; shift 3
  [ -e "$out" ] && { log "$name: $(basename "$out") exists"; return; }
  log "$name"
  OPENBLAS_NUM_THREADS=$n OMP_NUM_THREADS=$n $PY -u "$@" > "$L/${name}_$TAG.log" 2>&1 || { tail -n 5 "$L/${name}_$TAG.log"; echo "BEARDMORE_CHAIN_FAILED_$name"; exit 1; }
  grep "^wrote" "$L/${name}_$TAG.log" | tail -n 1
}
while pgrep -f "shelves.correct_stack --shelf $SHELF --tag $TAG" > /dev/null; do sleep 15; done
stage correct_stack "${S}_corrected_$W.nc" 1 -m shelves.correct_stack --shelf $SHELF --tag "$TAG" --workers 5
stage min_extent "$P/${SHELF}_min_extent_250m_${TAG}_corrected_$W.nc" 4 -m shelves.build_min_extent_mask --shelf $SHELF --tag "${TAG}_corrected" --no-ocean-test
for s in ${ALT//,/ }; do
  while pgrep -f "shelves.build_altimetry_stack --shelf $SHELF --tag $TAG --source $s " > /dev/null; do sleep 15; done
  have=$(ls "$P/${SHELF}_altstack_250m_${ALT_TAG}_${s}_"[0-9]*.nc 2> /dev/null | head -n 1)
  stage "alt_$s" "${have:--}" 1 -m shelves.build_altimetry_stack --shelf $SHELF --tag "$TAG" --out-tag "$ALT_TAG" --source "$s" --end 2024-01 --workers 5 --chunk 12
done
# pc_align left tilts of 1-8 m per 10 km on this flat, featureless ice: every strip gets a free plane. CryoSat-2's return
# point sits 0.4 m high on the sloping grounded ice and not on the shelf: its passes are cut at the grounding line, and over the shelf each gets an offset of
# 0.15 m: passes scatter by 0.08-0.11 m once the tide is right, and passes within a month share about half of that variance. ATM (one flight) is kept out for scoring.
LABEL=alt_${ALT//,/_}_hat1y_c${CURV}_v100_replane_loose10m0.0005_cut_ctempo0.15m_blind_atm_owntide; T=${TAG}_graph_$LABEL; G=$P/${SHELF}_epoch_graph_250m_${TAG}_$LABEL
stage graph "$P/${SHELF}_stack_250m_${T}_$W.nc" 8 -m shelves.build_epoch_graph --shelf $SHELF --tag "$TAG" --alt-tag "$ALT_TAG" --alt-sources "$ALT" --no-radar --curv-sigma "$CURV" \
  --loose-strips 10 5e-4 --cut ctempo --cut-ez 0.15 --withhold atm --solver direct --suffix owntide ${REUSE:+--reuse "$REUSE"}
stage verdicts "$P/${SHELF}_stack_250m_${T}_vg500_$W.nc" 4 -m shelves.write_graph_verdicts --shelf $SHELF --tag "$TAG" --label "$LABEL"
K=$GM/data/${SHELF}_full_${T}_vg500_v$([ -n "$GROW" ] && echo grow || echo "$SMOOTH").npz
stage package "$K" 4 -m shelves.export_melt_inputs --shelf $SHELF --tag "${T}_vg500" --extent-tag "${TAG}_corrected" --velocity-smooth "$SMOOTH" ${GROW:+--velocity-grow $GROW} --out "$K"
stage tide "$GM/data/external/${SHELF}_tide_layer_cats2008_$TIDE_TAG.npz" 4 $GM/examples/pig/export_tide_layer.py --package "$K" --graph "$PWD/$G" \
  --era5 "$PWD/$B/data/climate/era5_pressure_$W.nc" --out "$GM/data/external/${SHELF}_tide_layer_cats2008_$TIDE_TAG.npz"
stage static_fields "$PWD/${G}_egm2_imau" 4 -m shelves.static_fields --shelf $SHELF --graph "$PWD/$G" --package "$K" --firn imau --label egm2_imau
for m in ${FIRN:-imau gemb}; do                  # the firn's change comes out BEFORE the levels are solved (graph_resolve.py says why)
  stage "firn_$m" "${G}_egm2_imau_dfirn_$m" 4 -m shelves.firn_changes --graph "$PWD/${G}_egm2_imau" --model $m --label dfirn_$m
  stage "graph_$m" "${G}_egm2_imau_dfirn_${m}_first" 8 -m shelves.graph_resolve --graph "$PWD/${G}_egm2_imau_dfirn_$m" --label first
done
echo BEARDMORE_CHAIN_DONE
