#!/usr/bin/env bash
# A shelf's melt from its epoch graph (graph_melt run_trunk.py), with Pine Island's settings (pig/scripts/shelf500_layer_chain.sh):
# package, tide layer, a flotation run (its melt sets the local width of the prior), flotation once more with that prior (the comparison), and the
# layer transport graph: the surface read through the stresses of the ice, no flotation assumed, one melt map fixed in space, relief that rides on the
# surface as an own unknown; the full record and two halves of the strips, whose half difference is the noise. CryoSat-2 sets datums only.
#
#   cd /wd2/projects/stereo_melt/examples
#   GPU=cuda:1 nohup setsid nice -n 5 bash shelves/scripts/melt_chain.sh thwaites preis2 2018.8 bedmachine --no-radar \
#       > shelves/thwaites/logs/melt_chain_preis2.log 2>&1 < /dev/null &
#
# Arguments: shelf, graph tag, end of the record (yr), viscosity name (shelves.write_eta_field), then flags for run_trunk.py. Waits for
# graph_chain_<tag>.log and the viscosity inversion. Strips are judged by the solve itself (3 reweightings): the shelf has no fast-ice verdicts.
# Last line: MELT_CHAIN_DONE | MELT_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; TAG=$2; TEND=$3; ETA=$4; shift 4
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python; GM=/wd2/projects/graph_melt
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj GRAPH_MELT_TORCH=/wd2/projects/stokes_ensemble/.venv_gpu/lib/python3.12/site-packages
B=shelves/$SHELF; L=$B/logs; P=$B/processed; W=2010-01-01_2025-01-01
log() { echo "[$(date '+%F %T')] $*"; }
fail() { echo "MELT_CHAIN_FAILED_$1"; exit 1; }
log "waiting for graph_chain_$TAG.log and the viscosity $ETA"
until grep -qE "^GRAPH_CHAIN_(DONE|FAILED)" "$L/graph_chain_$TAG.log" 2> /dev/null; do sleep 120; done
grep -q "^GRAPH_CHAIN_DONE" "$L/graph_chain_$TAG.log" || fail graph
until [ -f "$P/${SHELF}_eta_field_250m_diffice_$ETA.npz" ]; do
  [ -f "$B/results/diffice/${SHELF}_$ETA.npz" ] && { $PY -m shelves.write_eta_field --shelf "$SHELF" --name "$ETA" || fail eta; } || sleep 120
done
LABEL=$(grep "^wrote .*_epoch_graph_" "$L/graph_$TAG.log" | tail -n 1 | sed "s/.*_epoch_graph_250m_${TAG}_//")
G=$PWD/$P/${SHELF}_epoch_graph_250m_${TAG}_$LABEL; T=${TAG}_graph_${LABEL}_vg500; K=$GM/data/${SHELF}_full_$T.npz; TIDE=$GM/data/external/${SHELF}_tide_layer_cats2008_$TAG.npz
log "package"; [ -f "$K" ] || $PY -u -m shelves.export_melt_inputs --shelf "$SHELF" --tag "$T" --extent-tag "${TAG}_corrected" > "$L/melt_package_$TAG.log" 2>&1 || fail package
tail -n 2 "$L/melt_package_$TAG.log"
# BedMachine keeps its geoid in whole metres: 1 m steps in every surface, 9.4 m of thickness, a line of false melt where the ice crosses one. EGM2008 at full precision instead; the firn field stays.
log "exact geoid"; [ -f "${K%.npz}_egm.npz" ] || $PY -u -m shelves.static_fields --shelf "$SHELF" --graph "$G" --package "$K" --firn bedmachine --label egm > "$L/melt_geoid_$TAG.log" 2>&1 || fail geoid
tail -n 3 "$L/melt_geoid_$TAG.log"; G=${G}_egm; K=${K%.npz}_egm.npz
log "tide layer"; [ -f "$TIDE" ] || $PY -u $GM/examples/pig/export_tide_layer.py --package "$K" --graph "$G" --era5 "$PWD/$B/data/climate/era5_pressure_$W.nc" --out "$TIDE" > "$L/melt_tide_$TAG.log" 2>&1 || fail tide
# one robust scale per strip and pass (--epoch-scales): on Pine Island the change that helped the held-out laser most (mean misfit -0.05 m)
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip lvis --knot-years 1.0 --t-end $TEND --strong --transport-sigma 4
        --melt-spde 2000 250 50 --coarsen 2 --irls 3 --epoch-scales --ibe-reference mean --row-workers 6 --package $K --graph $G --tide-layer $TIDE --split full"
run() {                                          # run <label> <flags>
  local lab=$1; shift
  [ -f "$GM/outputs/${SHELF}_full_sequential_500m$lab/result.npz" ] && { log "$lab exists"; return; }
  log "$lab"
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=6 $GPY -W ignore -u examples/pig/run_trunk.py $COMMON "$@" --label "$lab" > "outputs/$SHELF$lab.log" 2>&1 ) || { tail -n 4 "$GM/outputs/$SHELF$lab.log"; fail "$lab"; }
  grep -oE 'flux_gt_yr": -?[0-9.]+' "$GM/outputs/$SHELF$lab.log" | tail -n 1
}
run "_${TAG}_floating" "$@"
# the prior's width is half the local melt level of the run above: one width for a whole shelf lets the slow ice carry as much noise as the grounding zone
LEVEL=$GM/outputs/${SHELF}_full_sequential_500m_${TAG}_floating/result.npz; LOC="--melt-spde-local $LEVEL 0.5"
run "_${TAG}_floating_loc" $LOC "$@"
ETAF="$PWD/$P/${SHELF}_eta_field_250m_diffice_$ETA.npz"; LAB="_${TAG}_layer_p250x0.5_c1x125"; START=""
for s in full A B; do                             # a half begins at the full record's solution (the way to the answer, not the answer)
  h=$LAB; [ $s != full ] && { h=${LAB}_$s; START="--layer-start $GM/outputs/${SHELF}_full_sequential_500m$LAB/result.npz"; }
  run "$h" --bridging-form layer --layer-n 3 --layer-lead 10 --layer-dt 0.5 --layer-workers 6 --layer-device "${GPU:-cuda:1}" --layer-near 1 --layer-rtol 1e-5 --layer-iters 600 --layer-keep-factor \
    --carried-relief 1 125 $START $LOC --eta-field "$ETAF" "$@" --split $s
done
echo MELT_CHAIN_DONE
