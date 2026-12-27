#!/usr/bin/env bash
# One shelf after its alignment: raw stack, corrections, minimum extent, altimetry epochs, epoch graph, verdicts.
#
#   cd /wd2/projects/stereo_melt/examples
#   nohup setsid nice -n 19 taskset -c 22-31 bash shelves/scripts/graph_chain.sh thwaites all \
#       is2grid,eolis,ctempo,lvis,atm > shelves/thwaites/logs/graph_chain_all.log 2>&1 < /dev/null &
#
# Arguments: shelf, tag, altimetry sources, then flags for shelves.build_epoch_graph (--no-radar ...). ROOT=DIR reads and
# writes under DIR instead of examples/shelves/<shelf> (tests); ALT_TAG=TAG takes the altimetry stacks of another tag of the
# shelf (they depend on the grid only); WAIT=LOG starts once the era chain that writes LOG is done. A stage whose output
# exists is skipped; delete the file to redo it. No stage starts below 500 GB free on /wd2.
# Last line: GRAPH_CHAIN_DONE | GRAPH_CHAIN_FAILED_<stage>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
SHELF=$1; TAG=$2; ALT=$3; shift 3; ATAG=${ALT_TAG:-$TAG}
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
B=${ROOT:-shelves/$SHELF}; L=$B/logs; P=$B/processed; W=2010-01-01_2025-01-01; S=$P/${SHELF}_stack_250m_$TAG
WHERE=(--shelf "$SHELF" ${ROOT:+--root "$ROOT"})
log() { echo "[$(date '+%F %T')] $*"; }
stage() {                                        # stage <name> <output or "-"> <module and flags>
  local name=$1 out=$2; shift 2
  [ -e "$out" ] && { log "$name: $(basename "$out") exists"; return; }
  [ "$(df -BG --output=avail /wd2 | tail -n 1 | tr -dc 0-9)" -ge 500 ] || { echo GRAPH_CHAIN_FAILED_disk_floor; exit 1; }
  log "$name"
  OPENBLAS_NUM_THREADS=$THREADS OMP_NUM_THREADS=$THREADS $PY -u -m "$@" "${WHERE[@]}" > "$L/${name}_$TAG.log" 2>&1 \
    || { tail -n 5 "$L/${name}_$TAG.log"; echo "GRAPH_CHAIN_FAILED_$name"; exit 1; }
  grep "^wrote" "$L/${name}_$TAG.log" | tail -n 1
}
if [ -n "${WAIT:-}" ]; then
  log "waiting for $WAIT"
  until grep -qE "^ERA_CHAIN_(DONE|FAILED)" "$WAIT"; do sleep 120; done
  grep -q "^ERA_CHAIN_DONE" "$WAIT" || { tail -n 1 "$WAIT"; echo GRAPH_CHAIN_FAILED_wait; exit 1; }
fi
THREADS=1                                        # the stages below use worker processes, the solve threads
stage build_stack "${S}_$W.nc" shelves.build_stack --tag "$TAG" --workers 6
stage correct_stack "${S}_corrected_$W.nc" shelves.correct_stack --tag "$TAG" --workers 6
stage min_extent "$P/${SHELF}_min_extent_250m_${TAG}_corrected_$W.nc" shelves.build_min_extent_mask --tag "${TAG}_corrected"
for s in ${ALT//,/ }; do
  have=$(ls "$P/${SHELF}_altstack_250m_${ATAG}_${s}_"[0-9]*.nc 2> /dev/null | head -n 1)
  stage "alt_$s" "${have:--}" shelves.build_altimetry_stack --tag "$ATAG" --source "$s" --workers 6
done
THREADS=8
stage graph - shelves.build_epoch_graph --tag "$TAG" --alt-sources "$ALT" --alt-tag "$ATAG" "$@"
LABEL=$(grep "^wrote .*_epoch_graph_" "$L/graph_$TAG.log" | tail -n 1 | sed "s/.*_epoch_graph_250m_${TAG}_//")
stage verdicts - shelves.write_graph_verdicts --tag "$TAG" --label "$LABEL"
echo GRAPH_CHAIN_DONE
