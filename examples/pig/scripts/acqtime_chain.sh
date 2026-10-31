#!/bin/bash
# The all4 best-stack chain on the stack dated at the strips' acquisition times (2026-10-31): raw stack re-stamped
# from the PGC metadata (scripts/restamp_stack_times.py) -> epoch graph from raw (stage 5a now at the true times; no
# --retime-tides, tags without _tidetime) -> graph verdicts (vg500) -> graph_melt flagging run -> fast-ice verdicts
# (tdseqb) -> package + tide layer -> graph_melt products (full, A, B) || production drafts (full + the all3 fixed
# partition) -> scores against the _tidetime all4 products. Recipes are the logged all3/all4 command lines.
#   nohup setsid bash pig/scripts/acqtime_chain.sh > pig/logs/acqtime_chain.log 2>&1 &   (from examples/)
set -u
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
GM=/wd2/projects/graph_melt
SMX=/wd2/projects/stereo_melt/examples
S=/tmp/claude-15579/-wd2-projects-stereo-melt/51ceeb0f-ea6f-48d5-b267-8de7c0b42d2f/scratchpad
L=alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
B3=is2ctempo_all3_tidetime_graph_$L
B4T=is2ctempo_all4_tidetime_graph_$L
B=is2ctempo_all4_graph_$L
G=$SMX/pig/processed/pig_epoch_graph_250m_is2ctempo_all4_$L
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --bridging-form none --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 2"
SEQREF="$COMMON --irls 4 --split full"
PRODUCT="$COMMON --irls 1 --ibe-reference mean"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED $1"; echo "ACQ_FAILED_$1"; exit 1; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=8 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
product() { local pids=() s lab
  for s in full A B; do lab=$4; [ $s != full ] && lab=${4}_$s
    gm pig$lab $PRODUCT --package data/pig_full_$1.npz --graph $2 --tide-layer $3 --split $s --label $lab & pids+=($!)
  done; for p in "${pids[@]}"; do wait $p || return 1; done; }
drafts() { cd $SMX; local m s
  for m in lagrangian eulerian; do
    OMP_NUM_THREADS=2 $PY -u -m pig.compare_accretion_drafts --tag $1 --method $m --split full --crop > pig/logs/acc_${m}_full_$2.log 2>&1 &
    for s in A B; do
      OMP_NUM_THREADS=2 $PY -u -m pig.compare_accretion_drafts --tag $1 --split-ref $B3 --label _refsplit --method $m --split $s --crop > pig/logs/acc_${m}_${s}_$2_refsplit.log 2>&1 &
    done
  done; wait; }

cd $SMX
log "0. waiting for the re-stamped raw stack"
while pgrep -f "pig.scripts.restamp_stack_times" > /dev/null; do sleep 30; done
grep -q "^wrote" pig/logs/restamp_all4.log || fail restamp
tail -1 pig/logs/restamp_all4.log | cut -c1-200

log "1. epoch graph from raw (stage 5a at acquisition times)"
PIG_SOURCES=stac,nocorr,ground,nocorrground OMP_NUM_THREADS=16 $PY -u -m pig.build_epoch_graph --mode alt \
  --tag is2ctempo_all4 --from-raw --alt-sources is2grid,eolis,ctempo,lvis,atm --radar \
  --basis hat --knot-years 1 --value-sigma 100 --replane --write-stack > pig/logs/epoch_graph_all4acq.log 2>&1 \
  || fail graph
tail -3 pig/logs/epoch_graph_all4acq.log | cut -c1-300

log "2. graph verdicts -> ${B}_vg500"
OMP_NUM_THREADS=8 $PY -u -m pig.scripts.write_graph_verdicts --graph-tag is2ctempo_all4 --label $L \
  > pig/logs/verdicts_all4acq.log 2>&1 || fail verdicts
tail -4 pig/logs/verdicts_all4acq.log | cut -c1-200

log "3. package + graph_melt flagging run"
OMP_NUM_THREADS=8 $PY -u $GM/examples/pig/export_pig_inputs.py --tag ${B}_vg500 > pig/logs/export_all4acq_vg500.log 2>&1 \
  || fail export_vg500
gm pig_seqref_all4acq_t4 $SEQREF --package data/pig_full_${B}_vg500.npz --graph $G --label _seqref_all4acq_t4 || fail seqref
grep -E "flux_gt_yr|strip verdicts" $GM/outputs/pig_seqref_all4acq_t4.log | cut -c1-160

log "4. fast-ice verdicts -> ${B}_vg500_tdseqb"
OMP_NUM_THREADS=8 $PY -u -m pig.scripts.write_transport_datums --graph-tag is2ctempo_all4 \
  --run $GM/outputs/pig_full_sequential_500m_seqref_all4acq_t4 --label seqb --blank-fast > pig/logs/tdseqb_all4acq.log 2>&1 \
  || fail tdseqb
grep -E "fast-ice verdicts|wrote" pig/logs/tdseqb_all4acq.log | cut -c1-200

log "5. best-stack package + tide layer"
OMP_NUM_THREADS=8 $PY -u $GM/examples/pig/export_pig_inputs.py --tag ${B}_vg500_tdseqb > pig/logs/export_all4acq_tdseqb.log 2>&1 \
  || fail export_tdseqb
OMP_NUM_THREADS=8 $PY -u $GM/examples/pig/export_tide_layer.py --package $GM/data/pig_full_${B}_vg500_tdseqb.npz \
  --graph $G --out $GM/data/external/pig_tide_layer_cats2008_all4acq.npz > pig/logs/tide_layer_all4acq.log 2>&1 \
  || fail tide_layer
tail -3 pig/logs/tide_layer_all4acq.log | cut -c1-200

log "6. graph_melt products || production drafts"
product ${B}_vg500_tdseqb $G data/external/pig_tide_layer_cats2008_all4acq.npz _all4acq_k1_t4spde &
P6=$!
( drafts ${B}_vg500_tdseqb all4acq )
grep -h "finite px" pig/logs/acc_*_full_all4acq.log | cut -c1-200
wait $P6 || fail product

log "7. scores: production over the stacks; graph_melt vs production"
PYTHONPATH=$SMX $PY -u $S/score_stack_drafts.py $S/drafts_all4acq.json ${B4T}_vg500_tdseqb@_refsplit ${B}_vg500_tdseqb@_refsplit \
  > pig/logs/score_all4acq.log 2>&1 || fail score
tail -40 pig/logs/score_all4acq.log
( cd $GM && PYTHONPATH=src $PY -u examples/pig/compare_stereo_melt.py --set all4acq > outputs/compare_all4acq.log 2>&1 ) \
  || fail compare
grep -v "^wrote" $GM/outputs/compare_all4acq.log | cut -c1-260
echo ACQ_DONE
