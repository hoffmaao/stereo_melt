#!/bin/bash
# The 250 m trunk run of the manuscript's product configuration (acqtime_chain.sh PRODUCT, all4 best stack dated at
# acquisition), with the non-hydrostatic correction applied IN the solve (--bridging-form budget, the steady
# surface-velocity budget transfer at alpha_s = 1 as in the twin figures) using (i) the icepack dual-SSA viscosity
# field and (ii) the DIFFICE_jax five-knot field, against the same run without the correction. full, A, B for each,
# three runs at a time (8 threads each), then compare_stereo_melt --set trunk250acq.
#   nohup setsid bash pig/scripts/trunk250_budget_chain.sh > pig/logs/trunk250_budget_chain.log 2>&1 &   (from examples/)
set -u
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
GM=/wd2/projects/graph_melt
SMX=/wd2/projects/stereo_melt/examples
L=alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
B=is2ctempo_all4_graph_$L
G=$SMX/pig/processed/pig_epoch_graph_250m_is2ctempo_all4_$L
TIDE=data/external/pig_tide_layer_cats2008_all4acq.npz
ETA_DIFFICE=$SMX/pig/processed/pig_eta_field_250m_diffice_k5.npz
# acqtime_chain.sh COMMON/PRODUCT at 250 m (--coarsen 1) on the widened trunk crop of the 10-28 trunk250wide run
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 1 --crop 448 628 406 576 --irls 1 --ibe-reference mean"
BUDGET="--bridging-form budget --budget-alpha 1 --inverse-deg auto --inverse-min-res 750"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=8 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
for s in full A B; do
  log "split $s: none | budget icepack | budget diffice"
  pids=()
  for form in none icepack diffice; do
    lab=_trunk250acq_k1_t4spde; [ $form != none ] && lab=${lab}_budget_$form
    [ $s != full ] && lab=${lab}_$s
    extra="--bridging-form none"
    [ $form = icepack ] && extra="$BUDGET"
    [ $form = diffice ] && extra="$BUDGET --eta-field $ETA_DIFFICE"
    gm pig$lab $COMMON $extra --package data/pig_full_${B}_vg500_tdseqb.npz --graph $G --tide-layer $TIDE \
      --split $s --label $lab & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || log "a run of split $s failed"; done
  for form in none budget_icepack budget_diffice; do
    lab=_trunk250acq_k1_t4spde; [ $form != none ] && lab=${lab}_$form; [ $s != full ] && lab=${lab}_$s
    echo "  $lab: $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1)  $(grep -c . $GM/outputs/pig$lab.log) lines"
  done
done
log "compare"
( cd $GM && PYTHONPATH=src $PY examples/pig/compare_stereo_melt.py --set trunk250acq > outputs/compare_trunk250acq.log 2>&1 ) \
  || log "compare failed"
tail -5 $GM/outputs/compare_trunk250acq.log | cut -c1-300
echo TRUNK250_DONE
