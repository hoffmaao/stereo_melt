#!/bin/bash
# The manuscript's whole-shelf product (acqtime_chain.sh PRODUCT: all4 best stack dated at acquisition, 500 m) with the
# non-hydrostatic correction applied IN the solve (--bridging-form budget, steady surface-velocity budget transfer at
# alpha_s = 1) for the icepack dual-SSA and the DIFFICE_jax five-knot viscosity fields; full, A, B each, three runs at a
# time. The hydrostatic reference is the existing product pig_full_sequential_500m_all4acq_k1_t4spde{,_A,_B}. Then
# compare_stereo_melt --set all4acq_budget.
#   nohup setsid bash pig/scripts/shelf500_budget_chain.sh > pig/logs/shelf500_budget_chain.log 2>&1 &   (from examples/)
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
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 2 --irls 1 --ibe-reference mean"
# min_res 750 m is floored at 3 cells = 1500 m at 500 m (bridging.py min_px = max(3, min_res/dx)), as at 250 m
BUDGET="--bridging-form budget --budget-alpha 1 --inverse-deg auto --inverse-min-res 750"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=8 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
for form in icepack diffice; do
  log "$form: full | A | B"
  pids=()
  for s in full A B; do
    lab=_all4acq_k1_t4spde_budget_$form; [ $s != full ] && lab=${lab}_$s
    extra="$BUDGET"; [ $form = diffice ] && extra="$BUDGET --eta-field $ETA_DIFFICE"
    gm pig$lab $COMMON $extra --package data/pig_full_${B}_vg500_tdseqb.npz --graph $G --tide-layer $TIDE \
      --split $s --label $lab & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p || log "a run of $form failed"; done
  for s in full A B; do
    lab=_all4acq_k1_t4spde_budget_$form; [ $s != full ] && lab=${lab}_$s
    echo "  $lab: $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1)"
  done
done
log "compare"
( cd $GM && PYTHONPATH=src $PY examples/pig/compare_stereo_melt.py --set all4acq_budget > outputs/compare_all4acq_budget.log 2>&1 ) \
  || log "compare failed"
tail -5 $GM/outputs/compare_all4acq_budget.log | cut -c1-300
echo SHELF500_DONE
