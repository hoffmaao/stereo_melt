#!/bin/bash
# Time-varying melt over the whole shelf at 500 m, with posterior uncertainty: the manuscript's whole-shelf product
# (shelf500_budget_chain.sh, DIFFICE viscosity) plus the mass-anomaly layer e(node, interval) on 1 km nodes
# (--manom 2 at 500 m; the trunk runs used --manom 4 at 250 m), prior N(0, 20 m/yr), full stack and both halves, each
# with 40 posterior draws so the flux of every knot interval carries a posterior sigma (flux_draws.npz). The trunk full
# run is repeated with draws under a new label (_manom4d) for the same figure.
#   nohup bash examples/pig/scripts/shelf500_manom_chain.sh > examples/pig/logs/shelf500_manom_chain.log 2>&1 &
set -u
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
GM=/wd2/projects/graph_melt
SMX=/wd2/projects/stereo_melt/examples
L=alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
B=is2ctempo_all4_graph_$L
G=$SMX/pig/processed/pig_epoch_graph_250m_is2ctempo_all4_$L
TIDE=data/external/pig_tide_layer_cats2008_all4acq.npz
ETA_DIFFICE=$SMX/pig/processed/pig_eta_field_250m_diffice_k5.npz
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50 --irls 1 --ibe-reference mean"
BUDGET="--bridging-form budget --budget-alpha 1 --inverse-deg auto --inverse-min-res 750 --eta-field $ETA_DIFFICE"
PKG="--package data/pig_full_${B}_vg500_tdseqb.npz --graph $G --tide-layer $TIDE"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=7 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
pids=()
for s in full A B; do
  lab=_all4acq_k1_t4spde_budget_diffice_manom2; [ $s != full ] && lab=${lab}_$s
  log "launch $lab"
  gm pig$lab $COMMON --coarsen 2 $BUDGET --manom 2 --manom-sigma 20 --draws 40 $PKG --split $s --label $lab & pids+=($!)
done
lab=_trunk250acq_k1_t4spde_budget_diffice_manom4d
log "launch $lab"
gm pig$lab $COMMON --coarsen 1 --crop 448 628 406 576 $BUDGET --manom 4 --manom-sigma 20 --draws 40 $PKG --split full \
  --label $lab & pids+=($!)
for p in "${pids[@]}"; do wait $p || log "a run failed"; done
for lab in _all4acq_k1_t4spde_budget_diffice_manom2 _all4acq_k1_t4spde_budget_diffice_manom2_A \
           _all4acq_k1_t4spde_budget_diffice_manom2_B _trunk250acq_k1_t4spde_budget_diffice_manom4d; do
  echo "  $lab: $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1); $(grep -oE 'mass anomaly: rms [0-9.]+ m/yr' $GM/outputs/pig$lab.log | tail -1); $(grep -oE 'flux sigma [0-9.]+ Gt/yr' $GM/outputs/pig$lab.log | tail -1); holdout $(grep -oE '"holdout": \{"n": [0-9]+, "median_m": -?[0-9.]+, "nmad_m": [0-9.]+' $GM/outputs/pig$lab.log | tail -1 | grep -oE 'nmad_m": [0-9.]+')"
done
echo SHELF_MANOM_DONE
