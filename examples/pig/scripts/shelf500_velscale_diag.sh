#!/bin/bash
# Diagnostic for the along-flow trunk speckle: the part of the sub-2.5 km melt pattern
# common to both half-stacks correlates with u*dH/ds (r 0.25-0.5, slope 0.2-0.5). Three full-stack solves of the
# production shelf config: speed x0.8, speed x1.2 (if the common pattern is a velocity-product error its regression
# slope on u*dH/ds shifts by -/+0.2), and linear instead of cubic interpolation at the traced points (if it is the
# transport discretisation, the pattern changes with the interpolant and not with the speed).
#   nohup bash examples/pig/scripts/shelf500_velscale_diag.sh > examples/pig/logs/shelf500_velscale_diag.log 2>&1 &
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
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=4 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
pids=()
for v in v08:0.8 v12:1.2; do
  lab=_all4acq_k1_t4spde_budget_diffice_${v%%:*}; log "launch $lab"
  gm pig$lab $COMMON --coarsen 2 $BUDGET --velocity-scale ${v##*:} $PKG --split full --label $lab & pids+=($!)
done
lab=_all4acq_k1_t4spde_budget_diffice_lin; log "launch $lab"
gm pig$lab $COMMON --coarsen 2 $BUDGET --interp linear $PKG --split full --label $lab & pids+=($!)
for p in "${pids[@]}"; do wait $p || log "a run failed"; done
echo VELSCALE_DIAG_DONE
