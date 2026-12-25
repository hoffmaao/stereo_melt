#!/bin/bash
# Time-varying melt on the trunk at 250 m: the production configuration (transport graph, budget correction with the
# DIFFICE viscosity) plus the mass-anomaly layer e(node, interval) -- a zero-time-mean melt anomaly per knot interval on
# a node grid every 4 cells (1 km) or 16 cells (4 km), prior N(0, 20 m/yr), no smoothing beyond the node spacing.
# Full stack and the two half-stacks, so the anomaly's reproducibility can be scored like the melt's.
#   nohup bash examples/pig/scripts/trunk250_manom_chain.sh > examples/pig/logs/trunk250_manom_chain.log 2>&1 &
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
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 1 --crop 448 628 406 576 --irls 1 --ibe-reference mean"
BUDGET="--bridging-form budget --budget-alpha 1 --inverse-deg auto --inverse-min-res 750 --eta-field $ETA_DIFFICE"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=5 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
pids=()
for sp in 4 16; do
  for s in full A B; do
    lab=_trunk250acq_k1_t4spde_budget_diffice_manom$sp; [ $s != full ] && lab=${lab}_$s
    log "launch $lab"
    gm pig$lab $COMMON $BUDGET --manom $sp --manom-sigma 20 --package data/pig_full_${B}_vg500_tdseqb.npz --graph $G \
      --tide-layer $TIDE --split $s --label $lab & pids+=($!)
  done
done
for p in "${pids[@]}"; do wait $p || log "a run failed"; done
for sp in 4 16; do for s in full A B; do
  lab=_trunk250acq_k1_t4spde_budget_diffice_manom$sp; [ $s != full ] && lab=${lab}_$s
  echo "  $lab: $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1); $(grep -oE 'mass anomaly: rms [0-9.]+ m/yr' $GM/outputs/pig$lab.log | tail -1); holdout $(grep -oE '"holdout": \{"n": [0-9]+, "median_m": -?[0-9.]+, "nmad_m": [0-9.]+' $GM/outputs/pig$lab.log | tail -1 | grep -oE 'nmad_m": [0-9.]+')"
done; done
echo MANOM_DONE
