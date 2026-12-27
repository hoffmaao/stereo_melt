#!/bin/bash
# shelf500_manom_chain.sh repeated with the two December 2024 WV03 strips that sit 14-19 m low over the slow shelf
# (half A) left out: does the 2024.1-2025.0 drop in the whole-shelf yearly flux go away? Full stack and half A.
#   nohup bash examples/pig/scripts/shelf500_manom_drop_chain.sh > examples/pig/logs/shelf500_manom_drop_chain.log 2>&1 &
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
DROP="--drop-dem SETSM_s2s041_WV03_20241215_104001009F115500 SETSM_s2s041_WV03_20241216_104001009F03B300"
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
gm() { local lg=$1; shift
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=12 $GPY -W ignore -u examples/pig/run_trunk.py "$@" > outputs/$lg.log 2>&1 ); }
pids=()
for s in full A; do
  lab=_all4acq_k1_t4spde_budget_diffice_manom2_drop2; [ $s != full ] && lab=${lab}_$s
  log "launch $lab"
  gm pig$lab $COMMON --coarsen 2 $BUDGET --manom 2 --manom-sigma 20 --draws 40 $DROP $PKG --split $s --label $lab & pids+=($!)
done
for p in "${pids[@]}"; do wait $p || log "a run failed"; done
for lab in _all4acq_k1_t4spde_budget_diffice_manom2_drop2 _all4acq_k1_t4spde_budget_diffice_manom2_drop2_A; do
  echo "  $lab: $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1); $(grep -oE 'mass anomaly: rms [0-9.]+ m/yr' $GM/outputs/pig$lab.log | tail -1); $(grep -oE 'dropping [0-9]+ rows of [0-9]+ strips' $GM/outputs/pig$lab.log); holdout $(grep -oE '"holdout": \{"n": [0-9]+, "median_m": -?[0-9.]+, "nmad_m": [0-9.]+' $GM/outputs/pig$lab.log | tail -1 | grep -oE 'nmad_m": [0-9.]+')"
done
echo DROP_DONE
