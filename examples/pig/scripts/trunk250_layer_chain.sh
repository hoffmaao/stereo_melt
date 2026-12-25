#!/bin/bash
# 2026-12-23: the manuscript's 250 m trunk run (trunk250_budget_chain.sh: --coarsen 1, the widened trunk crop) with the surface read through
# the stresses of the floating ice, as shelf500_layer_chain.sh does at 500 m. Same data, priors, knots, tide layer and hold-outs. References:
# pig_full_sequential_250m_trunk250acq_k1_t4spde{,_A,_B} (floating) and ..._budget_diffice{,_A,_B} (production).
#   LAYER_DEVICE=cuda:1 MOVING=3 MOVING_FLOW=700 nohup setsid bash pig/scripts/trunk250_layer_chain.sh "full A B" > pig/logs/trunk250_layer_chain.log 2>&1 &   (from examples/)
set -u
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
GM=/wd2/projects/graph_melt
SMX=/wd2/projects/stereo_melt/examples
L=alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
B=is2ctempo_all4_graph_$L
G=$SMX/pig/processed/pig_epoch_graph_250m_is2ctempo_all4_$L
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 1 --crop 448 628 406 576 --irls 1 --ibe-reference mean"
# SPDE_LOCAL="RESULT_NPZ C": the melt prior's width is C times the local melt level of that run (same grid) instead of 50 m/yr everywhere (give it a TAG)
[ -n "${SPDE_LOCAL:-}" ] && COMMON="$COMMON --melt-spde-local $SPDE_LOCAL"
LAYER="--bridging-form layer --layer-n 3 --layer-lead 10 --layer-dt 0.5 --layer-workers 10
       --layer-device ${LAYER_DEVICE:-cuda:1} --row-workers ${ROW_WORKERS:-6} --layer-iters ${LAYER_ITERS:-600} --layer-near ${NEAR:-2} --layer-rtol ${RTOL:-1e-5} --eta-field $SMX/pig/processed/pig_eta_field_250m_diffice_k5.npz"
# SLOPE_ONLY=1: one travelling pattern, more melt where the base is steep (the relief bands' amplitudes carry no information: as large on Elmer boxes whose melt is fixed in space, detail/feedback/null_moving.py)
MOVE=""; MLAB=""; [ -n "${MOVING:-}" ] && { MOVE="--moving-melt $MOVING --moving-slope --moving-bands ${MOVING_BANDS:-3:6,6:12,12:24} --moving-flow ${MOVING_FLOW:-0} --moving-flow-short ${FLOW_SHORT:-3}${SLOPE_ONLY:+ --moving-slope-only}"; MLAB=_moving; }
export GRAPH_MELT_TORCH=/wd2/projects/stokes_ensemble/.venv_gpu/lib/python3.12/site-packages
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
for s in ${1:-full A B}; do
  lab=_trunk250acq_k1_t4spde_layer_diffice${TAG:-}$MLAB; [ $s != full ] && lab=${lab}_$s
  [ -f $GM/outputs/pig_full_sequential_250m$lab/result.npz ] && { echo "$lab exists: skipped"; continue; }
  echo "[$(date '+%F %T')] $lab"
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=${THREADS:-6} nice -n 3 $GPY -W ignore -u examples/pig/run_trunk.py $COMMON $LAYER $MOVE --package data/pig_full_${B}_vg500_tdseqb.npz \
      --graph $G --tide-layer data/external/pig_tide_layer_cats2008_all4acq.npz --split $s --label $lab > outputs/pig$lab.log 2>&1 ) || echo "$lab failed"
  echo "  $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1)"
done
echo TRUNK250_LAYER_DONE
