#!/bin/bash
# 2026-12-23: which form gets the ice thickness right where no radar tells it? shelf500_layer_chain.sh's settings with --no-radar: the graph with
# floating ice (minutes) and with the layer form (fixed melt map only), to be compared with the radar picks they never saw
# (stokes_ensemble/detail/feedback/radar_blind.py).
#   LAYER_DEVICE=cuda:1 nohup setsid bash pig/scripts/shelf500_noradar_chain.sh "floating layer" > pig/logs/shelf500_noradar_chain.log 2>&1 &   (from examples/)
set -u
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
GM=/wd2/projects/graph_melt
SMX=/wd2/projects/stereo_melt/examples
L=alt_is2grid_eolis_ctempo_lvis_atm_radar_hat1y_c2_v100_replane
B=is2ctempo_all4_graph_$L
G=$SMX/pig/processed/pig_epoch_graph_250m_is2ctempo_all4_$L
COMMON="--variant sequential --hold-out atm --fix-firn --sigma-mass 4 --melt-smooth 1e6 --group-scales strip is2 lvis
        --knot-years 1.0 --t-end 2025.0 --strong --transport-sigma 4 --melt-spde 2000 250 50
        --coarsen 2 --irls 1 --ibe-reference mean --no-radar"
LAYER="--bridging-form layer --layer-n 3 --layer-lead 10 --layer-dt 0.5 --layer-workers 10
       --layer-device ${LAYER_DEVICE:-cuda:1} --row-workers ${ROW_WORKERS:-4} --layer-iters ${LAYER_ITERS:-500} --layer-near ${NEAR:-1} --layer-rtol ${RTOL:-1e-5} --eta-field $SMX/pig/processed/pig_eta_field_250m_diffice_k5.npz"
export GRAPH_MELT_TORCH=/wd2/projects/stokes_ensemble/.venv_gpu/lib/python3.12/site-packages
export PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PYTHONUNBUFFERED=1
for f in ${1:-floating layer}; do
  if [ $f = layer ]; then lab=_all4acq_k1_t4spde_noradar_layer_diffice${TAG:-}; X="$LAYER"; else lab=_all4acq_k1_t4spde_noradar; X="--bridging-form none"; fi
  [ -f $GM/outputs/pig_full_sequential_500m$lab/result.npz ] && { echo "$lab exists: skipped"; continue; }
  echo "[$(date '+%F %T')] $lab"
  ( cd $GM && PYTHONPATH=src OMP_NUM_THREADS=${THREADS:-6} nice -n 3 $GPY -W ignore -u examples/pig/run_trunk.py $COMMON $X --package data/pig_full_${B}_vg500_tdseqb.npz \
      --graph $G --tide-layer data/external/pig_tide_layer_cats2008_all4acq.npz --split full --label $lab > outputs/pig$lab.log 2>&1 ) || echo "$lab failed"
  echo "  $(grep -oE 'flux_gt_yr": -?[0-9.]+' $GM/outputs/pig$lab.log | tail -1)"
done
echo SHELF500_NORADAR_DONE
