#!/bin/bash
# GPU 1 queue (sequential; GPU 0 segfaults under JAX): after the four-geometry twin run, the 1e14 Newtonian twin at
# full iterations, the paper's six twin cases (each alone, then all six sharing one viscosity), the twin figures,
# then the PIG 5-knot inversion.     nohup bash pig/scripts/diffice_pig_queue.sh > pig/logs/diffice_pig_queue.log 2>&1 &
P=/home/hoffmaao/miniconda3/envs/jaxmelt
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
cd /wd2/projects/stereo_melt/examples
export CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$P/lib/python3.11/site-packages/nvidia/cudnn/lib:$P/lib XLA_PYTHON_CLIENT_PREALLOCATE=false
TWIN="--rho-i 917 --rho-w 1020"
run() {   # run NAME ARGS...
  local name=$1; shift
  echo "[$(date '+%F %T')] $name"
  $P/bin/python -u pig/scripts/diffice_knots.py --input elmer_synth/data/processed/diffice_knots_$name.npz \
    --out elmer_synth/results/diffice/$name $TWIN "$@" > elmer_synth/logs/diffice_$name.log 2>&1
  grep -E "^knot|wrote|Error" elmer_synth/logs/diffice_$name.log | cut -c1-200
}
# the full-length trans_gauss_a5 run was started by the previous queue; wait for it
until grep -q "^wrote" elmer_synth/logs/diffice_trans_gauss_a5.log 2>/dev/null; do sleep 60; done
for r in cosy_L3H_bmb multiy_bmb chan_narrow_shallow_dt0125 chan_narrow_deep_dt0125 cosx_L3H_bmb_dt0125 cosx_L2H_bmb_dt0125; do
  run $r --adam 12000 --lbfgs 2000 --n-col 4000
done
run paper_twins --adam 60000 --lbfgs 6000 --n-col 9000      # shared viscosity: ~1500 collocation points per knot and step
$PY elmer_synth/scripts/fig_diffice_twins.py trans_gauss_a5 visc05_control visc2_control glen_control2 trans_gauss_a5_2knots 2>&1 | tail -1
$PY elmer_synth/scripts/fig_diffice_twins.py cosy_L3H_bmb multiy_bmb chan_narrow_shallow_dt0125 chan_narrow_deep_dt0125 \
  cosx_L3H_bmb_dt0125 cosx_L2H_bmb_dt0125 paper_twins 2>&1 | tail -1
cp elmer_synth/figures/diffice_twins.png elmer_synth/figures/diffice_paper_twins.png
echo TWIN_FIGURE_DONE
echo "[$(date '+%F %T')] PIG k5: 5 knots 2015.5-2023.5 (total thickness, variable density)"
$P/bin/python -u pig/scripts/diffice_knots.py --input pig/processed/pig_diffice_knots_k5.npz --out pig/results/diffice/pig_k5 \
  --adam 60000 --lbfgs 20000 --n-col 8000 > pig/logs/diffice_pig_k5.log 2>&1
grep -E "^knot|wrote|Error" pig/logs/diffice_pig_k5.log | cut -c1-200
echo DIFFICE_PIG_DONE
