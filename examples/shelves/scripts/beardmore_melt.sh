#!/usr/bin/env bash
# One melt run of the Beardmore sector with graph_melt (shelves/graph_melt_run.py) on the products of beardmore_chain.sh:
#   bash shelves/scripts/beardmore_melt.sh <label> [full|A|B] <flags of the form and the prior>
# Log: graph_melt/outputs/<label without _>.log; results: graph_melt/outputs/beardmore_shelf_full_sequential_500m<label>/ (heldout.npz: CryoSat-2 and ATM).
# Two-year knots (the ice needs 9 yr to settle, a cell has 40 heights in 15 yr); transport misfit 1 m/yr and prior widths from melt_prior_scan.py.
# FIELDS: the graph and package with other fields (static_fields.py, firn_changes.py). egm2_imau: EGM2008 geoid and IMAU firn (egm_imau: its first version, which left thin
# lines); egm2_imau_dfirn_imau_first with PACKAGE=<..._egm2_imau.npz>: the firn follows IMAU-FDM in time and was taken out before the levels were solved
# (without _first: after); FIELDS= for the whole-metre geoid. GRAPH_LABEL: runs up to _g2 used ..._cut_ctempo0.4m_blind_atm (CryoSat-2's tide out twice). RES=250 for the full resolution (with --crop).
set -uo pipefail
LAB=$1; SPLIT=$2; shift 2
[ "$SPLIT" = full ] || LAB=${LAB}_$SPLIT
SX=/wd2/projects/stereo_melt/examples; GM=/wd2/projects/graph_melt; P=$SX/shelves/beardmore_shelf/processed
GPY=/home/hoffmaao/miniconda3/envs/graph_melt/bin/python
L=${GRAPH_LABEL:-alt_is2ground_ctempo_glas_atm_hat1y_c2_v100_replane_loose10m0.0005_cut_ctempo0.15m_blind_atm_owntide}
F=${FIELDS-egm2_imau}; RES=${RES:-500}
K=${PACKAGE:-$GM/data/beardmore_shelf_full_rec_graph_${L}_vg500_v2000${F:+_$F}.npz}
OUT=$GM/outputs/beardmore_shelf_full_sequential_${RES}m$LAB
[ -e "$OUT/result.npz" ] && { echo "$LAB exists"; exit 0; }
mkdir -p "$OUT"
export PYTHONPATH=$GM/src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${THREADS:-4} HELDOUT=$OUT/heldout.npz
export GRAPH_MELT_TORCH=/wd2/projects/stokes_ensemble/.venv_gpu/lib/python3.12/site-packages
cd $GM && nice -n 10 $GPY -W ignore -u $SX/shelves/graph_melt_run.py --package "$K" --graph "$P/beardmore_shelf_epoch_graph_250m_rec_$L${F:+_$F}" \
  --tide-layer data/external/beardmore_shelf_tide_layer_cats2008_rec.npz --ibe-reference mean --variant sequential --hold-out atm ctempo --fix-firn --no-radar \
  --sigma-mass 4 --melt-smooth 1e6 --group-scales strip glas --knot-years 2.0 --t-start 2008.0 --t-end 2024.0 --strong --coarsen $((RES / 250)) --irls "${IRLS:-3}" \
  --transport-sigma "${TS:-1}" --row-workers "${ROW_WORKERS:-4}" --split "$SPLIT" --label "$LAB" "$@" > "outputs/beardmore$LAB.log" 2>&1
code=$?
grep -oE 'flux_gt_yr": -?[0-9.]+' "outputs/beardmore$LAB.log" | tail -n 1
[ $code = 0 ] && echo "MELT_DONE $LAB" || echo "MELT_FAILED $LAB"
