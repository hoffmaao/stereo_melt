#!/usr/bin/env bash
# Stack + tilt with the aligned STAC strips (data/ASP_stac, after align_stac_strips.sh and
# scripts/qc_residual_planes.py) under tag is2ctempo_sheltilt_qcey_stac: the canon recipe
# (static-domain tilt, config Ex/Ey, BAD_STRIPS) with PIG_SOURCES=stac. Canon products are
# untouched. The tilt fit is ~10 h on CPU.
#
# Usage (from the repo root):
#   nohup setsid bash examples/pig/scripts/stack_stac_strips.sh \
#     > examples/pig/logs/stack_stac_strips.log 2>&1 < /dev/null &
#
# Sentinels: STACK_STAC_DONE / STACK_STAC_FAILED_<stage>

set -uo pipefail
cd /wd2/projects/stereo_melt/examples

PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_SOURCES=stac PIG_VELOCITY=fused
W=2010-01-01_2024-01-10
P=pig/processed
TAG=is2ctempo_sheltilt_qcey_stac

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "build_stack (production roots + ASP_stac) -> pig_stack_250m_is2ctempo_stac"
$PY -u -m pig.build_stack --res 250 --tag is2ctempo_stac > pig/logs/build_stack_250m_is2ctempo_stac.log 2>&1 \
  || { echo STACK_STAC_FAILED_build; exit 1; }
ln -sfn "pig_stack_250m_is2ctempo_stac_$W.nc" "$P/pig_stack_250m_${TAG}_$W.nc"

log "tilt_fit $TAG (static domain, config Ex/Ey)"
STEREO_MELT_BACKEND=numpy OMP_NUM_THREADS=14 $PY -u -m pig.tilt_fit --res 250 --tag "$TAG" \
  > "pig/logs/tilt_fit_250m_$TAG.log" 2>&1 || { echo STACK_STAC_FAILED_tilt; exit 1; }

log "window-minimum shelf extent for $TAG"
$PY -u -m pig.build_min_extent_mask --res 250 --tag "$TAG" > "pig/logs/min_extent_250m_$TAG.log" 2>&1 \
  || { echo STACK_STAC_FAILED_min_extent; exit 1; }
echo STACK_STAC_DONE
