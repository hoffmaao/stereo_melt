#!/usr/bin/env bash
# Queue (2026-10-24): after the ground_216 alignment chain, align the older on-disk strips pc_align skipped
# for lack of control (ground_retry lists), so the two batches don't compete for cores.
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
until grep -q -E "ALIGN_GROUND_(DONE|FAILED)" pig/logs/align_ground_216.log 2>/dev/null; do sleep 120; done
bash pig/scripts/align_ground_strips.sh ground_retry > pig/logs/align_ground_retry.log 2>&1
