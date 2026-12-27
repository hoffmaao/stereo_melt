#!/usr/bin/env bash
# After an align_ground_strips.sh run: re-run the strip ledger, then no-control ingest (data/ASP_nocorrground)
# every strip still on disk but not aligned, or quarantined by alignment, so every catalog strip reaches the stack.
#   nohup setsid bash pig/scripts/nocorr_leftovers.sh <align log> > pig/logs/nocorr_leftovers.log 2>&1 < /dev/null &
# Sentinel: NOCORR_LEFTOVERS_DONE rc=<rc>
set -uo pipefail
cd /wd2/projects/stereo_melt/examples
WAIT=${1:-pig/logs/align_ground_ground_rest.log}
PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python
export PYTHONUNBUFFERED=1 PIG_END_TIME=2025-01-01 PIG_VELOCITY=fused PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj
until grep -qE "ALIGN_GROUND_(DONE|FAILED)" "$WAIT" 2>/dev/null; do sleep 300; done
echo "[$(date '+%F %T')] ledger"
$PY -u -m pig.scripts.strip_ledger --min-km2 5 > pig/logs/strip_ledger_v3.log 2>&1
LIST=pig/scripts/nocorrground_batch2.txt
$PY - "$LIST" <<'PY'
import os, sys, pandas as pd
from stereo_melt.io.rema import strip_pair_seg
L = pd.read_csv("pig/results/pig_strip_ledger.csv")
S = "/wd2/projects/stereo_melt/data/REMA/strips"
disk = {strip_pair_seg(f[:-4]): f[:-4] for f in os.listdir(S) if f.endswith(".tif") and not f.endswith(("_matchtag.tif", "_bitmask.tif")) and strip_pair_seg(f[:-4])}
r = L[L.fate.isin(["on disk, never aligned", "alignment quarantined"])]
ids = sorted({disk[k] for k in map(strip_pair_seg, r.dem_id) if k in disk})
open(sys.argv[1], "w").write("\n".join(ids) + "\n")
print(f"{len(r)} leftovers, {len(ids)} on disk -> {sys.argv[1]}")
PY
echo "[$(date '+%F %T')] no-control ingest"
$PY -u -m pig.ingest_nocorr --dem-id "@$LIST" --root data/ASP_nocorrground \
  --z-offset-pre-is2 -1.36 --z-offset-is2 -1.26 > pig/logs/ingest_nocorrground_batch2.log 2>&1
rc=$?
tail -n 3 pig/logs/ingest_nocorrground_batch2.log
echo "NOCORR_LEFTOVERS_DONE rc=$rc"
