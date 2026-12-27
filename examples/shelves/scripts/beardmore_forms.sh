#!/usr/bin/env bash
# The three forms of the Beardmore melt at one prior, full record and its two halves (shelves/scripts/beardmore_melt.sh):
#   bash shelves/scripts/beardmore_forms.sh "<label tail>" "<floating|budget|layer> ..." "<full A B>" <prior flags>
# e.g. ... "" "floating budget layer" "full A B" --melt-spde 2000 250 5 --melt-spde-local <result.npz of the first floating run> 2
# floating: hydrostatic; budget: bridging corrected in the solve with the budget transfer (the paper's settings on Pine Island); layer: the surface from
# the stresses of the floating ice (Glen n = 3, 50 yr of lead-in because the slow ice needs 9-22 yr to settle, checked: 30 and 80 yr give the same map).
# No travelling melt (--moving-melt): the melt here is close to zero. Viscosity: Glen from strain rates (ETA= for another field). GPU=cuda:0|cuda:1.
set -u
TAIL=$1; FORMS=$2; SPLITS=$3; shift 3
SX=/wd2/projects/stereo_melt/examples
ETA=${ETA:-$SX/shelves/beardmore_shelf/processed/beardmore_shelf_eta_field_250m_glen_m20_s3km.npz}
for f in $FORMS; do
  case $f in
    floating) FLAGS="";;
    budget) FLAGS="--bridging-form budget --budget-alpha 1 --inverse-deg auto --inverse-min-res 750 --eta-field $ETA";;
    layer) FLAGS="--bridging-form layer --layer-n 3 --layer-lead 50 --layer-dt 1 --layer-near 1 --layer-rtol 1e-5 --layer-iters 600 --layer-workers 4 --layer-device ${GPU:-cuda:0} --eta-field $ETA";;
    *) echo "form $f?"; exit 1;;
  esac
  for s in $SPLITS; do bash $SX/shelves/scripts/beardmore_melt.sh "_$f$TAIL" "$s" $FLAGS "$@"; done
done
echo FORMS_DONE
