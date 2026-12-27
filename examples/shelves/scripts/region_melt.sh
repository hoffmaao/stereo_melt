#!/usr/bin/env bash
# The melt of the shelves whose graph and package are ready (shelf_chain.sh without its melt, region_queue.sh), one shelf at a time, in the given order as far as they are ready: the ice that the
# tide does not lift out of the floating mask (shelves/tide_mask.py; only where that check separates floating from grounded ice), the firn air with which surface and radar thickness agree (shelves/firn_radar.py), each year's speed where the solve has one velocity map (shelves/speed_years.py), the input of the grounding-zone rule (shelves/ground_zone.py), the flotation level run with both recipes (melt_tiles.py: fast = Pine Island's, slow = Beardmore's), the recipe that predicts the unseen heights better
# (CryoSat-2 and the airborne laser, in no solve: shelves/pick_recipe.py), then the layer transport graph in 250 m tiles.
#   cd /wd2/projects/stereo_melt/examples; nohup setsid bash shelves/scripts/region_melt.sh dotson_crosson thwaites getz cosgrove abbot ... > shelves/logs/region_melt.log 2>&1 < /dev/null &
# Two of these can share one list from both ends: a shelf that the other one works on is left to it (logs/melt_<tag>.lock).
# env STAGE: prepare = everything but the layer graph (needs no graphics card), marked by logs/ready_<tag>; solve = the layer graph alone, of shelves with that mark; both (default).
# Parts of a big shelf (getz_p1 ...) count as shelves; when the last one is done their maps are joined (shelves/parts.py). env TAG (d16), WORKERS (5), THREADS (3), NICE (2), SPLITS (full), CORE (60),
# ZONE (1; 0 leaves the grounding-zone rule out), TIDE (1; 0 trusts BedMachine's floating mask), RADAR_FIRN (1; 0 keeps the firn model's air), YEARS (1; 0 keeps one velocity for all years), START (a set of solved tiles to start from), RECIPE (fast | slow for every shelf; empty: both are run and shelves/pick_recipe.py picks). A shelf whose preparation failed is skipped. Last line: REGION_MELT_ENDED
cd /wd2/projects/stereo_melt/examples
TAG=${TAG:-d16}; PY=/home/hoffmaao/miniconda3/envs/stereo_melt/bin/python; GM=/wd2/projects/graph_melt
export PROJ_DATA=/home/hoffmaao/miniconda3/envs/stereo_melt/share/proj PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
STAGE=${STAGE:-both}
log() { echo "[$(date '+%F %T')] $*"; }
firn() { $PY -c "import sys; from shelves.registry import get; print(get(sys.argv[1]).firn_change)" "$1" 2> /dev/null; }      # the model whose changes are in the shelf's heights
graph() { ls -d "$PWD/$(base "$1")/processed/${1}_epoch_graph_250m_${TAG}_"*"_dfirn_$(firn "$1")_first" 2> /dev/null | head -n 1; }
base() { case $1 in *_p[0-9]) echo "shelves/${1%_p?}/parts/$1" ;; *) echo "shelves/$1" ;; esac; }
todo=("$@")
while [ ${#todo[@]} -gt 0 ]; do
  s=; for q in "${todo[@]}"; do
    if [ "$STAGE" = solve ]; then [ -e "$(base "$q")/logs/ready_$TAG" ] && [ -n "$(graph "$q")" ] && { s=$q; break; }; continue; fi
    tail -n 1 "$(base "$q")/logs/shelf_chain.log" 2> /dev/null | grep -q "SHELF_CHAIN_DONE\|SHELF_CHAIN_FAILED" && { s=$q; break; }
  done
  [ -n "$s" ] || { sleep 30; continue; }
  rest=(); for q in "${todo[@]}"; do [ "$q" = "$s" ] || rest+=("$q"); done; todo=("${rest[@]+"${rest[@]}"}")
  B=$(base "$s"); L=$B/logs; P=$PWD/$B/processed
  tail -n 1 "$L/shelf_chain.log" | grep -q SHELF_CHAIN_DONE || { log "$s: $(tail -n 1 "$L/shelf_chain.log"), skipped"; continue; }
  lock=$L/melt_$TAG.lock; [ "$STAGE" = prepare ] && lock=$L/prepare_$TAG.lock; if [ -e "$lock" ] && kill -0 "$(cat "$lock")" 2> /dev/null; then log "$s: the other queue has it"; continue; fi
  echo $$ > "$lock"
  T() { $PY -W ignore -m shelves.melt_tiles "$1" --shelf "$s" "${@:2}" >> "$L/melt_$TAG.log" 2>&1; }
  setup() { T setup --tag "$1" --recipe "$2" --package "$K" --graph "$G" --eta "$P/${s}_eta_field_250m_glen_m20_s3km.npz" --tide "$GM/data/external/${s}_tide_layer_cats2008_$TAG.npz" --core "${CORE:-60}" $([ "${ZONE:-1}" = 1 ] && echo "--ground $Z"); }
  G=$(graph "$s"); [ -n "$G" ] || { log "$s: heights without $(firn "$s")'s change"; bash shelves/scripts/firn_change.sh "$(firn "$s")" "$s" >> "$L/firn_change_$TAG.log" 2>&1; G=$(graph "$s"); }
  [ -n "$G" ] || { log "$s: no graph, skipped"; rm -f "$lock"; continue; }
  if [ "$STAGE" != solve ]; then
  rm -f "$L/ready_$TAG"
  K=$(ls "$GM/data/${s}_full_${TAG}_graph_"*"_egm2_imau.npz" | head -n 1); own=
  if [ "${TIDE:-1}" = 1 ]; then
    H=${K%.npz}_tide.npz
    if [ ! -e "$H" ] || ! grep -q "^usable" "$L/tide_mask_$TAG.log" 2> /dev/null || { grep -q "^usable: yes" "$L/tide_mask_$TAG.log" && [ ! -e "${K%.npz}_afloat.npz" ]; }; then
      log "$s: which ice floats, by the tide"
      $PY -W ignore -m shelves.tide_mask --shelf "$s" --tag "$TAG" --package "$K" --tide "$GM/data/external/${s}_tide_layer_cats2008_$TAG.npz" --trim > "$L/tide_mask_$TAG.log" 2>&1 || log "$s: tide check failed, BedMachine's floating mask stays"
    fi
    log "$s: $(grep "grounded by the tide" "$L/tide_mask_$TAG.log" | cut -c1-90), $(grep "^usable" "$L/tide_mask_$TAG.log")"
    grep -q "^usable: yes" "$L/tide_mask_$TAG.log" && [ -e "${K%.npz}_afloat.npz" ] && { K=${K%.npz}_afloat.npz; own="--grounded $H"; }
  fi
  if [ "${RADAR_FIRN:-1}" = 1 ]; then
    F=${K%.npz}_rfirn.npz
    if [ ! -e "$F" ]; then
      log "$s: firn air that agrees with the radar"
      also=(); case $s in *_p[0-9]) for q in "$GM/data/${s%_p?}"_p?_full_"${TAG}"_graph_*_egm2_imau.npz; do      # the parts of one shelf share their radar
        n=$(basename "$q"); n=${n%%_full_*}; [ "$n" != "$s" ] && tail -n 1 "$(base "$n")/logs/shelf_chain.log" | grep -q SHELF_CHAIN_DONE && also+=("$q=$(base "$n")/data/opr_picks.parquet"); done ;; esac
      $PY -W ignore -m shelves.firn_radar --package "$K" --picks "$B/data/opr_picks.parquet" --also "${also[@]}" > "$L/firn_radar_$TAG.log" 2>&1 || { log "$s: firn_radar failed, skipped"; rm -f "$lock"; continue; }
    fi
    log "$s: $(grep "^thickness minus" "$L/firn_radar_$TAG.log" | cut -c1-260)"; K=$F
  fi
  if [ "${YEARS:-1}" = 1 ] && [ "$($PY -c "import numpy, sys; print(numpy.load(sys.argv[1])['vt_yr'].size)" "$K")" = 1 ]; then      # one velocity map: each year gets its own speed
    V=${K%.npz}_years.npz
    if [ ! -e "$V" ]; then
      log "$s: each year's speed"
      also=(); case $s in *_p[0-9]) for q in "$GM/data/${s%_p?}"_p?_full_"${TAG}"_graph_*_egm2_imau.npz; do n=$(basename "$q"); n=${n%%_full_*}; [ "$n" != "$s" ] && also+=("$q"); done ;; esac
      $PY -W ignore -m shelves.speed_years --package "$K" --also "${also[@]}" --squares "shelves/${s%_p[0-9]}/processed/${s%_p[0-9]}_speed_squares_$TAG.npz" > "$L/speed_years_$TAG.log" 2>&1 || { log "$s: speed_years failed, skipped"; rm -f "$lock"; continue; }
    fi
    log "$s: $(grep -o "all years .*;" "$L/speed_years_$TAG.log" | cut -c1-60) times the velocity map"; K=$V
  fi
  Z=${K%.npz}_ground.npz
  if [ "${ZONE:-1}" = 1 ] && [ ! -e "$Z" ]; then
    log "$s: grounding zone"
    $PY -W ignore -m shelves.ground_zone --package "$K" --stack "$(ls "$P/${s}_stack_250m_${TAG}_graph_"*_2010*.nc | grep -v _vg500 | head -n 1)" --picks "$B/data/opr_picks.parquet" $own > "$L/ground_zone_$TAG.log" 2>&1 || { log "$s: ground_zone failed, skipped"; continue; }
  fi
  if [ ! -e "$P/${s}_melt_${TAG}_imau_level.npz" ]; then
    log "$s: level, ${RECIPE:-both recipes}"
    for r in ${RECIPE:-fast slow}; do setup "${TAG}_imau$r" $r; T level --tag "${TAG}_imau$r" --threads 6 --nice "${NICE:-2}" & done; wait
    r=$RECIPE; [ -n "$r" ] || r=$($PY -W ignore -m shelves.pick_recipe --shelf "$s" --tag "${TAG}_imau" 2>> "$L/melt_$TAG.log" | tee -a "$L/melt_$TAG.log" | tail -n 1); log "$s: $r"
    case $r in fast | slow) ;; *) log "$s: no level run, skipped"; continue ;; esac
    setup "${TAG}_imau" "$r"
    T level --tag "${TAG}_imau" --from "$GM/outputs/${s}_full_sequential_500m_${TAG}_imau${r}_floating_level/result.npz" || { log "$s: level failed"; continue; }
  fi
  read -r was r < <($PY -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['package'], d['recipe'])" "$P/${s}_melt_${TAG}_imau.json")
  [ "$was" = "$K" ] || { log "$s: level kept, tiles set up again for $(basename "$K" | sed 's/.*_egm2_imau//')"; setup "${TAG}_imau" "$r"; }
  touch "$L/ready_$TAG"
  case $K in *_years.npz) for q in "${K%_years.npz}.npz" "${K%_rfirn_years.npz}.npz"; do case $q in *_afloat.npz | *_rfirn.npz) rm -f "$q" ;; esac; done ;; esac      # steps on the way, a few GB each; made again when this stage is run again
  fi
  [ "$STAGE" = prepare ] && { log "$s: ready"; rm -f "$lock"; continue; }
  read -r g K r < <($PY -c "import json, sys; d = json.load(open(sys.argv[1])); print(d['graph'], d['package'], d['recipe'])" "$P/${s}_melt_${TAG}_imau.json"); Z=${K%.npz}_ground.npz
  [ "$g" = "$G" ] || { log "$s: level kept, tiles set up again for the heights without $(firn "$s")'s change"; setup "${TAG}_imau" "$r"; }
  for h in ${SPLITS:-full}; do
    log "$s: layer graph, $h"
    T run --tag "${TAG}_imau" --form layer --splits "$h" ${START:+--start-tag "$START"} --workers "${WORKERS:-5}" --threads "${THREADS:-3}" --device cuda:0 --nice "${NICE:-2}"
    T join --tag "${TAG}_imau" --form layer --split "$h"; log "$s: $(grep "layer $h" "$L/melt_$TAG.log" | tail -n 1 | cut -c1-260)"
    case $s in *_p[0-9]) w=${s%_p?}; $PY -W ignore -m shelves.parts join --shelf "$w" --tag "${TAG}_imau" --split "$h" 2>&1 | grep -v gmt >> "shelves/$w/logs/join_$TAG.log"; log "$(grep "layer $h" "shelves/$w/logs/join_$TAG.log" | tail -n 1 | cut -c1-260)" ;; esac
  done
  rm -f "$lock"
done
echo REGION_MELT_ENDED
