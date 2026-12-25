#!/usr/bin/env bash
# The shelves of the Amundsen and Bellingshausen Seas up to the graph and the package their melt is solved from (shelf_chain.sh without its melt), in two lanes side by side: one reads the strips
# (whole shelves, up to the raw stack), the other runs all the rest as soon as a stack is there. Shelves too big for one stack go through the second lane in parts (shelves/parts.py).
#   cd /wd2/projects/stereo_melt/examples; STRIPS="abbot venable stange" nohup setsid bash shelves/scripts/region_queue.sh getz_p1 getz_p2 venable abbot_p1 ... > shelves/logs/region_queue.log 2>&1 < /dev/null &
# Arguments: shelves and parts of the second lane, in order. env STRIPS (shelves of the first lane), READERS (2), PARALLEL (4), NICE (4), TAG (d16),
# EOLIS_LOG (log of shelves/fetch_eolis.py: the swath stage waits for its end). Last line: REGION_QUEUE_ENDED
cd /wd2/projects/stereo_melt/examples
export EOLIS_LOG=${EOLIS_LOG-shelves/logs/fetch_eolis.log} NICE=${NICE:-4} TAG=${TAG:-d16}
strips() {
  mkdir -p shelves/$1/logs; echo "[$(date '+%F %T')] $1: strips"
  MELT= STACK_ONLY=1 nice -n "$NICE" bash shelves/scripts/shelf_chain.sh "$1" fast >> shelves/$1/logs/shelf_chain.log 2>&1
  echo "[$(date '+%F %T')] $1: $(tail -n 1 shelves/$1/logs/shelf_chain.log)"
}
chain() {
  local s=$1 w B; w=$s; B=shelves/$s; case $s in *_p[0-9]) w=${s%_p?}; B=shelves/$w/parts/$s ;; esac
  mkdir -p $B/logs
  until grep -qs "^wrote" shelves/$w/logs/build_stack_$TAG.log; do
    tail -n 1 shelves/$w/logs/shelf_chain.log 2> /dev/null | grep -q SHELF_CHAIN_FAILED && { echo "[$(date '+%F %T')] $s: no stack of $w"; return; }
    sleep 20
  done
  echo "[$(date '+%F %T')] $s starts"
  MELT= nice -n "$NICE" bash shelves/scripts/shelf_chain.sh "$s" fast >> $B/logs/shelf_chain.log 2>&1
  echo "[$(date '+%F %T')] $s: $(tail -n 1 $B/logs/shelf_chain.log)"
}
export -f strips chain
[ -z "${STRIPS:-}" ] || printf '%s\n' $STRIPS | xargs -P "${READERS:-2}" -I{} bash -c 'strips {}' &
printf '%s\n' "$@" | xargs -P "${PARALLEL:-4}" -I{} bash -c 'chain {}'
wait
echo REGION_QUEUE_ENDED
