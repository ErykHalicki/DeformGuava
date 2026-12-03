#!/bin/bash
set -u
ROOT=/home/eryk/projects/DeformGuava
OUT=$1
TASKS=$2
SERVE=${SERVE:-none}
WORKERS=${WORKERS:-2}
EVAL_ARGS=${EVAL_ARGS:---max-actions 30 --max-decisions 30}
TIMEOUT=${TIMEOUT:-2h}
PY=$ROOT/.venv/bin/python
TAG=${SLURM_JOB_ID:-$$}
mkdir -p $OUT

case $SERVE in
  sam3)
    (cd $ROOT/guava-release && HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. \
      exec .venv-sam3/bin/python -u $ROOT/genesis_deformables/scripts/sam3_server_v100.py --port 8114) > $OUT/sam3_$TAG.log 2>&1 &
    SP=$! ;;
  vlm)
    HF_HUB_CACHE=$ROOT/.cache/hf/hub HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      $ROOT/guava-release/.venv-v100/bin/python -u $ROOT/genesis_deformables/scripts/vlm_server.py \
      --revision 19a8c77544cf7c161966f49bbb2654b85c6b2fa3 --port 8000 > $OUT/vlm_$TAG.log 2>&1 &
    SP=$! ;;
  *) SP= ;;
esac

until curl -sf localhost:8114/health >/dev/null && curl -sf localhost:8000/v1/models >/dev/null; do
  if [ -n "$SP" ] && ! kill -0 $SP 2>/dev/null; then echo "server died, see $OUT/*_$TAG.log"; exit 1; fi
  sleep 10
done
echo "$(date +%T) job $TAG servers up"

claim() {
  while read -r task n; do
    [ -z "$task" ] && continue
    for k in $(seq 0 $((n - 1))); do
      d=$OUT/$task/trial_$(printf %02d $k)
      mkdir -p $OUT/$task
      if mkdir $d 2>/dev/null; then echo "$task $k $d"; return 0; fi
    done
  done < $TASKS
  return 1
}

worker() {
  while c=$(claim); do
    read -r task k d <<< "$c"
    echo "$(date +%T) job $TAG worker $1 start $task trial $k"
    (cd $ROOT/genesis_deformables && PYOPENGL_PLATFORM=egl timeout $TIMEOUT $PY -u scripts/guava_eval.py --task $task \
      --episodes 1 --seed-base $k --record-video $EVAL_ARGS --output-dir $d/run > $d/log.txt 2>&1)
    echo $? > $d/exit
    echo "$(date +%T) job $TAG worker $1 done $task trial $k exit $(cat $d/exit)"
    if { [ "$(cat $d/exit)" != 0 ] && [ "$(cat $d/exit)" != 124 ]; } || grep -q '"infrastructure_error"' $d/run/summary.json 2>/dev/null; then
      n=$(ls -d $OUT/failed/${task}_trial_$(printf %02d $k).* 2>/dev/null | wc -l)
      if [ $n -lt 2 ]; then
        mkdir -p $OUT/failed && mv $d $OUT/failed/${task}_trial_$(printf %02d $k).$n
        echo "$(date +%T) job $TAG worker $1 requeue $task trial $k (attempt $((n + 2)))"
      fi
    fi
  done
}

pending() {
  while read -r task n; do
    [ -z "$task" ] && continue
    for k in $(seq 0 $((n - 1))); do
      [ -f $OUT/$task/trial_$(printf %02d $k)/exit ] || echo $task
    done
  done < $TASKS | wc -l
}

PIDS=()
for w in $(seq 1 $WORKERS); do worker $w & PIDS+=($!); done
[ ${#PIDS[@]} -gt 0 ] && wait "${PIDS[@]}"

if [ -n "$SP" ]; then
  while [ "$(pending)" -gt 0 ]; do sleep 30; done
  kill $SP
fi
echo "$(date +%T) job $TAG finished"
