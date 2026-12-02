#!/bin/bash
ROOT=/home/eryk/projects/DeformGuava
PORT=${SAM3_PORT:-8114}
OUT=$1; shift
mkdir -p $(dirname $OUT)
cd $ROOT/guava-release
HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=. .venv-sam3/bin/python -u $ROOT/genesis_deformables/scripts/sam3_server_v100.py --port $PORT > $OUT.sam3.log 2>&1 &
SP=$!
for i in $(seq 120); do curl -s localhost:$PORT/health >/dev/null && break; sleep 5; done
for i in $(seq 180); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 5; done
curl -s localhost:8000/v1/models >/dev/null || { echo "no VLM server"; kill $SP; exit 1; }
cd $ROOT/genesis_deformables
PYOPENGL_PLATFORM=egl $ROOT/genesis_rod/.venv/bin/python -u scripts/guava_eval.py --sam3-url http://127.0.0.1:$PORT --output-dir $OUT "$@"
RC=$?
kill $SP
echo EXIT $RC
