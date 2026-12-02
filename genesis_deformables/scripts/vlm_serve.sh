#!/bin/bash
ROOT=/home/eryk/projects/DeformGuava
export HF_HUB_CACHE=/mnt/hdd/hf/hub HF_HUB_OFFLINE=1
exec $ROOT/guava-release/.venv-v100/bin/python -u $ROOT/genesis_deformables/scripts/vlm_server.py --revision 19a8c77544cf7c161966f49bbb2654b85c6b2fa3 --port 8000
