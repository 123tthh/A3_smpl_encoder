#!/usr/bin/env bash
# Run from the project root with a prepared, unused run directory.
set -eo pipefail
name="${1:?prepared run name}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
export A3_LOCAL_CACHE="/dev/shm/$USER-a3-full33"
source scripts/env.sh
set -u
export EXPERIMENT_DIR="$ROOT/runs/$name"
out="$EXPERIMENT_DIR"
export CHECKPOINT="$out/source/step_003200.pt"
export REPO_DIR="$out/code" PYTHONPATH="$out/code:$PYTHONPATH"
export EXP_CONFIG=manager/universal_token/all_modes/sonic_a3u_r3200 EXP_VAR="$name"
export NUM_PROCESSES=8 NUM_MACHINES=1 MACHINE_RANK=0 NUM_ENVS=12288 NUM_LEARNING_ITERATIONS=200000
export NUM_MINI_BATCHES=4 A3_RANK_AUDIT=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MALLOC_ARENA_MAX=2
export MOTION_FILE="$ROOT/data/rt_a3u_v1/library/train/robot" SMPL_MOTION_FILE="$out/smpl_paths.pkl"
test ! -e "$out/config.yaml" && test ! -e "$out/train.rank0.log" || exit 2
test -f "$CHECKPOINT"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1024 {busy=1} END{exit(busy || NR!=8)}'
mkdir "$out/started"
echo "$$" > "$out/monitor/launcher.pid"
cd "$REPO_DIR"
exec bash train_a3_089.sh callbacks.model_save.save_frequency=1000 ++callbacks.model_save.save_last_frequency=100
