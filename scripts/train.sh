#!/usr/bin/env bash
# bash scripts/train.sh {preflight|smoke|train} data/pilot [run_name]
set -eo pipefail
source "$(dirname "$0")/env.sh"
set -u
cd "$ROOT"
mode="${1:?expected preflight, smoke or train}"
lib="$(realpath "${2:?expected library directory}")"
name="${3:-a3u_${mode}_$(date +%Y%m%d_%H%M%S)}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
if [[ -n "${CHECKPOINT:-}" ]]; then
    echo "This experiment uses random initialization. Unset CHECKPOINT." >&2
    exit 2
fi
unset CHECKPOINT REPO_DIR
export EXP_CONFIG=manager/universal_token/all_modes/sonic_a3u_scratch
export EXP_VAR="$name" EXPERIMENT_DIR="$ROOT/runs/$name"
export MOTION_FILE="$lib/train/robot" SMPL_MOTION_FILE="$lib/train/smpl"
export NUM_MACHINES=1 MACHINE_RANK=0
options=()
case "$mode" in
    preflight) options+=(--preflight) ;;
    smoke)
        export CUDA_VISIBLE_DEVICES="${SMOKE_GPU:-0}" NUM_ENVS=64 NUM_LEARNING_ITERATIONS=3
        options+=(callbacks.model_save.save_frequency=3 ++callbacks.model_save.save_last_frequency=3)
        ;;
    train)
        export NUM_ENVS="${NUM_ENVS:-4096}" NUM_LEARNING_ITERATIONS="${NUM_LEARNING_ITERATIONS:-200000}"
        options+=(callbacks.model_save.save_frequency="${SAVE_EVERY:-1000}" ++callbacks.model_save.save_last_frequency="${SAVE_LAST_EVERY:-100}")
        ;;
    *) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
IFS=, read -ra devices <<< "$CUDA_VISIBLE_DEVICES"
export NUM_PROCESSES="${#devices[@]}"
python -m a3_smpl.configure
if [[ "$mode" == preflight ]]; then
    python scripts/sonic_pairs.py "$lib"
else
    mkdir "$EXPERIMENT_DIR"
    if [[ "${A3_SMPL_INDEX:-1}" == 1 ]]; then
        export SMPL_MOTION_FILE="$EXPERIMENT_DIR/smpl_paths.pkl"
        python scripts/sonic_pairs.py "$lib" --write "$SMPL_MOTION_FILE"
    else
        python scripts/sonic_pairs.py "$lib"
    fi
    cp "$lib/READY.json" "$lib/manifest.jsonl" "$ROOT/configs/joint.yaml" "$EXPERIMENT_DIR/"
    printf '%s\n' "$lib" > "$EXPERIMENT_DIR/dataset.txt"
    echo "Output $EXPERIMENT_DIR"
fi
cd "$A3"
exec bash train_a3_089.sh "${options[@]}"
