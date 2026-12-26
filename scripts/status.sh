#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
run="runs/${1:-a3u_bones_8gpu}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
if [[ -e "$run/READY.json" ]]; then cat "$run/READY.json"; fi
if [[ -e "$run/train.rank0.log" ]]; then
    grep -aE 'Launch contract: mode|num_envs=|AppLauncherLock\] initialized|training_loop_enter|Learning iteration |Total timesteps:|Mean rewards:|Error: |Exception:|FATAL ERROR|Saved model checkpoint' \
        "$run/train.rank0.log" | cut -c1-192 | tail -16 || true
fi
if [[ -e "$run/joint_updates.jsonl" ]]; then tail -1 "$run/joint_updates.jsonl"; fi
if [[ -e "$run/last.pt" ]]; then ls -lh "$run/last.pt"; fi
