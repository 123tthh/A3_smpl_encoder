#!/usr/bin/env bash
# One finite job, resuming accepted batches. No training, monitoring service or downloads.
set -eo pipefail
export A3_LOCAL_CACHE="${A3_LOCAL_CACHE:-/dev/shm/$USER-a3-bones}"
source "$(dirname "$0")/env.sh"
set -u
cd "$ROOT"
export OMP_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
exec "$ISAAC_PYTHON" -m a3_smpl.rt_run --devices "$CUDA_VISIBLE_DEVICES" "$@"
