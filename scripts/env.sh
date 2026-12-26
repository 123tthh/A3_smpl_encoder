# Source from Bash. Use the activated simulator environment.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROOT
export A3="$ROOT/third_party/sonic_for_a3"
export LAB="${LAB:-$ROOT/third_party/IsaacLab}"
export ISAAC_PYTHON="${ISAAC_PYTHON:-$(command -v python3)}"
export PYTHONPATH="$A3:$ROOT"
for package in isaaclab isaaclab_assets isaaclab_rl isaaclab_tasks isaaclab_mimic isaaclab_contrib; do
    export PYTHONPATH="$PYTHONPATH:$LAB/source/$package"
done
export PATH="$(dirname "$ISAAC_PYTHON"):$PATH"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME="$ROOT/cache" TMPDIR="$ROOT/tmp" TORCH_HOME="$ROOT/cache/torch"
export HF_HOME="$ROOT/cache/hf" CUDA_CACHE_PATH="$ROOT/cache/cuda"
export WARP_CACHE_PATH="$ROOT/cache/warp"
mkdir -p "$ROOT"/{runs,data,logs,tmp,cache}
export A3_KIT_ROOT="${A3_KIT_ROOT:-$ROOT/cache/kit}"
# NVRTC unpacks thousands of headers. A private host-local directory avoids network storage.
if [[ -n "${A3_LOCAL_CACHE:-}" ]]; then
    mkdir -p -m 700 "$A3_LOCAL_CACHE"
    export TMPDIR="$A3_LOCAL_CACHE/tmp"
    export CUDA_CACHE_PATH="$A3_LOCAL_CACHE/cuda" WARP_CACHE_PATH="$A3_LOCAL_CACHE/warp"
    export A3_KIT_ROOT="$A3_LOCAL_CACHE/kit"
    mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$WARP_CACHE_PATH" "$A3_KIT_ROOT"
fi
export SONIC_DISTRIBUTED_TIMEOUT_SECONDS="${SONIC_DISTRIBUTED_TIMEOUT_SECONDS:-2700}"
export ISAACLAB_APP_LAUNCHER_LOCK_TIMEOUT_SECONDS="${ISAACLAB_APP_LAUNCHER_LOCK_TIMEOUT_SECONDS:-2700}"
