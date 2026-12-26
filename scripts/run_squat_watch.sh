#!/usr/bin/env bash
set -eo pipefail
out=$(realpath "${1:?experiment path}")
export A3_LOCAL_CACHE="/dev/shm/$USER-a3-squat-$(basename "$out")"
source scripts/env.sh
export OMNI_KIT_ACCEPT_EULA=YES PRIVACY_CONSENT=Y
set -u
cd "$ROOT"
exec python "$out/code/scripts/squat_watch.py" "$out"
