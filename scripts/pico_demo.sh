#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/third_party/sonic_for_a3${PYTHONPATH:+:$PYTHONPATH}"
for arg in "$@"; do
    if [[ "$arg" == --live ]]; then
        export PYTHONPATH="$HOME/.local/share/a3-pico/sdk:$PYTHONPATH"
    fi
done
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
source scripts/pico_env.sh
if [[ "${1:-}" == --analyze ]]; then
    shift
    exec "$py" -m a3_smpl.pico_metrics "$@"
fi
exec "$py" -u -m a3_smpl.pico_demo "$@"
