#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$HOME/.local/share/a3-pico/sdk:$PWD/third_party/sonic_for_a3:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
py="${A3_PYTHON:-$(command -v python3)}"
if [[ ! -x "$py" ]]; then py=python3; fi
exec "$py" -u -m a3_smpl.pico_demo "$@"
