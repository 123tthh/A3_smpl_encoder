#!/usr/bin/env bash
# Install into this checkout only. No system packages or robot connections.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    --pico|"") ;;
    *) echo 'Usage: ./scripts/deploy.sh [--pico]' >&2; exit 2 ;;
esac
for tool in git git-lfs g++ ; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
done
[[ -f /usr/include/eigen3/Eigen/Core ]] || { echo "Install libeigen3-dev" >&2; exit 1; }
if [[ "${1:-}" == --pico ]]; then
    for tool in ss curl dpkg-deb flock; do
        command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }
    done
fi
if [[ ! -e .venv ]]; then
    "${PYTHON:-python3.11}" -m venv .venv
fi
export A3_PYTHON="$PWD/.venv/bin/python"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH
"$A3_PYTHON" -c 'import sys
if sys.version_info[:2] != (3, 11) or sys.prefix == sys.base_prefix:
    sys.exit("Expected a Python 3.11 virtual environment in .venv")'
# The upstream simulation module imports torch. The policy runs via ONNX Runtime.
"$A3_PYTHON" -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.7.0+cpu'
"$A3_PYTHON" -m pip install -r requirements-sim.txt -c configs/sim-cpu.txt
"$A3_PYTHON" -m pip check
bash scripts/bootstrap.sh --sim-only
"$A3_PYTHON" weights/download.py onnx
for batch in 1 32; do "$A3_PYTHON" weights/check_onnx.py --batch "$batch"; done
./scripts/pico_demo.sh --example --headless
if [[ "${1:-}" == --pico ]]; then
    ./scripts/install_pico.sh
    echo 'Ready. Run ./scripts/pico_live.sh'
else
    echo 'Ready. Run ./scripts/pico_demo.sh --example'
fi
