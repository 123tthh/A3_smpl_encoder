# Source only after changing to the checkout root.
py="${A3_PYTHON:-}"
if [[ -z "$py" ]]; then
    py="$PWD/.venv/bin/python"
    if [[ ! -x "$py" ]]; then py="$(command -v python3)"; fi
fi
command -v "$py" >/dev/null || { echo "Check A3_PYTHON" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
