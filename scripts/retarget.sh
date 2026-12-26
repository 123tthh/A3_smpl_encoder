#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=1 bash scripts/retarget.sh data/pilot_src/bvh data/pilot_csv
set -eo pipefail
source "$(dirname "$0")/env.sh"
set -u
PY="${SOMA_PYTHON:-python3}"
export PYTHONPATH="$ROOT/third_party/soma_deps:$ROOT/third_party/soma-retargeter"
input="$(realpath "${1:?input BVH directory}")"
mkdir -p "${2:?output CSV directory}"
output="$(realpath "$2")"
config="$(mktemp "$ROOT/tmp/a3t3.XXXXX.json")"
trap 'rm -f "$config"' EXIT
"$PY" - "$input" "$output" "$config" "${BATCH_SIZE:-16}" <<'PY'
import json, sys
from pathlib import Path
folder, output, cfg, batch = sys.argv[1:]
if not any(Path(folder).rglob("*.bvh")):
    raise SystemExit("No BVH in " + folder)
Path(cfg).write_text(json.dumps(dict(import_folder=folder, export_folder=output,
    batch_size=int(batch), retargeter="Newton", retarget_source="soma",
    retarget_target="agibot-a3t3", retarget_source_facing_direction="Mujoco",
    extra_robot_paths=[])))
PY
cd "$ROOT/third_party/soma-retargeter"
"$PY" app/bvh_to_csv_converter.py --viewer null --config "$config"
"$PY" - "$input" "$output" <<'PY'
import sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
missing = [str(p) for p in src.rglob("*.bvh")
           if not (dst / p.relative_to(src).with_suffix(".csv")).is_file()]
if missing:
    raise SystemExit(f"{len(missing)} missing retargets, first: {missing[0]}")
PY
