#!/usr/bin/env bash
# Disjoint flat filenames. A process per GPU, one CSV directory, a separate log per shard.
set -eo pipefail
source "$(dirname "$0")/env.sh"
set -u
src="$(realpath "${1:?flat BVH folder}")"
mkdir -p "${2:?CSV folder}"
dest="$(realpath "$2")"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
partdir="$(mktemp -d "$TMPDIR/retarget.XXXXXX")"
python - "$src" "$partdir" "${#devices[@]}" <<'PY'
from pathlib import Path
import sys
src, parts, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
items = sorted(src.glob("*.bvh"), key=lambda p: (-p.stat().st_size, p.name))
if len(items) < n:
    raise SystemExit("fewer clips than workers")
for i in range(n):
    (parts / str(i)).mkdir()
for i, path in enumerate(items):
    (parts / str(i % n) / path.name).symlink_to(path)
print("Retargeting", len(items), "clips in", n, "shards")
PY
pids=()
for i in "${!devices[@]}"; do
    CUDA_VISIBLE_DEVICES="${devices[i]}" bash "$ROOT/scripts/retarget.sh" "$partdir/$i" "$dest" > "$dest/shard_$i.log" 2>&1 &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "See $dest/shard_*.log" >&2
    exit 1
fi
find "$partdir" -type l -name '*.bvh' -delete
rmdir "$partdir"/* "$partdir"
echo "Completed $dest"
