#!/usr/bin/env bash
# Default: download and verify only. Extraction always requires an explicit flag.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" != --unpack-only ]]; then
    exec python3 scripts/download_bones.py "$@"
fi
if [[ $# != 1 ]]; then
    echo "Use --unpack-only on its own" >&2
    exit 2
fi
if [[ -e data/raw || -L data/raw ]]; then
    echo "data/raw already exists. Choose a fresh destination before extracting." >&2
    exit 1
fi
sha256sum -c configs/archives.sha256
staging=$(mktemp -d data/.unpack.XXXXXXXX)
echo "Extracting to $staging. Incomplete extractions are kept here on failure."
mkdir "$staging/bvh" "$staging/smpl"
tar -xzf data/soma_uniform.tar.gz --no-same-owner -C "$staging/bvh"
cat data/nvidia/bones_seed_smpl.tar.part_a{a,b,c,d,e,f,g} | tar -xf - --no-same-owner -C "$staging/smpl"
mv -Tn "$staging" data/raw
[[ ! -e "$staging" ]] || { echo "data/raw has appeared. Kept $staging" >&2; exit 1; }
echo "Extracted to data/raw"
