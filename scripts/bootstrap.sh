#!/usr/bin/env bash
# Check out source and assets. Uses the two existing Python environments.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
export GIT_LFS_SKIP_SMUDGE=1
checkout_vendor() {
    local name="$1" remote="$2" revision="$3" include="$4"
    local dest="third_party/$name"
    if [[ ! -e "$dest" ]]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "https://github.com/$remote.git"
        git -C "$dest" fetch --depth 1 --filter=blob:none origin "$revision"
        if [[ "$name" == IsaacLab ]]; then
            git -C "$dest" sparse-checkout set apps source
        elif [[ "$name" == sonic_for_a3 ]]; then
            git -C "$dest" sparse-checkout set --no-cone '/gear_sonic/' '/train_a3_089.sh' '/legal/' '/LICENSE*' '/.gitattributes'
        fi
        if [[ "$name" == sonic_for_a3 ]]; then
            # Resolve LFS during the sparse checkout. A separate LFS pull can
            # materialize every missing blob in a partial clone on older clients.
            GIT_LFS_SKIP_SMUDGE=0 git -C "$dest" -c lfs.fetchinclude="$include" \
                -c lfs.fetchexclude= -c filter.lfs.process="git-lfs filter-process" \
                -c filter.lfs.required=true checkout --detach FETCH_HEAD
        else
            git -C "$dest" checkout --detach FETCH_HEAD
        fi
    fi
    if [[ ! -e "$dest/.git" || $(git -C "$dest" rev-parse HEAD) != "$revision" ]]; then
        echo "Check $dest manually. This installer does not overwrite existing copies." >&2
        exit 1
    fi
    if [[ "$name" == sonic_for_a3 ]]; then
        if grep -rIl '^version https://git-lfs.github.com/spec/v1' "$dest/gear_sonic/data" | grep .; then
            echo "Missing LFS assets. Run git -C $dest lfs pull --include='$include'." >&2
            exit 1
        fi
    elif [[ -n "$include" ]]; then
        git -C "$dest" lfs pull --include="$include" --exclude=""
    fi
}
checkout_vendor sonic_for_a3 AgibotTech/sonic_for_a3 0311d712e3d6febbafd58dcb8b09417e4b2a3bb1 \
    'gear_sonic/data/**'
if [[ "${1:-}" == "--sim-only" ]]; then exit 0; fi
checkout_vendor soma-retargeter NVIDIA/soma-retargeter cbdb2b494a2af82137bf9b6f15122d60167281c4 \
    'soma_retargeter/assets/robotics/agibot/a3/**,soma_retargeter/assets/soma/**'
checkout_vendor IsaacLab isaac-sim/IsaacLab 37ddf626871758333d6ed89cf64ad702aef127d0 ''
